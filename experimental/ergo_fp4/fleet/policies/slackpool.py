"""slackpool: tail-budget admission for a small fleet whose workers run slackpair.

Router policy for the pool router, derived from pausepool. Stdlib only.
Each worker must run SGLANG_OPT_ERGO_DECODE_PAUSE=slackpair with the same gate, cap, hor and thr.

A worker normally runs one request. When none is idle, a newcomer waits in the router for as long as
its first token can still meet `ttft`. Then
  - if sharing a worker with one running request is projected to keep both within `gate`, it joins it;
  - otherwise it keeps waiting (TTFT budget) or displaces the running request with the most tokens
    (ITL budget), whichever budget is less used.
The router mirrors the worker's rule from arrival, first-token and completion times to estimate who
has been demoted. Both budgets are charged for every measured miss, so a wrong guess only shifts
placement. When both budgets are spent the request is dispatched anyway.

Each budget is a token bucket that starts empty, earns a fixed share per completed response with more
than one output token, banks a bounded surplus and may borrow a bounded amount. Queue wait is bounded
by `maxwait`. A flood of queued requests, or sustained load on every worker, switches to plain
least-loaded dispatch until the fleet calms down.
"""
from collections import deque

INF = float("inf")
PRESETS = {
    "mi4l3": dict(gate=1.69e-3, tgate=0.345, ttft=0.32),
    "mi4": dict(gate=1.95e-3, tgate=0.345, ttft=0.32),
}
DEFAULTS = dict(gate=1.69e-3, tgate=0.345, ttft=0.32, itl=1.25e-3, itl2=1.63e-3, cap=2, hor=0.3, thr=0.0,
                ib=0.09, tb=0.09, bank=150.0, debt=100.0,
                margin=0.04, maxwait=30.0, hard=4, maxpair=0.25, hgen=3000.0,
                xf=0.01, xr=0.05, ing=0.025, ingk=0.008, pscale=1.0, fast=True, calib=True, ovf="pair",
                flood=8.0, sattime=60.0, recover=5.0, satl=3.0)

# Prefill forward seconds on V3 TP8.
_CO = (0.01909, 0.02467, 0.03317, 0.02069, 0.00302, 0.00449, 0.01462, 0.02809, 0.00251)


def pass_cost(n, c):
    """One pass with SP prefill graphs to 6144 tokens and peer attention from 4096."""
    a, b, d, e, f, g, h, att, cx = _CO
    v = a + b * min(n, 1024) / 1e3 + d * max(0.0, min(n, 2048) - 1024) / 1e3
    if n >= 2048:
        v += e + f * (min(n, 6144) - 2048) / 1e3
        if n > 6144:
            v += g + h * (n - 6144) / 1e3
        else:
            v -= max(0.0, 0.040 - 0.008 * (n - 2048) / 1e3)
    v += att * n * (c + n / 2) / 1e9 + cx * c / 1e5
    return v * 0.86 if n >= 4096 else v


def prefill_est(new, ctx, fast=False):
    """Seconds from launch to first token for one prefill on TP8."""
    u = max(1.0, float(new))
    c = max(0.0, float(ctx))
    if fast:
        d = t = 0.0
        while d < u:
            k = min(16384.0, u - d)
            t += pass_cost(k, c + d)
            d += k
        return t
    if u < 2048:
        return 0.020 + 0.0241 * u / 1e3 + 0.0054 * u * c / 1e8
    d = t = 0.0
    while d < u:
        k = min(16384.0, u - d)
        w = k * (c + d + k / 2) / 1e8
        t += max(0.0955 + 0.0004 * w, 0.0215 + 0.0106 * k / 1e3 + 0.00517 * w)
        d += k
    return 0.020 + (t * 1.095 if c == 0 else t)


class _Bucket:
    def __init__(self, rate, bank, debt):
        self.rate, self.top, self.debt = rate, rate * bank, rate * debt
        self.floor = -rate * (debt + 100.0)
        self.bal = 0.0

    def add(self, miss):
        self.bal = min(self.top, self.bal + self.rate)
        if miss:
            self.bal = max(self.floor, self.bal - 1.0)

    def fill(self, pending):
        span = self.top + self.debt
        return 1.0 - (self.bal - pending + self.debt) / span if span > 0 else 1.0


def _med(v):
    v = sorted(v)
    return v[len(v) // 2]


class SlackPool:
    def __init__(self, params):
        params = dict(params or {})
        p = dict(DEFAULTS)
        p.update(PRESETS[params.pop("target", "mi4l3")])
        for k, v in params.items():
            if k not in p:
                raise ValueError(f"unknown param {k}")
            p[k] = v
        if p["ovf"] not in ("pair", "hold") or p["hard"] < 1 or p["maxwait"] <= 0 or p["cap"] < 1 or p["itl2"] <= 0:
            raise ValueError("bad slackpool params")
        self.__dict__.update(p)
        self.I = self.T = None
        self.workers = []
        self.off, self.fk, self.ik = 0.0, 1.0, 1.0
        self.loss = max(0.0, self.hor * (1.0 - self.gate / self.itl2))
        self.c_off, self.c_f, self.c_i = deque(maxlen=60), deque(maxlen=40), deque(maxlen=60)
        self.over = False
        self.sat = self.calm = self.dip = None

    # ------------------------------------------------------------ estimates
    def _st(self, r):
        st = r.state
        if "pf" not in st:
            st["pf"] = round(prefill_est(r.prompt - r.cached, r.cached, self.fast) * self.pscale, 4)
            st["raw"] = round(st["pf"] + self.ing + self.ingk * r.prompt / 1e5, 4)
            st["svc"] = round(max(0.01, st["raw"] + self.off), 4)
        return st

    def _rawf(self, r, i):
        if r.home < 0 or r.cached < 4096:
            return 0.0
        miss = r.cached - r.resident[i]
        return self.xf + self.xr * miss / 1e5 if miss > 2048 else 0.0

    def _f(self, r, i):
        return self._rawf(r, i) * self.fk

    def _adv(self, w, now):
        act = [o for o in w if "clk" in o.state and not o.state.get("v")]
        rate = self.itl2 if len(act) > 1 else self.itl * self.ik
        for o in act:
            st = o.state
            if now > st["clk"]:
                st["g"] += (now - st["clk"]) / rate
                st["clk"] = now
                if len(act) > 1:
                    st["sh"] = 1

    def _slack(self, o, now):
        return o.state["g"] * self.gate - (now - o.first_token) if "clk" in o.state else 0.0

    def _mirror(self, w, now):
        """Estimate which requests the worker has demoted."""
        act = sorted((o for o in w if "clk" in o.state and not o.state.get("v")), key=lambda o: (o.first_token, o.id))
        while len(act) > 1 and (len(act) > self.cap or min(self._slack(o, now) for o in act) - self.loss < self.thr):
            act.pop(0).state["v"] = 1

    def _gen(self, o, now):
        t0 = o.first_token
        if "clk" in o.state:
            return o.state["g"]
        if t0 is None:
            if o.dispatched is None or self._pending(o, now):
                return 0.0
            t0 = o.dispatched + o.state.get("svc", 0.0)
        return (now - t0) / (self.itl * self.ik)

    def _pending(self, o, now):
        """Dispatched and still expected to be prefilling."""
        if o.first_token is not None:
            return False
        if o.dispatched is None:
            return True
        return now - o.dispatched < 2.0 * o.state.get("svc", 0.5) + o.state.get("f", 0.0) + 1.0

    # ------------------------------------------------------------ hooks
    def on_first_token(self, now, r):
        st = self._st(r)
        if r.worker >= len(self.workers):
            return
        w = self.workers[r.worker].inflight
        self._adv(w, now)
        act = [o for o in w if o is not r and "clk" in o.state and not o.state.get("v")]
        rate = self.itl2 if len(act) > 1 else self.itl * self.ik
        for o in act:
            o.state["g"] = max(0.0, o.state["g"] - st["pf"] / rate)
        st["g"], st["clk"] = 0.0, now
        self._mirror(w, now)
        st.pop("y", None)

    def on_done(self, now, r, ok):
        st = r.state
        if 0 <= r.worker < len(self.workers):
            self._adv(self.workers[r.worker].inflight + [r], now)
            st.pop("clk", None)
            if "g" in st:
                st["g"] = int(st["g"])
        if self.workers:
            total = sum(len(w.inflight) for w in self.workers)
            if total <= len(self.workers):
                self.sat = self.dip = None
                if self.over and self.calm is None:
                    self.calm = now
        if self.I is None or not ok or r.first_token is None or r.output <= 1:
            return
        dec = now - r.first_token
        if dec < 0.002 and r.output > 8:
            self.I.add(bool(st.get("d")))
            self.T.add(bool(st.get("q")) or (r.dispatched or r.arrival) - r.arrival > self.tgate)
            return
        itl = dec / (r.output - 1)
        self.I.add(itl > self.gate)
        self.T.add(r.first_token - r.arrival > self.tgate - 0.005)
        if not self.calib or "raw" not in st:
            return
        if st.get("clean") and st["pf"] < 0.5:
            obs = r.first_token - r.dispatched - st["raw"]
            f = st.get("f", 0.0)
            if f > 0:
                self.c_f.append(min(4.0, max(0.0, (obs - self.off) / f)))
                if len(self.c_f) >= 8:
                    self.fk = max(0.3, _med(self.c_f))
            else:
                self.c_off.append(min(0.3, max(-0.05, obs)))
                if len(self.c_off) >= 8:
                    self.off = _med(self.c_off)
            if not st.get("v") and not st.get("sh") and r.output >= 100:
                self.c_i.append(min(1.3, max(0.8, itl / self.itl)))
                if len(self.c_i) >= 8:
                    self.ik = _med(self.c_i)

    # ------------------------------------------------------------ overload
    def _overloaded(self, now, queue, W):
        n = len(W)
        total = len(queue) + sum(len(w) for w in W)
        trip = len(queue) > self.flood * n
        busy = total >= self.satl * n
        if self.sattime > 0:
            if busy:
                self.dip = None
                if self.sat is None:
                    self.sat = now
                elif now - self.sat >= self.sattime:
                    trip = True
            elif self.sat is not None:
                if self.dip is None:
                    self.dip = now
                if now - self.dip > 2.0 or total <= n:
                    self.sat = self.dip = None
        if self.over and not trip and self.calm is not None and now - self.calm >= self.recover:
            self.over = False
            self.sat = self.calm = self.dip = None
        if trip:
            self.over = True
            self.calm = None
        elif self.over:
            if busy or len(queue) > n:
                self.calm = None
            elif self.calm is None:
                self.calm = now
        return self.over

    # ------------------------------------------------------------ scheduling
    def schedule(self, now, queue, workers):
        self.workers = workers
        n = len(workers)
        if self.I is None:
            self.I = _Bucket(self.ib, self.bank * n, self.debt * n)
            self.T = _Bucket(self.tb, self.bank * n, self.debt * n)
        W = [list(w.inflight) for w in workers]
        for w in W:
            for o in w:
                self._st(o)
            self._adv(w, now)
            self._mirror(w, now)
        out, wake = [], INF

        def send(r, i, share=False):
            st = r.state
            st["f"] = round(self._rawf(r, i), 4)
            if W[i] and share:
                st["s"] = 1  # expected to share the worker
                for o in W[i]:
                    o.state.pop("clean", None)
            elif W[i]:
                st["y"] = 1  # will displace the protected request on arrival
                if any(not o.state.get("v") for o in W[i]):
                    st["d"] = 1
                for o in W[i]:
                    o.state.pop("clean", None)
            else:
                st["clean"] = 1
            W[i].append(r)
            out.append((r.id, i))

        def least(r):
            return min(range(n), key=lambda i: (len(W[i]), self._rawf(r, i), workers[i].served))

        for r in queue:
            self._st(r)
        if self._overloaded(now, queue, W):
            for r in queue:
                r.state["o"] = 1
                send(r, least(r))
            return out, None

        def prot(i):
            return [o for o in W[i] if not o.state.get("v")]

        def busy(i):
            return any(self._pending(o, now) for o in W[i])

        def free(i):
            if not W[i]:
                return True
            return len(W[i]) < self.hard and not prot(i) and not busy(i)

        ui = sum(1 for w in W for o in w if o.state.get("v")) + sum(
            1 for w in W for o in w if o.state.get("y") and any(not q.state.get("v") and q.first_token is not None for q in w))
        ut = sum(1 for r in queue if r.state.get("q")) + sum(
            1 for w in W for o in w if o.state.get("q") or (o.first_token is not None and o.first_token - o.arrival > self.tgate))

        def safe(r, i):
            P = prot(i)
            if not P:
                return True
            if len(P) >= self.cap:
                return False
            return min([self._slack(o, now) - r.state["pf"] for o in P] + [0.0]) - self.loss >= self.thr

        def pick(r):
            best, bk = -1, None
            for i in range(n):
                if len(W[i]) >= self.hard or busy(i):
                    continue
                f = self._f(r, i)
                if now + r.state["svc"] + f > r.arrival + self.tgate:
                    continue
                g = max((self._gen(o, now) for o in prot(i)), default=0.0)
                k = (not safe(r, i), -g + 2000.0 * f)
                if bk is None or k < bk:
                    best, bk = i, k
            return best

        Q = sorted(queue, key=lambda r: (now - r.arrival < self.maxwait, r.state.get("q", 0), r.state["pf"], r.id))
        for r in Q:
            st = r.state
            c = [i for i in range(n) if free(i)]
            if c:
                send(r, min(c, key=lambda i: (len(W[i]), self._f(r, i), i != r.home, workers[i].served)))
                continue
            lim = r.arrival + self.maxwait
            if now >= lim:
                st["x"] = 1
                send(r, least(r))
                continue
            if st.get("q"):
                wake = min(wake, lim)
                continue
            fs = [self._f(r, j) for j in range(n)]
            est = st["svc"] + min(fs)
            if now - r.arrival + est > self.tgate or st["pf"] > self.maxpair:
                st["q"] = 1
                ut += 1
                wake = min(wake, lim)
                continue
            dl = r.arrival + self.ttft - self.margin - st["svc"] - max(fs)
            if now < dl - 1e-4:
                g = max((self._gen(o, now) for i in range(n) for o in prot(i)), default=0.0)
                if g <= self.hgen:
                    wake = min(wake, dl)
                    continue
            j = pick(r)
            if j < 0:
                if any(busy(i) and len(W[i]) < self.hard for i in range(n)) and now - r.arrival + est < self.tgate - 0.02:
                    wake = min(wake, r.arrival + self.tgate - est - 0.02)
                    continue
                st["q"] = 1
                ut += 1
                wake = min(wake, lim)
                continue
            if safe(r, j):
                send(r, j, True)
                continue
            ai, at = self.I.bal - ui, self.T.bal - ut
            I, T = ai >= 1.0, at >= 1.0
            if not I and not T:
                I, T = ai + self.I.debt >= 1.0, at + self.T.debt >= 1.0
                if not I and not T:
                    st["ovf"] = 1
                    T = self.ovf == "hold"
            hold = (self.T.fill(ut) < self.I.fill(ui)) if I and T else T
            if hold:
                st["q"] = 1
                ut += 1
                wake = min(wake, lim)
            else:
                ui += 1
                send(r, j)
        return out, (None if wake == INF else wake)


def make_policy(params):
    return SlackPool(params)
