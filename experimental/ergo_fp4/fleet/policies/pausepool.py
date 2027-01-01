"""pausepool: tail-budget admission for a small fleet whose workers pause the older decoder.

Router policy for the pool router. Stdlib only. Each worker must run
SGLANG_OPT_ERGO_DECODE_PAUSE=newestfirst.

A worker normally runs one protected request. A newcomer goes to a worker with no protected request.
When there is none it waits in the router for as long as its first token can still meet `ttft`. Then
  - it keeps waiting (TTFT budget), or
  - it is sent to the busy worker whose protected request has generated the most tokens, and that
    worker pauses the older request (ITL budget).
The fuller budget pays. A request that can no longer meet `tgate` waits without extra charge.
When both budgets are spent the request is dispatched anyway (ovf="pair"), as a plain router would.
Each budget is a token bucket that starts empty, earns a fixed share per completed response with more
than one output token, banks a bounded surplus and may borrow a bounded amount. Both are charged for
every measured miss. A non-streamed response has no timing, so it is judged by its dispatch decision.

Inputs: arrival, first-token and completion times, estimated lengths, output length after completion.
Queue wait is bounded by `maxwait`. A flood of queued requests, or sustained load on every worker,
switches to plain least-loaded dispatch until the fleet calms down.

params (seconds unless noted):
  target    preset "mi1" or "mi1l3"; other params override it
  gate      ITL per output token counted as a miss
  tgate     TTFT counted as a miss; ttft is what the hold deadline aims at
  itl       expected ITL per token at batch 1 (corrected online)
  ib, tb    share of responses that may miss gate / tgate
  bank, debt  requests' worth of credit per worker that may be banked / borrowed
  hard      most requests on one worker; keep at or below the worker's max-running-requests
  hgen      skip the hold when some protected request has generated more than this many tokens
  maxpair   longest estimated prefill that may displace another request
"""
from collections import deque

INF = float("inf")
PRESETS = {
    "mi1": dict(gate=1.53e-3, itl=1.39e-3),
    "mi1l3": dict(gate=1.325e-3, itl=1.22e-3),
}
DEFAULTS = dict(gate=1.53e-3, tgate=0.569, ttft=0.52, itl=1.39e-3, ib=0.09, tb=0.09, bank=150.0, debt=100.0,
                margin=0.04, maxwait=30.0, hard=4, maxpair=0.4, hgen=1500.0,
                xf=0.01, xr=0.07, ing=0.025, ingk=0.008, pscale=1.0, calib=True, ovf="pair",
                flood=4.0, sattime=60.0, recover=5.0)


def prefill_est(new, ctx):
    """Seconds from launch to first token for one prefill on TP8."""
    u = max(1.0, float(new))
    c = max(0.0, float(ctx))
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


class PausePool:
    def __init__(self, params):
        params = dict(params or {})
        p = dict(DEFAULTS)
        p.update(PRESETS[params.pop("target", "mi1")])
        for k, v in params.items():
            if k not in p:
                raise ValueError(f"unknown param {k}")
            p[k] = v
        if p["ovf"] not in ("pair", "hold") or p["hard"] < 1 or p["maxwait"] <= 0:
            raise ValueError("bad pausepool params")
        self.__dict__.update(p)
        self.I = self.T = None
        self.workers = []
        self.off, self.fk, self.ik, self.pk = 0.0, 1.0, 1.0, 1.0
        self.c_p = deque(maxlen=40)
        self.c_off, self.c_f, self.c_i = deque(maxlen=60), deque(maxlen=40), deque(maxlen=60)
        self.over = False
        self.sat = self.calm = self.dip = None

    # ------------------------------------------------------------ estimates
    def _st(self, r):
        st = r.state
        if "pf" not in st:
            new = r.prompt - r.cached
            pf = prefill_est(new, r.cached) * self.pscale
            if new >= 2048:
                st["p0"] = round(pf, 4)
                pf *= self.pk
            st["pf"] = round(pf, 4)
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

    def _gen(self, o, now):
        t0 = o.first_token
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
        for o in self.workers[r.worker].inflight:
            if o is not r and o.first_token is not None and not o.state.get("v"):
                o.state["v"] = 1
        st.pop("y", None)

    def on_done(self, now, r, ok):
        st = r.state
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
        if st.get("clean") and "p0" in st and not st.get("f"):
            obs = r.first_token - r.dispatched - (st["raw"] - st["pf"]) - self.off
            self.c_p.append(min(1.5, max(0.6, obs / st["p0"])))
            if len(self.c_p) >= 8:
                self.pk = _med(self.c_p)
        if st.get("clean") and st["pf"] < 0.5:
            obs = r.first_token - r.dispatched - st["raw"]
            f = st.get("f", 0.0)
            if f > 0:
                self.c_f.append(min(4.0, max(0.0, (obs - self.off) / f)))
                if len(self.c_f) >= 8:
                    self.fk = max(0.3, _med(self.c_f))
            elif "p0" not in st:
                self.c_off.append(min(0.3, max(-0.05, obs)))
                if len(self.c_off) >= 8:
                    self.off = _med(self.c_off)
            if not st.get("v") and r.output >= 100:
                self.c_i.append(min(1.3, max(0.8, itl / self.itl)))
                if len(self.c_i) >= 8:
                    self.ik = _med(self.c_i)

    # ------------------------------------------------------------ overload
    def _overloaded(self, now, queue, W):
        n = len(W)
        total = len(queue) + sum(len(w) for w in W)
        trip = len(queue) > self.flood * n
        busy = total >= 3 * n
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
        out, wake = [], INF

        def send(r, i):
            st = r.state
            st["f"] = round(self._rawf(r, i), 4)
            if W[i]:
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

        def pick(r):
            best, bk = -1, None
            for i in range(n):
                if len(W[i]) >= self.hard or busy(i):
                    continue
                f = self._f(r, i)
                if now + r.state["svc"] + f > r.arrival + self.tgate:
                    continue
                g = max((self._gen(o, now) for o in prot(i)), default=0.0)
                k = -g + 2000.0 * f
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
    return PausePool(params)
