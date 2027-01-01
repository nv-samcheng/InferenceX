"""Tail-budget admission for a pool of aggregated workers at mid load.

Each worker normally carries at most `cap` requests. When no worker has room, a request waits in the
router until just before its own TTFT deadline. At the deadline it is either kept waiting (spending one
slot of a TTFT-miss budget) or placed on a busier worker. Requests whose prefill alone would miss the
deadline are deferred the same way. Deferred requests run when some worker is lightly loaded, and at the
latest after `max_wait` seconds. Placement prefers workers with low load, no prefill in progress and the
prefix already resident.

Only observable state is used. The budget counts completed responses longer than one token.
For non-streamed responses a miss is inferred from the dispatch decision.
Stdlib only.
"""
INF = float("inf")

DEFAULTS = dict(
    ttft=0.499,        # TTFT target, seconds
    margin=0.08,       # release this long before the target
    cap=2,             # normal per-worker load
    hard=6,            # per-worker load allowed for on-time overflow
    budget=0.085,      # share of responses allowed to miss the TTFT target
    prior=100,         # initial allowance, in responses
    prior_w=0,         # extra initial allowance per worker
    release=1,         # deferred requests run on a worker with load < release
    late_release=None, # same for requests that miss regardless (default = release)
    late=1.0,          # defer at once if estimated service > late * ttft (0 disables)
    max_wait=30.0,     # bound on queue wait
    hold=1.0,          # fraction of the available slack used for waiting
    fetch_allow=0.5,   # fraction of the fetch cost reserved before the deadline
    gap=0.0,           # minimum spacing between prefills on one worker ...
    gap_min=2,         # ... once that worker carries at least this many requests
    max_backlog=0.3,   # avoid normal admission behind this much pending prefill (s)
    w_load=0.1, w_backlog=1.0, w_fetch=1.0,
    xf=0.05, xr=0.10,  # fetch cost: fixed + per 100K tokens
    ing=0.02, ingk=0.008,
    pscale=1.0,
    calib=True,        # learn a correction of the service estimate
    order="fifo",      # fifo | spf
    cap0=None,         # optional lower cap applied for the first `hold0` seconds
    hold0=0.0,
    guard=0.5,         # shorten holds by guard*ttft per unit of budget overuse
)


PRESETS = {
    "mi8": dict(ttft=0.499, margin=0.08, cap=3, cap0=2, hold0=0.2, hard=7, release=1),
    "mi16": dict(ttft=1.0, margin=0.12, cap=5, hard=9, release=2, gap=0.4, gap_min=3),
}


def pass_cost(n, ctx):
    """Estimated seconds for one TP8 prefill pass."""
    att = n * (ctx + n / 2) / 1e9
    return 0.0173 + 0.0143 * n / 1e3 + 0.0389 * att + (0.0186 if n > 1024 else 0) + (0.015 if n > 2047 else 0)


def prefill_cost(n, ctx, chunk=16384):
    n = max(1.0, n); s = 0.0
    while n > 0:
        k = min(n, chunk); s += pass_cost(k, ctx); n -= k; ctx += k
    return s


class MidTail:
    def __init__(self, params):
        p = dict(DEFAULTS); params = dict(params or {})
        t = params.pop("target", None)
        if t is not None:
            if t not in PRESETS:
                raise ValueError(f"unknown target {t}")
            p.update(PRESETS[t])
        for k, v in params.items():
            if k not in p:
                raise ValueError(f"unknown param {k}")
            p[k] = v
        self.__dict__.update(p)
        if self.late_release is None:
            self.late_release = self.release
        self.hard = max(self.hard, self.cap)
        self.n = 0; self.miss = 0; self.buffered = 0
        self.last = {}
        self.k = 1.0          # learned multiplier on the service estimate
        self.kf = 1.0         # learned multiplier on the fetch estimate
        self.nw = 1

    # ---- estimates
    def fetch(self, r, i):
        if r.home < 0 or i >= len(r.resident):
            return 0.0
        m = r.cached - r.resident[i]
        return (self.xf + self.xr * m / 1e5) * self.kf if m > 2048 else 0.0

    def init(self, r):
        st = r.state
        cached = max(0, min(r.cached, r.prompt))
        st["pf"] = prefill_cost(r.prompt - cached, cached) * self.pscale
        st["raw"] = st["pf"] + self.ing + self.ingk * r.prompt / 1e5
        st["est"] = st["raw"] * self.k
        fa = self.fetch_allow * self.kf * (self.xf + self.xr * cached / 1e5) if r.home >= 0 and cached > 2048 and self.nw > 1 else 0.0
        st["dl"] = max(0.0, (self.ttft - self.margin) * self.hold - st["est"] - fa)
        st["v"] = 2 if self.late and st["est"] > self.late * self.ttft else 0

    # ---- hooks
    def on_first_token(self, now, r):
        self.last[r.worker] = now

    def on_done(self, now, r, ok):
        if not ok or r.first_token is None or r.output <= 1:
            return
        st = r.state
        if now - r.first_token < 0.002 and r.output > 8:
            # Buffered (non-streamed) response: no TTFT signal, so judge by the dispatch decision.
            self.n += 1; self.buffered += 1
            if st.get("p"):
                self.miss += 1
            return
        if self.calib and st.get("clean") and r.dispatched is not None:
            obs = r.first_token - r.dispatched; f = st.get("f", 0.0)
            if f > 0:
                f0 = f / st.get("kf", 1.0)
                ratio = min(5.0, max(0.0, (obs - st["raw"] * self.k) / max(1e-3, f0)))
                self.kf = min(4.0, max(0.2, self.kf + 0.05 * (ratio - self.kf)))
            else:
                ratio = min(3.0, max(0.33, obs / max(1e-3, st["raw"])))
                self.k = min(2.0, max(0.6, self.k + 0.03 * (ratio - self.k)))
        self.n += 1
        if r.first_token - r.arrival > self.ttft:
            self.miss += 1

    # ---- scheduling
    def schedule(self, now, queue, workers):
        nw = self.nw = len(workers)
        load = [0] * nw; back = [0.0] * nw; live = 0; pend = 0
        for i, w in enumerate(workers):
            load[i] = len(w.inflight)
            for o in w.inflight:
                st = o.state
                live += 1
                if o.first_token is None:
                    pf = st.get("pf", 0.05)
                    el = now - (o.dispatched if o.dispatched is not None else now) - st.get("f", 0.0)
                    if self.buffered > self.n / 2:
                        if st.get("p"):
                            pend += 1
                        continue
                    if el < 3 * pf + 1.0:
                        back[i] += max(0.01, pf - max(0.0, el))
                    if st.get("p") or now - o.arrival > self.ttft:
                        pend += 1
                elif o.first_token - o.arrival > self.ttft:
                    pend += 1
        fresh, held = [], []
        for r in queue:
            if "est" not in r.state:
                self.init(r)
            (held if r.state["v"] else fresh).append(r)
        if self.order == "spf" and len(fresh) > 1:
            fresh.sort(key=lambda r: r.state["pf"])
        N = self.n + live + len(queue) + self.prior + self.prior_w * nw
        used = [self.miss + pend + len(held)]
        out = []; wake = INF

        def room():
            return used[0] + 1 <= self.budget * N
        paced = self.gap > 0
        u = used[0] / max(1e-9, self.budget * N)
        h0 = self.hold0
        cut = self.guard * self.ttft * max(0.0, u - 1.0) if self.budget > 0 else 0.0

        def pick(r, lim, kind):
            nonlocal wake
            best, bc = -1, INF
            for i in range(nw):
                if load[i] >= lim:
                    continue
                if kind == 0:
                    if back[i] > self.max_backlog:
                        continue
                    if paced and load[i] >= self.gap_min:
                        if back[i] > 0:
                            continue
                        t = self.last.get(i, -INF) + self.gap
                        if now < t:
                            wake = min(wake, t); continue
                elif kind == 2 and back[i] > 0:
                    continue
                c = (self.w_load * load[i] + self.w_backlog * back[i] + self.w_fetch * self.fetch(r, i)
                     - (1e-4 if i == r.home else 0.0) + 1e-7 * workers[i].served)
                if c < bc:
                    best, bc = i, c
            return best

        def send(r, i):
            st = r.state; f = self.fetch(r, i)
            st["f"] = f; st["clean"] = back[i] == 0
            if f > 0: st["kf"] = self.kf
            if st["v"] or now + st["est"] + f + back[i] > r.arrival + self.ttft:
                st["p"] = 1
                if not st["v"]:
                    used[0] += 1
            load[i] += 1; back[i] += st["pf"]; out.append((r.id, workers[i].idx))

        for r in fresh:
            st = r.state
            lim = self.cap
            if self.cap0 is not None and now < r.arrival + h0 - 1e-6:
                lim = self.cap0
            i = pick(r, lim, 0)
            if i >= 0:
                send(r, i); continue
            if lim < self.cap:
                wake = min(wake, r.arrival + h0)
            dl = r.arrival + st["dl"] - cut
            if now < dl - 1e-6:
                wake = min(wake, dl); continue
            if room():
                st["v"] = 1; used[0] += 1; held.append(r); continue
            i = pick(r, self.hard, 1)
            if i >= 0:
                send(r, i)
            else:
                st["v"] = 1; used[0] += 1; held.append(r)

        if len(held) > 1:
            held.sort(key=lambda r: r.arrival)
        for r in held:
            st = r.state
            exp = r.arrival + self.max_wait
            if now >= exp - 1e-6:
                i = pick(r, self.hard, 1)  # otherwise the next completion frees a slot
            else:
                i = pick(r, self.late_release if st["v"] == 2 else self.release, 2)
                if i < 0:
                    wake = min(wake, exp)
            if i >= 0:
                send(r, i)
        return out, (None if wake == INF else wake)


def make_policy(params):
    return MidTail(params)
