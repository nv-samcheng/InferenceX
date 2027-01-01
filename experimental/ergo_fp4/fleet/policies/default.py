"""Default admission policy for the pooled router.

params:
  cap        hard limit of in-flight requests per worker (default 1)
  soft       limit applied while a request has waited less than `hold` seconds (default = cap)
  hold       seconds to wait for a worker under `soft` before allowing `cap` (default 0)
  order      "fcfs" or "spf" (shortest estimated uncached prefill first)
  max_wait   with spf, requests older than this go first (default 30 s)
  mode       "pool" or "sticky" (always the home worker)
  slack      extra load tolerated on a resident worker (default 0)
  cold       below this many reusable tokens a request is placed freely (default 4096)
  near       a worker counts as resident if it holds within `near` tokens of the best (default 4096)
  max_move   never move a prefix needing more than this many fetched tokens (default unlimited)
  move_wait  seconds to wait for a resident worker before moving (default 0)
"""
INF = float("inf")


class Policy:
    def __init__(self, p):
        self.cap = int(p.get("cap", 1))
        self.soft = int(p.get("soft", self.cap))
        self.hold = float(p.get("hold", 0.0))
        self.order = p.get("order", "fcfs")
        self.max_wait = float(p.get("max_wait", 30.0))
        self.mode = p.get("mode", "pool")
        self.slack = int(p.get("slack", 0))
        self.cold = int(p.get("cold", 4096))
        self.near = int(p.get("near", 4096))
        self.max_move = float(p.get("max_move", INF))
        self.move_wait = float(p.get("move_wait", 0.0))
        self.pinned = {}

    def _least(self, load, workers, pref=-1):
        return min(range(len(load)), key=lambda i: (load[i], i != pref, workers[i].served, i))

    def schedule(self, now, queue, workers):
        load = [len(w.inflight) for w in workers]
        out, wake = [], None

        def later(t):
            nonlocal wake
            if t > now and (wake is None or t < wake):
                wake = t

        reqs = queue
        if self.order == "spf" and len(queue) > 1:
            reqs = sorted(queue, key=lambda r: (0, r.arrival) if now - r.arrival >= self.max_wait
                          else (1, r.prompt - r.cached))
        for r in reqs:
            waited = now - r.arrival
            lim = self.cap if waited >= self.hold - 1e-6 else self.soft
            if lim < self.cap:
                later(r.arrival + self.hold)
            if self.mode == "sticky":
                key = r.session or r.id
                h = self.pinned.get(key)
                if h is None:
                    h = r.home if r.home >= 0 and r.cached >= self.cold else self._least(load, workers)
                    self.pinned[key] = h
                if load[h] < lim:
                    out.append((r.id, h)); load[h] += 1
                continue
            h = r.home
            cold = h < 0 or r.cached < self.cold
            if not cold:
                for i, have in enumerate(r.resident):
                    if have >= r.cached - self.near and load[i] < load[h]:
                        h = i
            b = self._least(load, workers, -1 if cold else h)
            if load[b] >= lim:
                if self.hold <= 0:
                    break
                continue
            pick = b
            if not cold:
                if load[h] < lim and load[h] <= load[b] + self.slack:
                    pick = h
                elif load[h] < self.soft <= load[b]:
                    pick = h
                elif r.cached - r.resident[b] > self.max_move or waited < self.move_wait - 1e-6:
                    if load[h] < lim and waited >= self.hold - 1e-6:
                        pick = h
                    else:
                        later(r.arrival + self.move_wait)
                        continue
            out.append((r.id, pick))
            load[pick] += 1
        return out, wake


def make_policy(params):
    return Policy(params)
