"""Capacity-aware least-loaded dispatch with a cache-aware tie-break. No parameters.

Each worker admits up to its own max-running-requests (`worker.cap`, set by the router from the launch config).
A request goes at once to the least-loaded worker with room. Ties go to the worker that served the prefix last,
then to the one that has served the most of it, then to the one that has served fewest requests. With several
single-request workers and one wider worker, the wider one takes a second request only when every other worker is
busy. Requests queue in arrival order only when all are full.
"""


class Policy:
    def __init__(self, params):
        if params:
            raise ValueError(f"overflow takes no parameters, got {sorted(params)}")

    def schedule(self, now, queue, workers):
        load = [len(w.inflight) for w in workers]
        out = []
        for r in queue:
            free = [i for i, w in enumerate(workers) if load[i] < w.cap]
            if not free:
                break
            i = min(free, key=lambda i: (load[i], i != r.home, -r.resident[i], workers[i].served, i))
            out.append((r.id, i))
            load[i] += 1
        return out, None


def make_policy(params):
    return Policy(params)
