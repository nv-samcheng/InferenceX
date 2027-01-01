"""Least-loaded PD router with a global decode admission queue. Stdlib only.

Usage: FLEET_RUN=RUN python3 pd_admission.py PARAMS_JSON

Each generation request gets one bootstrap room and is sent to a prefill worker and a decode
worker, as sgl-router does. The decode worker is the least loaded one in the whole fleet, and
the decode leg may wait in a global queue.

Policy (router.params in fleet.yaml):
  bind      early  hold the request until a decode slot is granted, then send both legs
            mixed  send the prefill leg at once; send the decode leg when a slot is granted
            late   as mixed, but queue for decode only after prefill reports completion
                   (UDP datagram "<room>" to {ROUTER_NOTIFY} from the prefill scheduler), or after `late_max` s
            mixed and late need --optimistic-prefill-attempts > 0 on prefill.
  cap       max requests in flight per decode worker
  soft      prefer workers below this load (default cap)
  deadline  seconds after arrival before a request may exceed `soft` (up to cap)
  over      least | pack   choice among workers between soft and cap
  budget    share of requests allowed to miss `gate`; such requests keep waiting for a worker
            below `soft`, up to `holdmax` seconds after arrival
  gate      TTFT target in seconds used to count misses
  prior     pseudo-count added to the request total for the budget
  affinity  break load ties in favor of the session's previous decode worker

Decisions use arrival time, queue state and in-flight counts only. The client's output limit
is never read. Completed one-token responses are left out
of the budget accounting. Non-streaming responses reveal no first-token time, so they are counted
when the prefill leg and the decode grant are both done, and a held request counts as a miss.
"""
import asyncio
import json
import os
import random
import signal
import socket
import sys
import time
import traceback
import uuid
from pathlib import Path

try:
    import orjson
    loads, dumps = orjson.loads, orjson.dumps
except ImportError:
    loads = json.loads

    def dumps(o):
        return json.dumps(o, separators=(",", ":")).encode()

GEN_PATHS = (b"/v1/chat/completions", b"/v1/completions", b"/generate")
HOP = {b"connection", b"keep-alive", b"proxy-connection", b"transfer-encoding", b"content-length",
       b"host", b"expect", b"te", b"upgrade", b"accept-encoding"}
FWD = {b"authorization", b"x-request-id", b"x-correlation-id", b"traceparent", b"tracestate"}
DEFAULTS = dict(bind="early", cap=64, soft=None, deadline=0.0, over="least", budget=0.0, gate=0.5,
                prior=150, holdmax=20.0, late_max=30.0, affinity=True)
now = time.monotonic


def log(*a):
    print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)


class Req:
    __slots__ = ("id", "rid", "room", "arrival", "wall", "session", "nbytes", "p", "d", "fut",
                 "queued", "dispatched", "prefilled", "pdone", "first", "done", "held", "usage", "load",
                 "qn", "ptask", "sent", "counted", "pol", "stream")


class Worker:
    def __init__(self, idx, w):
        self.idx, self.host, self.port = idx, w["head_ip"], int(w["port"])
        self.boot = 8998
        self.name = w.get("name", str(idx))
        self.inflight = 0
        self.served = 0
        self.sessions = 0
        self.idle = []


# ---------------------------------------------------------------- HTTP helpers
class Closed(Exception):
    pass


class PrefillFailed(Exception):
    def __init__(self, code, body):
        super().__init__(code)
        self.code, self.body = code, body


async def read_head(r):
    try:
        raw = await r.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, ConnectionError) as e:
        raise Closed() from e
    lines = raw[:-4].split(b"\r\n")
    hdrs = []
    for ln in lines[1:]:
        k, _, v = ln.partition(b":")
        hdrs.append((k.strip(), v.strip()))
    return lines[0], hdrs


def hget(hdrs, name, default=b""):
    for k, v in hdrs:
        if k.lower() == name:
            return v
    return default


async def read_body(r, hdrs, until_eof=False):
    if b"chunked" in hget(hdrs, b"transfer-encoding").lower():
        parts = []
        while True:
            n = int((await r.readuntil(b"\r\n")).split(b";")[0], 16)
            if n == 0:
                while (await r.readuntil(b"\r\n")) != b"\r\n":
                    pass
                return b"".join(parts)
            parts.append(await r.readexactly(n))
            await r.readexactly(2)
    cl = hget(hdrs, b"content-length")
    if cl:
        return await r.readexactly(int(cl))
    return await r.read() if until_eof else b""


def head(first, hdrs, extra):
    out = [first]
    out += [k + b": " + v for k, v in hdrs if k.lower() not in HOP]
    out += [k + b": " + v for k, v in extra]
    return b"\r\n".join(out) + b"\r\n\r\n"


def nodelay(w):
    s = w.get_extra_info("socket")
    if s is not None:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def respond(w, code, obj, reason=b"OK"):
    body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    w.write(b"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
            % (code, reason, len(body)) + body)


def find_usage(tail):
    i = tail.rfind(b'"usage":{')
    if i < 0:
        i = tail.rfind(b'"usage": {')
    if i < 0:
        return None
    j = tail.index(b"{", i)
    depth = 0
    for k in range(j, min(len(tail), j + 2000)):
        c = tail[k]
        if c == 123:
            depth += 1
        elif c == 125:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(tail[j:k + 1])
                except ValueError:
                    return None
    return None


def splice(body, fields):
    """Append top-level fields to a JSON object without re-encoding it."""
    end = body.rfind(b"}")
    start = body.find(b"{")
    if end < 0 or start < 0:
        raise ValueError("body is not a JSON object")
    inner = dumps(fields)[1:-1]
    empty = not body[start + 1:end].strip()
    return body[:end] + (b"" if empty else b",") + inner + b"}"


# ---------------------------------------------------------------- admission policy
class Policy:
    def __init__(self, params, nd):
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown params {sorted(unknown)}")
        self.__dict__.update(DEFAULTS)
        self.__dict__.update(params)
        if self.bind not in ("early", "mixed", "late") or self.over not in ("least", "pack"):
            raise ValueError("bad bind/over")
        self.soft = min(self.soft or self.cap, self.cap)
        self.n = nd
        self.total = 0   # requests seen (minus completed one-token responses)
        self.miss = 0    # requests whose TTFT exceeded gate

    def can_hold(self, held):
        return self.budget > 0 and self.miss + held + 1 <= self.budget * (self.total + self.prior)

    def pick(self, D, late, home=-1):
        best = None
        for w in D[:self.n]:
            if w.inflight < self.soft and (best is None or w.inflight < best.inflight or (
                    w.inflight == best.inflight and (w.idx == home or (best.idx != home and w.served < best.served)))):
                best = w
        if best is not None or not late:
            return best
        for w in D[:self.n]:
            if w.inflight < self.cap:
                if best is None or (w.inflight > best.inflight if self.over == "pack" else w.inflight < best.inflight):
                    best = w
        return best

    def schedule(self, t, queue, D, homes):
        """Grant slots in place. Returns (remaining queue, next wake time or None)."""
        if self.budget > 0 and len(queue) > 1:
            queue = sorted(queue, key=lambda r: (r.held, r.queued))
        held = sum(1 for r in queue if r.held)
        keep, wake, blocked = [], None, False
        for r in queue:
            home = homes.get(r.session, -1) if self.affinity else -1
            w = None
            if not blocked:
                w = self.pick(D, False, home)
                if w is None:
                    age = t - r.arrival
                    if r.held:
                        if age >= self.holdmax:
                            w = self.pick(D, True, home)
                        else:
                            x = r.arrival + self.holdmax
                            wake = x if wake is None else min(wake, x)
                    elif age >= self.deadline:
                        if self.can_hold(held):
                            r.held = True
                            held += 1
                            x = r.arrival + self.holdmax
                            wake = x if wake is None else min(wake, x)
                        else:
                            w = self.pick(D, True, home)
                            blocked = w is None
                    else:
                        x = r.arrival + self.deadline
                        wake = x if wake is None else min(wake, x)
            if w is None:
                keep.append(r)
            else:
                self.grant(r, w, t, D, len(queue))
        return keep, wake

    @staticmethod
    def grant(r, w, t, D, qn):
        r.load = [x.inflight for x in D]
        r.qn = qn
        w.inflight += 1
        w.served += 1
        r.d, r.dispatched = w, t
        r.fut.set_result(w)


def check(params, roles, workers):
    """Reject settings this fleet cannot serve. Called when the release is rendered."""
    if set(roles) != {"prefill", "decode"}:
        raise ValueError("pd_admission needs prefill and decode roles")
    policy = Policy(params, workers["decode"])
    if policy.bind != "early" and not roles["prefill"]["args"].get("optimistic-prefill-attempts"):
        raise ValueError("mixed and late binding need optimistic-prefill-attempts on prefill")
    if policy.bind == "late" and not any(
        v == "{ROUTER_NOTIFY}" for v in roles["prefill"]["env"].values()
    ):
        raise ValueError("late binding needs prefill notices sent to {ROUTER_NOTIFY}")


class Notify(asyncio.DatagramProtocol):
    def __init__(self, router):
        self.router = router

    def datagram_received(self, data, addr):
        for tok in data.split():
            try:
                self.router.prefilled(int(tok))
            except ValueError:
                pass


# ---------------------------------------------------------------- router
class Router:
    def __init__(self, run, params, layout):
        ws = layout["workers"]
        self.P = [Worker(i, w) for i, w in enumerate(x for x in ws if x["role"] == "prefill")]
        self.D = [Worker(i, w) for i, w in enumerate(x for x in ws if x["role"] == "decode")]
        self.queue, self.waiting = [], {}
        self.phome, self.dhome = {}, {}
        self.seq = 0
        self.timer = None
        self.stats = dict(done=0, failed=0, cancelled=0, held=0, notified=0, late_timeout=0)
        self.jlog = open(run / "router.jsonl", "x", buffering=1 << 16)
        self.bg = set()
        self.pol = Policy(params, len(self.D))
        log("policy", params)

    def spawn(self, coro):
        t = asyncio.ensure_future(coro)
        self.bg.add(t)
        t.add_done_callback(self.bg.discard)
        return t

    def pump(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if not self.queue:
            return
        t = now()
        self.queue, wake = self.pol.schedule(t, self.queue, self.D, self.dhome)
        if self.queue:
            delay = 0.5 if wake is None else min(0.5, max(0.001, wake - t))
            self.timer = asyncio.get_running_loop().call_later(delay, self.pump)

    def enqueue(self, r):
        r.queued = now()
        self.queue.append(r)
        self.pump()

    def prefilled(self, room):
        r = self.waiting.pop(room, None)
        self.stats["notified"] += 1
        if r is not None:
            r.prefilled = now()
            if r.queued is None:
                self.enqueue(r)

    # ---- upstream
    async def connect(self, w):
        while w.idle:
            ur, uw = w.idle.pop()
            if not ur.at_eof() and not uw.is_closing() and ur.exception() is None:
                return ur, uw
            uw.close()
        ur, uw = await asyncio.open_connection(w.host, w.port, limit=1 << 20)
        nodelay(uw)
        return ur, uw

    def request_bytes(self, w, first, hdrs, body, gen=True):
        if gen:
            hdrs = [(k, v) for k, v in hdrs if k.lower() in FWD or k.lower().startswith((b"x-request-id-", b"x-sglext-"))]
            hdrs.append((b"Content-Type", b"application/json"))
        extra = [(b"Host", f"{w.host}:{w.port}".encode())]
        if body or first.startswith(b"POST"):
            extra.append((b"Content-Length", str(len(body)).encode()))
        return head(first, hdrs, extra) + body

    async def call(self, w, data):
        """Send and buffer a whole response. PD legs are never retried on the same room."""
        ur, uw = await self.connect(w)
        try:
            uw.write(data)
            await uw.drain()
            first, rh = await read_head(ur)
            body = await read_body(ur, rh, until_eof=True)
        except BaseException:
            uw.close()
            raise
        if hget(rh, b"connection").lower() != b"close" and (hget(rh, b"content-length") or hget(rh, b"transfer-encoding")):
            w.idle.append((ur, uw))
        else:
            uw.close()
        return int(first.split()[1]), body

    async def abort(self, w, rid):
        try:
            await asyncio.wait_for(self.call(w, self.request_bytes(
                w, b"POST /abort_request HTTP/1.1", [], dumps({"rid": rid, "abort_all": False}))), 5)
        except Exception as e:
            log("abort failed", w.name, repr(e))

    async def prefill_leg(self, r, first, hdrs, body):
        r.p.inflight += 1
        try:
            code, out = await self.call(r.p, self.request_bytes(r.p, first, hdrs, body))
            r.pdone = now()
            if code != 200:
                return code, out
            if out[:16].lstrip().startswith(b"data:") and b'"error"' in out:
                for line in out.split(b"\n"):
                    if line.startswith(b"data:") and b'"error"' in line:
                        try:
                            o = json.loads(line[5:])
                        except ValueError:
                            continue
                        if isinstance(o, dict) and o.get("error"):
                            e = o["error"]
                            c = e.get("code") if isinstance(e, dict) else None
                            return (c if isinstance(c, int) and 400 <= c < 600 else 502), line[5:].strip()
            return 200, b""
        except (Closed, OSError, asyncio.IncompleteReadError) as e:
            return 502, json.dumps({"error": f"prefill unavailable: {e!r}"}).encode()
        finally:
            r.p.inflight -= 1

    async def guarded(self, r, coro):
        """Await coro unless the prefill leg fails first."""
        def check():
            if r.ptask.done() and not r.ptask.cancelled():
                code, out = r.ptask.result()
                if code != 200:
                    raise PrefillFailed(code, out)
        task = asyncio.ensure_future(coro)
        try:
            check()
            if not r.ptask.done():
                await asyncio.wait((task, r.ptask), return_when=asyncio.FIRST_COMPLETED)
                if not task.done():
                    check()
            return await task
        except BaseException:
            if task.done() and not task.cancelled() and task.exception() is None:
                res = task.result()
                if isinstance(res, tuple):
                    res[1].close()
            raise
        finally:
            if not task.done():
                task.cancel()

    def first_token(self, r):
        r.first = now()
        if r.stream:
            self.count(r, r.first - r.arrival > r.pol.gate)
        else:
            self.count_unstreamed(r, force=True)

    def count_unstreamed(self, r, force=False):
        if r.counted or (r.done is not None and not force):
            return
        t = max(r.dispatched, r.pdone or r.dispatched)
        self.count(r, r.held or t - r.arrival > r.pol.gate)

    def count(self, r, miss):
        pol = r.pol
        if pol is self.pol:
            pol.total += 1
            r.counted = 2 if miss else 1
            if miss:
                pol.miss += 1

    async def relay(self, w, ur, uw, first, rh, cw, r=None):
        code = int(first.split()[1])
        chunked = b"chunked" in hget(rh, b"transfer-encoding").lower()
        cl = hget(rh, b"content-length")
        keep = hget(rh, b"connection").lower() != b"close"
        tail = b""
        try:
            if chunked:
                cw.write(head(first, rh, [(b"Transfer-Encoding", b"chunked")]))
                while True:
                    line = await ur.readuntil(b"\r\n")
                    n = int(line.split(b";")[0], 16)
                    if n == 0:
                        while (await ur.readuntil(b"\r\n")) != b"\r\n":
                            pass
                        cw.write(b"0\r\n\r\n")
                        break
                    data = await ur.readexactly(n + 2)
                    cw.write(line + data)
                    if r is not None:
                        if r.first is None:
                            self.first_token(r)
                        tail = (tail + data[:-2])[-4096:]
                    await cw.drain()
            else:
                if cl:
                    data = await ur.readexactly(int(cl))
                else:
                    data = await ur.read()
                    keep = False
                cw.write(head(first, rh, [(b"Content-Length", str(len(data)).encode())]) + data)
                if r is not None:
                    self.first_token(r)
                    tail = data[-8192:]
            await cw.drain()
        except BaseException:
            uw.close()
            raise
        if keep:
            w.idle.append((ur, uw))
        else:
            uw.close()
        if r is not None:
            r.usage = find_usage(tail)
        return code

    async def decode_head(self, w, data):
        ur, uw = await self.connect(w)
        try:
            uw.write(data)
            await uw.drain()
            first, rh = await read_head(ur)
            return ur, uw, first, rh
        except BaseException:
            uw.close()
            raise

    def choose_p(self, r):
        if len(self.P) == 1:
            return self.P[0]
        i = self.phome.get(r.session) if r.session else None
        if i is None:
            i = min(self.P, key=lambda p: (p.sessions, p.inflight) if r.session else (p.inflight, p.served)).idx
            if r.session:
                self.phome[r.session] = i
                self.P[i].sessions += 1
        return self.P[i]

    async def serve(self, r, first, hdrs, body, cw):
        try:
            d = loads(body)
            if not isinstance(d, dict):
                raise ValueError
        except ValueError:
            respond(cw, 400, {"error": "invalid JSON body"}, b"Bad Request")
            return 400
        r.stream = bool(d.get("stream"))
        r.p = self.choose_p(r)
        r.p.served += 1
        fields = {"bootstrap_host": r.p.host, "bootstrap_port": r.p.boot, "bootstrap_room": r.room}
        if d.get("rid") is None:
            r.rid = fields["rid"] = uuid.uuid4().hex
        if any(k in d for k in fields):
            d.update(fields)
            body = dumps(d)
        else:
            body = splice(body, fields)
        del d
        pol = r.pol
        try:
            if pol.bind == "early":
                self.enqueue(r)
                await asyncio.shield(r.fut)
            r.sent = True
            r.ptask = self.spawn(self.prefill_leg(r, first, hdrs, body))
            if pol.bind != "early":
                self.waiting[r.room] = r
                if pol.bind == "mixed":
                    self.enqueue(r)
                else:
                    asyncio.get_running_loop().call_later(pol.late_max, self.late_timeout, r)
                await self.guarded(r, asyncio.shield(r.fut))
            if r.session:
                self.dhome[r.session] = r.d.idx
            if not r.stream:
                r.ptask.add_done_callback(lambda _: self.count_unstreamed(r))
            ur, uw, f2, rh = await self.guarded(r, self.decode_head(r.d, self.request_bytes(r.d, first, hdrs, body)))
            code = await self.relay(r.d, ur, uw, f2, rh, cw, r)
            if code != 200:
                self.cleanup(r, decode=False)
            return code
        except PrefillFailed as e:
            self.cleanup(r, prefill=False)
            log("prefill failed", e.code, e.body[:300])
            respond(cw, e.code if 400 <= e.code < 600 else 502, e.body or b"{}", b"Prefill Failed")
            return e.code
        except BaseException:
            self.cleanup(r)
            raise

    def late_timeout(self, r):
        if r.queued is None and r.done is None:
            self.stats["late_timeout"] += 1
            self.enqueue(r)

    def cleanup(self, r, prefill=True, decode=True):
        if not r.sent:
            return
        r.sent = False
        if r.ptask is not None and not r.ptask.done():
            r.ptask.cancel()
            if prefill and r.rid:
                self.spawn(self.abort(r.p, r.rid))
        if decode and r.rid and r.d is not None:
            self.spawn(self.abort(r.d, r.rid))

    def new_req(self, hdrs, body):
        r = Req()
        self.seq += 1
        r.id, r.arrival, r.wall = self.seq, now(), time.time()
        r.session = hget(hdrs, b"x-correlation-id").decode("latin-1")
        r.room = random.getrandbits(62)
        r.nbytes = len(body)
        r.rid = r.p = r.d = r.queued = r.dispatched = r.prefilled = r.pdone = r.first = r.done = None
        r.usage = r.load = r.ptask = None
        r.qn = r.counted = 0
        r.held = r.sent = r.stream = False
        r.pol = self.pol
        r.fut = asyncio.get_running_loop().create_future()
        return r

    def finish(self, r, status):
        r.done = now()
        self.waiting.pop(r.room, None)
        if r.d is not None:
            r.d.inflight -= 1
        elif r.queued is not None:
            self.queue = [q for q in self.queue if q is not r]
        u = r.usage or {}
        out = u.get("completion_tokens")
        if r.counted and r.pol is self.pol and out is not None and out <= 1:
            self.pol.total -= 1
            self.pol.miss -= r.counted == 2
        self.stats["done" if status == 200 else "cancelled" if status == "cancelled" else "failed"] += 1
        self.stats["held"] += r.held
        rel = lambda x: None if x is None else round(x - r.arrival, 4)
        self.jlog.write(json.dumps(dict(
            id=r.id, t=round(r.wall, 4), s=r.session, p=r.p.idx if r.p else -1,
            d=r.d.idx if r.d else -1, nb=r.nbytes, q=rel(r.queued), disp=rel(r.dispatched), pf=rel(r.prefilled),
            pd=rel(r.pdone), ft=rel(r.first), end=rel(r.done), st=status, held=r.held, pt=u.get("prompt_tokens"),
            out=out, hit=(u.get("prompt_tokens_details") or {}).get("cached_tokens"), load=r.load, qn=r.qn)) + "\n")
        self.pump()

    async def handle(self, cr, cw):
        nodelay(cw)
        nxt = None
        try:
            while True:
                first, hdrs = await (nxt if nxt is not None else read_head(cr))
                nxt = None
                parts = first.split()
                if len(parts) != 3:
                    return
                method, path = parts[0], parts[1].split(b"?")[0]
                if hget(hdrs, b"expect").lower() == b"100-continue":
                    cw.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                body = await read_body(cr, hdrs)
                if method == b"POST" and path in GEN_PATHS:
                    r = self.new_req(hdrs, body)
                    task = asyncio.ensure_future(self.serve(r, first, hdrs, body, cw))
                    nxt = asyncio.ensure_future(read_head(cr))
                    status = "cancelled"
                    try:
                        await asyncio.wait((task, nxt), return_when=asyncio.FIRST_COMPLETED)
                        if not task.done():
                            if nxt.exception() is not None:
                                task.cancel()
                                await asyncio.gather(task, return_exceptions=True)
                                return
                            await asyncio.wait((task,))
                        if task.exception():
                            status = "error"
                            log("upstream error", repr(task.exception()))
                            if r.first is None:
                                respond(cw, 502, {"error": "upstream unavailable"}, b"Bad Gateway")
                                await cw.drain()
                            return
                        status = task.result()
                    finally:
                        if not task.done():
                            task.cancel()
                        self.finish(r, status)
                else:
                    w = self.D[0]
                    try:
                        ur, uw, f2, rh = await self.decode_head(w, self.request_bytes(w, first, hdrs, body, gen=False))
                        await self.relay(w, ur, uw, f2, rh, cw)
                    except (Closed, OSError, asyncio.IncompleteReadError):
                        respond(cw, 502, {"error": "upstream unavailable"}, b"Bad Gateway")
                        await cw.drain()
                        return
                await cw.drain()
                if hget(hdrs, b"connection").lower() == b"close":
                    return
        except (Closed, ConnectionError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError):
            pass
        except Exception:
            log("handler error", traceback.format_exc())
        finally:
            if nxt is not None:
                nxt.cancel()
                nxt.add_done_callback(lambda f: f.cancelled() or f.exception())
            cw.close()


async def main():
    run = Path(os.environ["FLEET_RUN"])
    layout = json.loads((run / "layout.json").read_text())
    router = Router(run, json.loads(sys.argv[1]), layout)
    port = int(layout["router_port"])
    loop = asyncio.get_running_loop()
    await loop.create_datagram_endpoint(lambda: Notify(router), local_addr=("0.0.0.0", port + 1))
    srv = await asyncio.start_server(router.handle, "0.0.0.0", port, limit=1 << 20, backlog=1024)
    log(f"listening on {port} with {len(router.P)}P+{len(router.D)}D")
    stop = asyncio.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)

    async def flusher():
        while True:
            await asyncio.sleep(2)
            router.jlog.flush()
    fl = asyncio.ensure_future(flusher())
    await stop.wait()
    fl.cancel()
    srv.close()
    (run / "router.stats.json").write_text(json.dumps(router.stats))
    router.jlog.close()


if __name__ == "__main__":
    os.umask(0o077)
    asyncio.run(main())
