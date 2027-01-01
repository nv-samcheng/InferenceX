"""Admission router for a fleet of aggregated SGLang workers. Stdlib only.

Usage: FLEET_RUN=RUN python3 pool_router.py POLICY PARAMS_JSON TOKENS_PER_BYTE [CAP,CAP,...]

Generation requests wait in one global queue until the policy assigns a worker.
Request and response bodies pass through unchanged. Other paths go to the first worker.
A policy is a module in policies/ exposing make_policy(params). Its schedule(now, queue, workers)
returns ([(request id, worker index)], wake_at). Policies see arrival time, session and estimated
prompt and cached lengths. They never see the client's output limit."""
import asyncio
import importlib.util
import json
import os
import signal
import socket
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

loads = json.loads
ROOT = Path(__file__).resolve().parent
GEN_PATHS = (b"/v1/chat/completions", b"/v1/completions", b"/generate", b"/v1/messages", b"/v1/responses")
HOP = {b"connection", b"keep-alive", b"proxy-connection", b"transfer-encoding", b"content-length",
       b"host", b"expect", b"te", b"upgrade", b"accept-encoding"}
BLOCK = 1024  # bytes per prefix-index block
now = time.monotonic


def log(*a):
    print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)


class Req:
    __slots__ = ("id", "arrival", "session", "prompt", "cached", "resident", "home", "state",
                 "worker", "dispatched", "first_token", "done", "output", "nbytes", "blocks", "fut",
                 "rid", "usage", "wall")


class Worker:
    def __init__(self, idx, host, port):
        self.idx, self.host, self.port = idx, host, port
        self.inflight = []
        self.served = 0
        self.idle = []  # pooled upstream connections
        self.cap = None  # admission limit of this worker, known in mixed pools


# ---------------------------------------------------------------- prompt fingerprint
def _text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p if isinstance(p, str) else (p.get("text") or "") for p in c if isinstance(p, (str, dict)))
    return json.dumps(c)


def prompt_bytes(body):
    """Canonical byte string whose common prefix approximates the shared token prefix.
    Reads only prompt fields; output limits are never inspected."""
    # Fast path for compact bodies that lead with the message array (AIPerf). Quotes inside JSON
    # strings are escaped, so this terminator cannot occur within message text.
    if body.startswith(b'{"messages":['):
        end = body.rfind(b'}],"model":"')
        if end > 0 and len(body) - end < 65536 and b'"tools"' not in body[end:]:
            return body[13:end]
    try:
        d = loads(body)
    except ValueError:
        return b""
    if not isinstance(d, dict):
        return b""
    msgs = d.get("messages")
    if isinstance(msgs, list):
        parts = []
        if d.get("system"):
            parts.append(_text(d["system"]))
        if d.get("tools"):
            parts.append(json.dumps(d["tools"], sort_keys=True))
        for m in msgs:
            if not isinstance(m, dict):
                continue
            parts.append(f"\x1e{m.get('role')}\x1f{_text(m.get('reasoning_content'))}\x1f{_text(m.get('content'))}")
            if m.get("tool_calls"):
                parts.append(json.dumps(m["tool_calls"], sort_keys=True))
        return "".join(parts).encode("utf-8", "replace")
    for k in ("prompt", "text", "input"):
        v = d.get(k)
        if isinstance(v, str):
            return v.encode("utf-8", "replace")
        if v is not None:
            return json.dumps(v).encode()
    if d.get("input_ids") is not None:
        return json.dumps(d["input_ids"]).encode()
    return b""


class PrefixIndex:
    def __init__(self, n, limit=2_000_000):
        self.n, self.limit = n, limit
        self.t = OrderedDict()  # chained hash -> [mask, last worker]

    @staticmethod
    def chain(b):
        out, h = [], 0
        for i in range(0, len(b) - BLOCK + 1, BLOCK):
            h = hash((h, b[i:i + BLOCK]))
            out.append(h)
        return out

    def lookup(self, blocks):
        """-> (blocks known anywhere, per-worker blocks, last worker of the deepest known block)"""
        per, depth, last = [0] * self.n, 0, -1
        t = self.t
        for h in blocks:
            e = t.get(h)
            if e is None:
                break
            depth += 1
            m, last = e
            for i in range(self.n):
                if m >> i & 1:
                    per[i] = depth
        return depth, per, last

    def insert(self, blocks, w):
        t, bit = self.t, 1 << w
        for h in blocks:
            e = t.get(h)
            if e is None:
                t[h] = [bit, w]
            else:
                e[0] |= bit
                e[1] = w
        while len(t) > self.limit:
            t.popitem(last=False)

    def clear(self):
        self.t.clear()


# ---------------------------------------------------------------- HTTP helpers
class Closed(Exception):
    pass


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
    w.write(b"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (code, reason, len(body)) + body)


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


# ---------------------------------------------------------------- router
class Router:
    def __init__(self, run, layout, policy, params, ratio, caps=None):
        self.run = run
        self.workers = [Worker(i, w["head_ip"], int(w["port"])) for i, w in enumerate(layout["workers"])]
        if caps is not None:
            for w, cap in zip(self.workers, caps, strict=True):
                w.cap = cap
        self.index = PrefixIndex(len(self.workers))
        self.sessions = {}
        self.queue = []
        self.seq = 0
        self.timer = None
        self.tok_per_byte = ratio
        self.cal = [0.0, 0.0]
        self.stats = dict(done=0, failed=0, cancelled=0, moved=0)
        self.jlog = open(run / "router.jsonl", "x", buffering=1 << 16)
        self.policy = self.load_policy(policy, params)

    # ---- policy
    def load_policy(self, name, params):
        if not name.replace("_", "").isalnum():
            raise ValueError(f"bad policy name {name}")
        path = ROOT / "policies" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"policy_{name}_{time.time_ns()}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.make_policy(dict(params or {}))

    def hook(self, name, *a):
        f = getattr(self.policy, name, None)
        if f:
            try:
                f(*a)
            except Exception:
                self.fatal(name)

    def fatal(self, what):
        # A release serves only the configured policy.
        log("policy failed in", what, traceback.format_exc())
        self.jlog.flush()
        os._exit(70)

    def pump(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if not self.queue:
            return
        t = now()
        try:
            out, wake = self.policy.schedule(t, list(self.queue), self.workers)
        except Exception:
            self.fatal("schedule")
        if out:
            byid = {r.id: r for r in self.queue}
            for rid, wi in out:
                r = byid.pop(rid, None)
                if r is None or not 0 <= wi < len(self.workers):
                    continue
                w = self.workers[wi]
                r.worker, r.dispatched = wi, t
                w.inflight.append(r)
                w.served += 1
                if r.home >= 0 and r.home != wi and r.cached >= 4096:
                    self.stats["moved"] += 1
                self.index.insert(r.blocks, wi)
                if r.session:
                    self.sessions[r.session] = wi
                r.fut.set_result(wi)
            self.queue = [r for r in self.queue if r.id in byid]
        if self.queue:
            delay = 1.0 if wake is None else min(1.0, max(0.001, wake - t))
            self.timer = asyncio.get_running_loop().call_later(delay, self.pump)

    def admit(self, hdrs, body):
        r = Req()
        self.seq += 1
        r.id, r.arrival, r.wall = self.seq, now(), time.time()
        r.session = hget(hdrs, b"x-correlation-id").decode("latin-1")
        r.rid = hget(hdrs, b"x-request-id").decode("latin-1")
        pb = prompt_bytes(body)
        r.nbytes = len(pb)
        r.blocks = PrefixIndex.chain(pb)
        depth, per, last = self.index.lookup(r.blocks)
        k = self.tok_per_byte
        r.prompt = int(r.nbytes * k)
        r.cached = int(depth * BLOCK * k)
        r.resident = [int(p * BLOCK * k) for p in per]
        r.home = last
        if r.home < 0 and r.session in self.sessions:
            r.home = self.sessions[r.session]
        r.state, r.worker, r.dispatched, r.first_token, r.done, r.output, r.usage = {}, -1, None, None, None, 0, None
        r.fut = asyncio.get_running_loop().create_future()
        self.queue.append(r)
        self.pump()
        return r

    def finish(self, r, status):
        r.done = now()
        if r.worker >= 0:
            self.workers[r.worker].inflight.remove(r)
        else:
            self.queue = [q for q in self.queue if q is not r]
        u = r.usage or {}
        r.output = int(u.get("completion_tokens") or 0)
        pt = int(u.get("prompt_tokens") or 0)
        if pt > 2000 and r.nbytes > 8000:
            self.cal[0] = self.cal[0] * 0.98 + pt
            self.cal[1] = self.cal[1] * 0.98 + r.nbytes
            self.tok_per_byte = min(1.0, max(0.05, self.cal[0] / self.cal[1]))
        ok = status == 200
        self.stats["done" if ok else "cancelled" if status == "cancelled" else "failed"] += 1
        if r.worker >= 0:
            self.hook("on_done", r.done, r, ok)
        rel = lambda x: None if x is None else round(x - r.arrival, 4)
        self.jlog.write(json.dumps(dict(
            id=r.id, t=round(r.wall, 4), rid=r.rid, s=r.session, w=r.worker, home=r.home,
            est=r.prompt, estc=r.cached, estr=r.resident[r.worker] if r.worker >= 0 else None,
            q=rel(r.dispatched), ft=rel(r.first_token), end=rel(r.done), st=status, pt=pt, out=r.output,
            hit=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            load=[len(w.inflight) for w in self.workers], qn=len(self.queue),
            **({"ps": r.state} if r.state else {})), default=str) + "\n")
        self.pump()

    # ---- upstream
    async def connect(self, w):
        while w.idle:
            ur, uw = w.idle.pop()
            if not ur.at_eof() and not uw.is_closing() and ur.exception() is None:
                return ur, uw, True
            uw.close()
        ur, uw = await asyncio.open_connection(w.host, w.port, limit=1 << 20)
        nodelay(uw)
        return ur, uw, False

    async def send(self, w, data):
        for attempt in (0, 1):
            ur, uw, reused = await self.connect(w)
            try:
                uw.write(data)
                await uw.drain()
                first, hdrs = await read_head(ur)
                return ur, uw, first, hdrs
            except (Closed, ConnectionError):
                uw.close()
                if not reused or attempt:
                    raise
            except BaseException:
                uw.close()
                raise

    def request_bytes(self, w, first, hdrs, body):
        extra = [(b"Host", f"{w.host}:{w.port}".encode())]
        if body or first.startswith(b"POST"):
            extra.append((b"Content-Length", str(len(body)).encode()))
        return head(first, hdrs, extra) + body

    async def relay(self, w, ur, uw, first, rh, cw, r=None):
        """Forward one upstream response. Returns the status code."""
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
                        if r.first_token is None:
                            self.first(r)
                        tail = (tail + data[:-2])[-4096:]
                    await cw.drain()
            elif cl:
                n = int(cl)
                data = await ur.readexactly(n)
                cw.write(head(first, rh, [(b"Content-Length", cl)]) + data)
                if r is not None:
                    self.first(r)
                    tail = data[-8192:]
            else:
                data = await ur.read()
                keep = False
                cw.write(head(first, rh, [(b"Content-Length", str(len(data)).encode())]) + data)
                if r is not None:
                    self.first(r)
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

    def first(self, r):
        r.first_token = now()
        self.hook("on_first_token", r.first_token, r)
        if self.queue:
            self.pump()

    async def serve_gen(self, first, hdrs, body, cw, r):
        wi = await asyncio.shield(r.fut)
        w = self.workers[wi]
        ur, uw, f2, rh = await self.send(w, self.request_bytes(w, first, hdrs, body))
        return await self.relay(w, ur, uw, f2, rh, cw, r)

    async def handle(self, cr, cw):
        nodelay(cw)
        nxt = None  # pending read of the following request head; doubles as disconnect watcher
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
                    r = self.admit(hdrs, body)
                    task = asyncio.ensure_future(self.serve_gen(first, hdrs, body, cw, r))
                    nxt = asyncio.ensure_future(read_head(cr))
                    status = "cancelled"
                    try:
                        await asyncio.wait((task, nxt), return_when=asyncio.FIRST_COMPLETED)
                        if not task.done():
                            if nxt.exception() is not None:
                                self.queue = [q for q in self.queue if q is not r]
                                task.cancel()
                                await asyncio.gather(task, return_exceptions=True)
                                return
                            await asyncio.wait((task,))
                        if task.exception():
                            status = "error"
                            log("upstream error", repr(task.exception()))
                            if r.first_token is None:
                                respond(cw, 502, {"error": "upstream unavailable"}, b"Bad Gateway")
                                await cw.drain()
                            return
                        status = task.result()
                    finally:
                        if not task.done():
                            task.cancel()
                        self.finish(r, status)
                else:
                    w = self.workers[0]
                    try:
                        ur, uw, f2, rh = await self.send(w, self.request_bytes(w, first, hdrs, body))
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
    caps = [int(c) for c in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
    router = Router(run, layout, sys.argv[1], json.loads(sys.argv[2]), float(sys.argv[3]), caps)
    srv = await asyncio.start_server(router.handle, "0.0.0.0", int(layout["router_port"]), limit=1 << 20, backlog=1024)
    log(f"listening on {layout['router_port']} with {len(router.workers)} workers")
    stop = asyncio.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(s, stop.set)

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
