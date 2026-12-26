"""A small local OpenAI-compatible server over the Mac runtime, so that pi or any other client can talk to MambaNest.

    POST /v1/chat/completions    messages in, the answer out; ``"stream": true`` sends server-sent events as tokens are written
    GET  /v1/models              the one model
    GET  /health
    GET  /status                 what the terminal chat shows in its status line: the bodies in use and their weights, the router's
                                 calls, tokens per second of the last answer, the settings (``line`` is all of it in one line)
    POST /control                change the settings for every later answer: ``k``, ``reroute``, ``first_route``, ``weights``,
                                 ``temperature``, ``min_p``, ``top_k``, ``repetition_penalty``, ``max_tokens``; answers with /status

Standard library only, one answer at a time, bound to 127.0.0.1 unless told otherwise.

Request fields used: ``messages`` (system / developer, user, assistant; text only), ``max_tokens`` / ``max_completion_tokens``,
``temperature``, ``seed``, ``stop`` (strings), ``stream``, ``stream_options.include_usage``. Extensions: ``k`` (bodies), ``reroute``
(cadence), ``min_p``, ``top_k``, ``repetition_penalty``. ``tools`` are ignored on purpose: this model cannot be trusted to call
tools, so it is never offered any; ``tool`` messages are read as plain text. ``top_p`` has no equivalent here and is ignored.

The conversation of the previous request is kept: when a request continues it (the same turns and more), only the new turns
are read.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "mambanest"


class _SingleThreadExecutor:
    """Dedicated persistent worker thread for MLX / engine execution.

    MLX compiled graphs (`mx.compile`) bind to the thread-local stream of the thread that compiled them.
    When `ThreadingHTTPServer` spawns a transient OS thread per HTTP request and that thread exits, its
    stream is destroyed (`RuntimeError: There is no Stream(gpu, N) in current thread` on later requests).
    Dispatching all engine mutations and streaming decode steps onto one persistent worker thread keeps
    every compiled graph and Metal/CPU stream on a single long-lived thread.
    """

    def __init__(self, engine=None) -> None:
        self._q: "queue.Queue" = queue.Queue()
        self._engine = engine
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="mambanest-mlx-worker", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _loop(self) -> None:
        eng = self._engine
        for attr in ("_fns", "_dual_fns", "_spec_fns"):
            d = getattr(eng, attr, None)
            if isinstance(d, dict):
                d.clear()
        self._ready.set()
        while True:
            kind, payload = self._q.get()
            if kind == "call":
                fn, args, kw, res_q, cancel_ev = payload
                if cancel_ev.is_set():
                    continue
                try:
                    res_q.put(("ok", fn(*args, **kw)))
                except BaseException as ex:  # noqa: BLE001
                    res_q.put(("err", ex))
            elif kind == "stream":
                gen_fn, args, kw, out_q, cancel_ev, started_ev = payload
                if cancel_ev.is_set():
                    out_q.put(("end", None))
                    continue
                started_ev.set()
                it = None
                try:
                    it = gen_fn(*args, **kw)
                    for item in it:
                        if cancel_ev.is_set():
                            break
                        out_q.put(("item", item))
                    out_q.put(("end", None))
                except BaseException as ex:  # noqa: BLE001
                    out_q.put(("err", ex))
                finally:
                    if it is not None and hasattr(it, "close"):
                        try:
                            it.close()
                        except Exception:  # noqa: BLE001
                            pass

    def run(self, fn, *args, timeout: float | None = None, on_timeout=None, **kw):
        if threading.current_thread() is self._thread:
            return fn(*args, **kw)
        res_q: "queue.Queue" = queue.Queue(maxsize=1)
        cancel_ev = threading.Event()
        self._q.put(("call", (fn, args, kw, res_q, cancel_ev)))
        try:
            st, val = res_q.get(timeout=timeout)
        except queue.Empty:
            cancel_ev.set()
            if on_timeout is not None:
                raise on_timeout() from None
            raise TimeoutError("timed out waiting for engine worker") from None
        if st == "err":
            raise val
        return val

    def stream(self, gen_fn, *args, start_timeout: float | None = None, on_timeout=None, **kw):
        if threading.current_thread() is self._thread:
            yield from gen_fn(*args, **kw)
            return
        out_q: "queue.Queue" = queue.Queue()
        cancel_ev = threading.Event()
        started_ev = threading.Event()
        t_enq = time.monotonic()
        self._q.put(("stream", (gen_fn, args, kw, out_q, cancel_ev, started_ev)))
        try:
            while True:
                if not started_ev.is_set():
                    try:
                        st, val = out_q.get(timeout=0.1)
                    except queue.Empty:
                        if start_timeout is not None and (time.monotonic() - t_enq) > start_timeout:
                            cancel_ev.set()
                            if on_timeout is not None:
                                raise on_timeout() from None
                            raise TimeoutError("timed out waiting for engine worker") from None
                        continue
                else:
                    st, val = out_q.get()
                if st == "item":
                    yield val
                elif st == "err":
                    raise val
                else:
                    break
        finally:
            cancel_ev.set()


def _text(c) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p if isinstance(p, str) else p.get("text", "") if isinstance(p, dict) and isinstance(p.get("text"), str) else "" for p in c)
    return str(c)


def turns_of(messages) -> list[tuple[str, str]]:
    """OpenAI messages -> (role, text) turns of the training format. Several system messages become one, at the start."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")
    system, turns = [], []
    for m in messages:
        role, text = str(m.get("role", "")).lower(), _text(m.get("content"))
        if role in ("system", "developer"):
            if text.strip():
                system.append(text)
        elif role in ("user", "assistant"):
            if text or role == "user":
                turns.append((role, text))
        elif role in ("tool", "function"):
            turns.append(("user", text))                               # no tool is ever offered; a result that arrives anyway is plain text
        else:
            raise ValueError(f"unknown role {role!r}")
    if not turns or turns[-1][0] != "user":
        raise ValueError("the last message must be a user message")
    return ([("system", "\n\n".join(system))] if system else []) + turns


class App:
    def __init__(self, session, engine, library) -> None:
        self.s, self.e, self.lib = session, engine, library
        self.lock = threading.Lock()
        self._mlx_exec = _SingleThreadExecutor(self.e)
        self.created = int(time.time())
        self.served = 0
        self.hist: list = []                   # the turns the engine has read, the last answer included

    def models(self) -> dict:
        man = self.lib.man
        return {"object": "list", "data": [{"id": MODEL, "object": "model", "created": self.created, "owned_by": "local",
                                            "mambanest": {"library": man["library"], "experts": len(man["experts"]), "bodies": self.e.k, "reroute": self.e.cadence,
                                                          "window": self.e.window, "tools": False}}]}

    def status(self) -> dict:
        """What the terminal chat's status line shows, for a client that has its own screen (pi's footer)."""
        e, sm, last = self.e, self.e.sampler, dict(self.s.last or {})
        routed = bool(e.route_log) and e.route_log[-1]["members"] == e.members
        w = e.route_log[-1]["weights"] if routed else [1.0] * len(e.members)
        cw = last.get("comb_weights")
        if routed and cw and len(cw) == len(e.members):                 # the combiner's mean weights over the last answer
            w = cw
        seed_sz = getattr(e, "seed_size", "80m")
        if seed_sz != "80m" and hasattr(e, "active_seed_weight") and len(e.members) > 1:
            ws = float(e.active_seed_weight())
            ew_sum = sum(float(x) for x in w[1:]) or 1.0
            w = [ws] + [(1.0 - ws) * float(x) / ew_sum for x in w[1:]]
        disp_name = lambda m: (f"seed({seed_sz})" if (m == "seed" and seed_sz != "80m") else m)
        bodies = [{"name": disp_name(m), "weight": float(x)} for m, x in zip(e.members, w)]
        names = ", ".join(f"{b['name']} {b['weight']:.2f}" for b in bodies) if len(bodies) > 1 else (f"the {seed_sz} seed alone" if seed_sz != "80m" else "the seed alone")
        if e.k > 1 and not e.route_log and e.router is not None:
            names += f" (the router chooses {'on the first message' if e.route_first == 'prompt' else f'once {e.route_window} tokens exist'})"
        pending = bool(e.route_log) and len(e.members) != e.k           # /k was changed: the members change when the next answer starts
        speed_part = f"{last['decode_tok_s']:.0f} tok/s" if (last.get("tokens") and not pending) else "ready"
        if pending:
            mix_part = f"{seed_sz} (k={e.k} next)"
        elif e.k <= 1:
            mix_part = f"{seed_sz} seed (k=1)"
        elif e.route_log and len(bodies) > 1:
            mix_part = f"{seed_sz} + {len(bodies) - 1} experts (k={e.k}, seed {bodies[0]['weight']:.2f})"
        else:
            mix_part = f"{seed_sz} + {e.k - 1} experts (k={e.k})"
        ctx_part = f"{e.pos / 1000:.1f}k ctx" if e.pos >= 1000 else f"{e.pos} tok"
        parts = ["MambaNest", speed_part, mix_part, ctx_part, f"reroute {e.cadence}"]
        return {"model": MODEL, "k": e.k, "seed_size": seed_sz, "seed_info": (e.seed_status() if hasattr(e, "seed_status") else {"seed_size": seed_sz}),
                "reroute": e.cadence, "first_route": "prompt" if e.route_first == "prompt" else str(e.route_window), "weights": e.weights,
                "seed_slot": e.seed_slot, "max_tokens": self.s.max_new,
                "sampler": {"temperature": sm.temperature, "min_p": sm.min_p, "top_k": sm.top_k, "repetition_penalty": sm.repetition_penalty, "seed": sm.seed},
                "bodies": bodies, "bodies_line": names, "tokens_in_chat": e.pos, "window": e.window, "window_start": e.win_start, "router_calls": len(e.route_log),
                "window_restarts": e.stats["restarts"], "served": self.served,
                "last": {"tokens": last.get("tokens", 0), "tok_s": round(last.get("decode_tok_s", 0.0), 1), "ttft_s": round(last.get("ttft_s") or 0.0, 3),
                         "finish": last.get("finish"), "routes": [{k: r[k] for k in ("pos", "read", "members", "weights")} for r in last.get("routes", [])]},
                "line": " · ".join(parts)}

    def control(self, body: dict) -> dict:
        """Settings for every later answer (the per-request fields of a completion change one answer only)."""
        if not isinstance(body, dict):
            raise ValueError("the body must be a JSON object")
        known = {"k", "seed_size", "seed_weight", "reroute", "reroute_every", "route_now", "tools", "tape", "first_route", "weights", "temperature", "min_p", "top_k", "repetition_penalty", "seed", "max_tokens", "clear"}
        unknown = sorted(set(body) - known)
        if unknown:
            raise ValueError(f"unknown setting {unknown[0]!r}; the settings are {', '.join(sorted(known))}")
        wait_s = float(os.environ.get("MAMBANEST_LOCK_WAIT", "600"))
        return self._mlx_exec.run(self._control_impl, body, timeout=wait_s)

    def _control_impl(self, body: dict) -> dict:
        with self.lock:
            if body.get("clear"):
                self.hist = []
                if hasattr(self.s, "set_archival_turns"):
                    self.s.set_archival_turns(())
                self.s.reset()
                self.e.reset()
                for attr, val in (("greps", 0), ("grep_hits", 0), ("_ep_decode_tokens", 0), ("_ep_decode_seconds", 0.0)):
                    if hasattr(self, attr):
                        setattr(self, attr, val)
                if len(body) == 1:
                    return self.status()
            if any(body.get(k_chg) is not None for k_chg in ("k", "seed_size", "seed_weight", "weights", "tools", "tape", "route_now")):
                self.hist = []
            self._apply(body)
            if body.get("seed_size") is not None or body.get("seed_weight") is not None:
                if not hasattr(self.e, "set_seed_size"):
                    raise ValueError("this engine does not support live /seed_size switching")
                target_sz = str(body.get("seed_size") or getattr(self.e, "seed_size", "80m"))
                self.e.set_seed_size(target_sz, seed_weight=body.get("seed_weight"))
            if body.get("reroute_every") is not None:
                re_v = int(body["reroute_every"])
                if re_v < 0:
                    raise ValueError("reroute_every must be >= 0 (0 = off)")
                self.e.reroute_every = re_v
            if body.get("first_route") is not None:
                fr = str(body["first_route"])
                if fr not in ("256", "prompt"):
                    raise ValueError("first_route is 256 or prompt")
                self.e.route_first = "prompt" if fr == "prompt" else "window"
            if body.get("weights") is not None:
                if body["weights"] not in ("router", "equal", "combiner"):
                    raise ValueError("weights is combiner, router or equal")
                if body["weights"] == "combiner" and getattr(self.e, "combiner", None) is None:
                    raise ValueError("this release has no trained combiner")
                self.e.weights, self.e.routed_at, self.e.routed_on = body["weights"], -1, 0
            if body.get("max_tokens") is not None:
                self.s.max_new = max(1, int(body["max_tokens"]))
                self.max_tokens_override = self.s.max_new
            if body.get("tools") is not None and hasattr(self, "tools"):
                import mlx.core as mx
                from pi_harness.runtime.session import banned
                on = str(body["tools"]).strip().lower() not in ("off", "false", "0", "no", "none")
                self.tools = bool(on)
                tok = getattr(self, "tok", None) or getattr(self.s, "tok", None)
                if tok is not None:
                    ban_ids = banned(tok, self.tools, bool(getattr(self.s, "tape", True)))
                    banv = [0.0] * int(self.e.V)
                    for bi in ban_ids:
                        banv[int(bi)] = float("-inf")
                    self.e.ban = mx.array(banv, dtype=mx.float32)
            if body.get("tape") is not None and hasattr(self.s, "tape"):
                import mlx.core as mx
                from pi_harness.runtime.session import banned
                on = str(body["tape"]).strip().lower() not in ("off", "false", "0", "no", "none")
                self.s.tape = bool(on)
                tok = getattr(self, "tok", None) or getattr(self.s, "tok", None)
                if tok is not None:
                    ban_ids = banned(tok, bool(getattr(self, "tools", True)), self.s.tape)
                    banv = [0.0] * int(self.e.V)
                    for bi in ban_ids:
                        banv[int(bi)] = float("-inf")
                    self.e.ban = mx.array(banv, dtype=mx.float32)
            if (body.get("k") is not None or body.get("seed_size") is not None or body.get("route_now") or body.get("weights") is not None) and self.e.pos > 0 and self.e.k > 1 and self.e.router is not None:
                self.e.reroute(force=True)
        return self.status()

    def _apply(self, body: dict) -> dict:
        """Per-request settings. Returns what to restore afterwards."""
        import mlx.core as mx
        e, sm = self.e, self.e.sampler
        old = {"k": e.k, "cadence": e.cadence, "reroute_every": getattr(e, "reroute_every", 0), "t": sm.temperature, "min_p": sm.min_p, "top_k": sm.top_k, "rep": sm.repetition_penalty}
        if body.get("temperature") is not None:
            sm.temperature = max(0.0, float(body["temperature"]))
        for key, attr, cast in (("min_p", "min_p", float), ("top_k", "top_k", int), ("repetition_penalty", "repetition_penalty", float)):
            if body.get(key) is not None:
                setattr(sm, attr, cast(body[key]))
        if body.get("seed") is not None:
            sm.seed = int(body["seed"])
            e.key = mx.random.key(sm.seed)
        if body.get("k") is not None:
            k = int(body["k"])
            if not 1 <= k <= 16:
                raise ValueError("k is between 1 and 16")
            if k != e.k:
                e.k, e.routed_at, e.routed_on = k, -1, 0
                if k == 1 and e.members != ["seed"]:
                    e.set_members(["seed"], [0.0])
        if body.get("reroute") is not None:
            r = str(body["reroute"])
            if r not in ("once", "turn", "8192", "4096", "2048", "1024", "512", "256"):
                raise ValueError("reroute is one of once, turn, 8192, 4096, 2048, 1024, 512, 256")
            e.cadence = r if r in ("once", "turn") else int(r)
            if body.get("reroute_every") is None and hasattr(e, "reroute_every"):
                e.reroute_every = 0 if r in ("once", "turn") else int(r)
        return old

    def _restore(self, old: dict) -> None:
        e, sm = self.e, self.e.sampler
        if e.k != old["k"]:
            e.k, e.routed_at, e.routed_on = old["k"], -1, 0
        if hasattr(e, "reroute_every") and "reroute_every" in old:
            e.reroute_every = old["reroute_every"]
        e.cadence, sm.temperature, sm.min_p, sm.top_k, sm.repetition_penalty = old["cadence"], old["t"], old["min_p"], old["top_k"], old["rep"]

    def _open(self, turns) -> None:
        """Bring the session to the point where the last user turn is to be answered, reading as little as possible."""
        s = self.s
        if self.hist and len(turns) == len(self.hist) + 1 and turns[:-1] == self.hist:
            return                                                     # the same chat, one user turn more: ask() reads only that turn
        s.system = turns[0][1] if turns[0][0] == "system" else ""
        s.reset()
        if len(turns) - (1 if s.system else 0) > 1:                    # earlier turns to read first
            s.load_history(turns[:-1])

    def chat(self, body: dict):
        """A generator of events: ("delta", text) ..., then ("done", info). Raises ValueError on a bad request before the first."""
        wait_s = float(os.environ.get("MAMBANEST_LOCK_WAIT", "600"))
        return self._mlx_exec.stream(self._chat_impl, body, start_timeout=wait_s)

    def _chat_impl(self, body: dict):
        turns = turns_of(body.get("messages"))
        max_new = int(getattr(self, "max_tokens_override", None) or body.get("max_completion_tokens") or body.get("max_tokens") or self.s.max_new)
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else [str(x) for x in stop]
        with self.lock:
            old = self._apply(body)
            try:
                self._open(turns)
                self.hist = []                                         # not a known state again until the answer is whole
                for piece in self.s.ask(turns[-1][1], max_new=max_new, stop_text=stop):
                    yield "delta", piece
                last = self.s.last
                self.served += 1
                self.hist = turns + [("assistant", last["text"])]
                text = last["text"]
                for sx in stop:                                        # the text is cut at the first stop string
                    if sx and sx in text:
                        text = text[:text.index(sx)]
                yield "done", {"text": text, "finish": "length" if last["finish"] == "length" else "stop", "completion_tokens": last["tokens"],
                               "prompt_tokens": last["pos"] - last["tokens"],
                               "mambanest": {"tok_s": round(last["decode_tok_s"], 1), "ttft_s": round(last["ttft_s"] or 0.0, 3), "bodies": last["members"],
                                             "routes": [{k: r[k] for k in ("pos", "read", "members", "weights")} for r in last["routes"]], "finish": last["finish"],
                                             "tools_ignored": bool(body.get("tools"))}}
            finally:
                self._restore(old)


class Handler(BaseHTTPRequestHandler):
    app: App = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args) -> None:                          # quiet: one line per answer is printed by the app's owner
        pass

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error", "code": None}})

    def do_GET(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/v1/models", "/models"):
            self._json(200, self.app.models())
        elif path in ("/health", ""):
            self._json(200, {"status": "ok", "model": MODEL, "served": self.app.served})
        elif path in ("/status", "/v1/status"):
            self._json(200, self.app.status())
        else:
            self._error(404, f"no route {self.path}")

    def do_POST(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/control", "/v1/control"):
            try:
                return self._json(200, self.app.control(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as ex:
                return self._error(400, str(ex))
        if path not in ("/v1/chat/completions", "/chat/completions"):
            return self._error(404, f"no route {self.path}")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("the request body must be a JSON object")
            if int(body.get("n") or 1) != 1:
                raise ValueError("only n = 1 is supported")
            gen = self.app.chat(body)
            first = next(gen)                                            # a bad request fails here, before any header is sent
        except StopIteration:
            return self._error(500, "no answer")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as ex:
            return self._error(400, str(ex))
        except Exception as ex:  # noqa: BLE001
            return self._error(500, f"{type(ex).__name__}: {ex}")
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        if not body.get("stream"):
            info = None
            for kind, val in [first, *gen]:
                if kind == "done":
                    info = val
            return self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL,
                                    "choices": [{"index": 0, "message": {"role": "assistant", "content": info["text"]}, "finish_reason": info["finish"]}],
                                    "usage": {"prompt_tokens": info["prompt_tokens"], "completion_tokens": info["completion_tokens"],
                                              "total_tokens": info["prompt_tokens"] + info["completion_tokens"]}, "mambanest": info["mambanest"]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj) -> None:
            self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n")
            self.wfile.flush()

        def chunk(delta: dict, finish=None, **extra) -> dict:
            return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
        try:
            send(chunk({"role": "assistant", "content": ""}))
            events = [first]
            it = iter(gen)
            while events:
                kind, val = events.pop(0)
                if kind == "delta":
                    send(chunk({"content": val}))
                else:
                    send(chunk({}, val["finish"], mambanest=val["mambanest"]))
                    if (body.get("stream_options") or {}).get("include_usage"):
                        send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL, "choices": [],
                              "usage": {"prompt_tokens": val["prompt_tokens"], "completion_tokens": val["completion_tokens"],
                                        "total_tokens": val["prompt_tokens"] + val["completion_tokens"]}})
                    break
                nxt = next(it, None)
                if nxt is not None:
                    events.append(nxt)
            send(b"[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            gen.close()                                                  # the client left: stop writing
        self.close_connection = True


def serve(app: App, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app})
    return ThreadingHTTPServer((host, port), handler)


def exit_with(pid: int, srv: ThreadingHTTPServer, poll: float = 1.0) -> threading.Thread:
    """Stop the server when the process ``pid`` is gone (the launcher that started it): a server never outlives its client's
    launcher, even when that one is killed and cannot clean up."""
    import os

    def watch() -> None:
        while True:
            time.sleep(poll)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                srv.shutdown()
                return
            except PermissionError:
                pass
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    return t
