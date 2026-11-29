"""A small local OpenAI-compatible server over the model, so that pi or any other client can talk to it.

    POST /v1/chat/completions    messages in, the answer out; ``"stream": true`` sends server-sent events as tokens are written
    GET  /v1/models              the one model
    GET  /health
    GET  /status                 the bodies in use and their weights, the router's calls, tokens per second of the last answer,
                                 the settings (``line`` is all of it in one line; pi's footer shows it)
    POST /control                change the settings for every later answer: ``k``, ``reroute``, ``first_route``, ``weights``,
                                 ``temperature``, ``min_p``, ``top_k``, ``repetition_penalty``, ``seed``, ``max_tokens``

Standard library only, one answer at a time, bound to 127.0.0.1 unless told otherwise.

The request is mapped to the in-context format (``format.py``). The model writes tool calls and they are sent to the client
as ``tool_calls``; grep calls on the tape are answered inside the server and never leave it. The conversation of the
previous request is kept: when a request continues it (the same turns and more), only the new turns are read.

The repeat guard: when the model writes a tool call that the conversation already holds twice in a row, or twice since the
user's last message, the call is not sent again. The turn ends with a plain line that says so.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import format as F
from .runtime import MAX_K

MODEL = "mambanest"
CADENCES = ("once", "turn", "8192", "4096", "2048", "1024")
REPEAT_NOTE = "\n(I tried the same step twice and it did not get me further. I am stopping here; please check it or tell me what to change.)"


def calls_names(calls: list) -> list:
    return [c["name"] if c.get("ok") else "(not valid JSON)" for c in calls]


class App:
    def __init__(self, session, engine, library=None, tok=None, tools: bool = True, log=None) -> None:
        self.s, self.e, self.lib = session, engine, library
        self.tok = tok or session.tok
        self.tools = tools
        self.lock = threading.Lock()
        self.created = int(time.time())
        self.served = 0
        self.hist: list = []                   # what the engine has read: [(role, text, calls)], the last answer included
        self.log = log                         # a list that collects one record per answer
        self.say = None                        # a function that gets one line per answer (the server's log)
        self.greps = self.grep_hits = 0        # lookups on the tape in this server's life
        self.repeats_stopped = 0               # tool calls the repeat guard did not send
        self.tools_last: list = []             # the tools the client offered in its last request

    def models(self) -> dict:
        return {"object": "list", "data": [{"id": MODEL, "object": "model", "created": self.created, "owned_by": "local", "mambanest": {"tools": self.tools, "tape": self.s.tape}}]}

    def status(self) -> dict:
        """One line for a client with its own screen (pi's footer), and the same facts as fields."""
        e, sm, last = self.e, self.e.sampler, dict(self.s.last or {})
        routed = bool(e.route_log) and e.route_log[-1]["members"] == e.members
        w = e.route_log[-1]["weights"] if routed else [1.0] * len(e.members)
        bodies = [{"name": m, "weight": float(x)} for m, x in zip(e.members, w)]
        names = ", ".join(f"{b['name']} {b['weight']:.2f}" for b in bodies) if len(bodies) > 1 else "the seed alone"
        if e.k > 1 and not e.route_log and e.router is not None:
            names += f" (the router chooses {'on the first message' if e.route_first == 'prompt' else f'once {e.route_window} tokens exist'})"
        pending = bool(e.route_log) and len(e.members) != e.k           # /k was changed: the members change when the next answer starts
        parts = [f"MambaNest · {e.k} {'body' if e.k == 1 else 'bodies'}" + (" from the next answer" if pending else f": {names}")]
        if last.get("tokens") and not pending:
            parts.append(f"{last['decode_tok_s']:.0f} tok/s")
        if e.route_log and not pending:
            parts.append(f"routed at {e.route_log[-1]['pos']:,}")
        parts.append(f"re-route {e.cadence}")
        if self.s.tape:
            parts.append(f"tape: {self.greps} lookup{'s' if self.greps != 1 else ''}, {self.grep_hits} found")
        tools = self.tools_last if self.tools else []
        parts.append("tools: " + (", ".join(tools) if tools else "off"))
        return {"model": MODEL, "k": e.k, "reroute": e.cadence, "first_route": "prompt" if e.route_first == "prompt" else str(e.route_window), "weights": e.weights,
                "max_tokens": self.s.max_new,
                "sampler": {"temperature": sm.temperature, "min_p": sm.min_p, "top_k": sm.top_k, "repetition_penalty": sm.repetition_penalty, "seed": sm.seed},
                "bodies": bodies, "tokens_in_chat": e.pos, "router_calls": len(e.route_log), "served": self.served,
                "tape": {"on": bool(self.s.tape), "lookups": self.greps, "hits": self.grep_hits}, "tools": tools, "repeats_stopped": self.repeats_stopped,
                "last": {"tokens": last.get("tokens", 0), "tok_s": round(last.get("decode_tok_s", 0.0), 1), "ttft_s": round(last.get("ttft_s") or 0.0, 3),
                         "finish": last.get("finish"), "routes": [{k: r[k] for k in ("pos", "read", "members", "weights")} for r in last.get("routes", [])]},
                "line": " · ".join(parts)}

    def control(self, body: dict) -> dict:
        """Settings for every later answer (the per-request fields of a completion change one answer only)."""
        if not isinstance(body, dict):
            raise ValueError("the body must be a JSON object")
        known = {"k", "reroute", "first_route", "weights", "temperature", "min_p", "top_k", "repetition_penalty", "seed", "max_tokens"}
        unknown = sorted(set(body) - known)
        if unknown:
            raise ValueError(f"unknown setting {unknown[0]!r}; the settings are {', '.join(sorted(known))}")
        with self.lock:
            self._apply(body)
            if body.get("first_route") is not None:
                fr = str(body["first_route"])
                if fr not in ("256", "prompt"):
                    raise ValueError("first_route is 256 or prompt")
                self.e.route_first = "prompt" if fr == "prompt" else "window"
            if body.get("weights") is not None:
                if body["weights"] not in ("router", "equal"):
                    raise ValueError("weights is router or equal")
                self.e.weights, self.e.routed_at, self.e.routed_on = body["weights"], -1, 0
            if body.get("max_tokens") is not None:
                self.s.max_new = max(1, int(body["max_tokens"]))
        return self.status()

    def _apply(self, body: dict) -> dict:
        """Per-request settings. Returns what to restore afterwards."""
        e, sm = self.e, self.e.sampler
        old = {"k": e.k, "cadence": e.cadence, "t": sm.temperature, "min_p": sm.min_p, "top_k": sm.top_k, "rep": sm.repetition_penalty}
        if body.get("temperature") is not None:
            sm.temperature = max(0.0, float(body["temperature"]))
        for key, attr, cast in (("min_p", "min_p", float), ("top_k", "top_k", int), ("repetition_penalty", "repetition_penalty", float)):
            if body.get(key) is not None:
                setattr(sm, attr, cast(body[key]))
        if body.get("seed") is not None:
            import mlx.core as mx
            sm.seed = int(body["seed"])
            e.key = mx.random.key(sm.seed)
        if body.get("k") is not None:
            k = int(body["k"])
            if not 1 <= k <= MAX_K:
                raise ValueError(f"k is between 1 and {MAX_K}")
            if k != e.k:
                e.k, e.routed_at, e.routed_on = k, -1, 0
                if k == 1 and e.members != ["seed"]:
                    e.set_members(["seed"], [0.0])
        if body.get("reroute") is not None:
            r = str(body["reroute"])
            if r not in CADENCES:
                raise ValueError("reroute is one of " + ", ".join(CADENCES))
            e.cadence = r if r in ("once", "turn") else int(r)
        return old

    def _restore(self, old: dict) -> None:
        e, sm = self.e, self.e.sampler
        if e.k != old["k"]:
            e.k, e.routed_at, e.routed_on = old["k"], -1, 0
        e.cadence, sm.temperature, sm.min_p, sm.top_k, sm.repetition_penalty = old["cadence"], old["t"], old["min_p"], old["top_k"], old["rep"]

    @staticmethod
    def _repeated(key: list, call: str) -> bool:
        """Were the last two assistant turns of the history this very call? Or has the answer to the user's last message already
        made this call twice (a loop of two or more calls that take turns, e.g. web_search, web_fetch, web_search, ...)?"""
        prev = [c for role, _t, c in key if role == "assistant"][-2:]
        if len(prev) == 2 and all(c == (call,) for c in prev):
            return True
        last_user = max((i for i, (role, _t, _c) in enumerate(key) if role == "user"), default=-1)
        return sum(call in c for role, _t, c in key[last_user + 1:] if role == "assistant") >= 2

    def chat(self, body: dict):
        """Events: ("delta", text) ..., ("tool", {index, id, name, arguments}) ..., then ("done", info)."""
        t_req, t_first = time.perf_counter(), None              # the client's view: request in -> first text or call out
        turns = F.turns_of(body.get("messages"), body.get("tools") if self.tools else None, self.tok)
        if not turns or turns[-1].role not in ("user", "tool"):
            raise ValueError("the last message must be a user message or a tool result")
        key = [(t.role, t.content, tuple(t.tool_calls)) for t in turns]
        self.tools_last = [str((t.get("function") or t).get("name", "")) for t in (body.get("tools") or [])] if self.tools else []
        max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or self.s.max_new)
        with self.lock:
            old = self._apply(body) if hasattr(self.e, "sampler") else None
            try:
                h = len(self.hist)
                if h and len(key) > h and key[:h] == self.hist:
                    new = turns[h:]
                else:
                    self.s.reset()
                    new = turns
                self.hist = []                                         # not a known state again until the answer is whole
                self.s.read(new)
                n_calls, calls_out, text = 0, [], ""
                for kind, val in self.s.answer(max_new):
                    if t_first is None:
                        t_first = time.perf_counter() - t_req
                    if kind == "text":
                        text += val
                        yield "delta", val
                    elif val["ok"] and self._repeated(key, F.canonical_call(val["name"], val["arguments"])):
                        text += REPEAT_NOTE                            # the same call again: it is not sent; the turn ends with a plain line
                        self.repeats_stopped += 1
                        yield "delta", REPEAT_NOTE
                    elif val["ok"]:
                        arg = json.dumps(val["arguments"], ensure_ascii=False)
                        calls_out.append(F.canonical_call(val["name"], val["arguments"]))
                        yield "tool", {"index": n_calls, "id": "call_" + uuid.uuid4().hex[:16], "name": val["name"], "arguments": arg}
                        n_calls += 1
                    else:                                              # not JSON: the client cannot run it; it is shown as text
                        text += val["raw"]
                        yield "delta", val["raw"]
                last = self.s.last
                self.served += 1
                self.greps += last["greps"]
                self.grep_hits += last["grep_hits"]
                self.hist = key + [("assistant", text, tuple(calls_out))]
                info = {"text": text, "finish": "tool_calls" if n_calls else ("length" if last["finish"] == "length" else "stop"), "completion_tokens": last["tokens"],
                        "prompt_tokens": last["pos"] - last["tokens"],
                        "mambanest": {"tok_s": round(last["decode_tok_s"], 1), "ttft_s": round(last["ttft_s"] or 0.0, 3), "ttft_request_s": round(t_first or 0.0, 3),
                                      "seconds": round(time.perf_counter() - t_req, 3), "bodies": last["members"], "finish": last["finish"],
                                      "greps": last["greps"], "grep_hits": last["grep_hits"], "calls": [{k: c[k] for k in ("name", "ok")} for c in last["calls"]]}}
                if self.say is not None:                              # one line per answer in the server's log
                    m = info["mambanest"]
                    self.say(f"answer {self.served}: {last['tokens']} tokens, {m['tok_s']} tok/s, first after {m['ttft_request_s']} s, bodies {','.join(last['members'])}, "
                             f"calls {','.join(calls_names(last['calls'])) or 'none'}, tape lookups {last['greps']}, ended by {info['finish']}")
                if self.log is not None:
                    self.log.append({"turns_in": len(turns), "continued": bool(h and len(key) > h), **info["mambanest"], "tokens": last["tokens"], "pos": last["pos"]})
                yield "done", info
            finally:
                if old is not None:
                    self._restore(old)


class Handler(BaseHTTPRequestHandler):
    app: App = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args) -> None:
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
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if path in ("/control", "/v1/control"):
                return self._json(200, self.app.control(body))
            if path not in ("/v1/chat/completions", "/chat/completions"):
                return self._error(404, f"no route {self.path}")
            if not isinstance(body, dict):
                raise ValueError("the request body must be a JSON object")
            if int(body.get("n") or 1) != 1:
                raise ValueError("only n = 1 is supported")
            gen = self.app.chat(body)
            first = next(gen)                                            # a bad request fails here, before any header is sent
        except StopIteration:
            return self._error(500, "no answer")
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as ex:
            return self._error(400, str(ex))
        except Exception as ex:  # noqa: BLE001
            return self._error(500, f"{type(ex).__name__}: {ex}")
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        usage = lambda v: {"prompt_tokens": v["prompt_tokens"], "completion_tokens": v["completion_tokens"], "total_tokens": v["prompt_tokens"] + v["completion_tokens"]}   # noqa: E731
        tc = lambda v: {"index": v["index"], "id": v["id"], "type": "function", "function": {"name": v["name"], "arguments": v["arguments"]}}   # noqa: E731
        if not body.get("stream"):
            try:
                events = [first] + ([] if first[0] == "done" else list(gen))
            except Exception as ex:  # noqa: BLE001
                return self._error(500, f"{type(ex).__name__}: {ex}")
            info = events[-1][1]
            msg = {"role": "assistant", "content": info["text"] or None}
            calls = [tc(v) for k, v in events if k == "tool"]
            if calls:
                msg["tool_calls"] = calls
            return self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL, "choices": [{"index": 0, "message": msg, "finish_reason": info["finish"]}],
                                    "usage": usage(info), "mambanest": info["mambanest"]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj) -> None:
            self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n")
            self.wfile.flush()

        def chunk(delta: dict, finish=None, **extra) -> dict:
            return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
        try:
            send(chunk({"role": "assistant", "content": ""}))
            ev = first
            while ev is not None:
                kind, val = ev
                if kind == "delta":
                    send(chunk({"content": val}))
                elif kind == "tool":
                    send(chunk({"tool_calls": [tc(val)]}))
                else:
                    send(chunk({}, val["finish"], mambanest=val["mambanest"]))
                    if (body.get("stream_options") or {}).get("include_usage"):
                        send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL, "choices": [], "usage": usage(val)})
                    break
                ev = next(gen, None)
            send(b"[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            gen.close()                                                  # the client left: stop writing
        self.close_connection = True


def serve(app: App, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), type("BoundHandler", (Handler,), {"app": app}))


def exit_with(pid: int, srv: ThreadingHTTPServer, poll: float = 1.0) -> threading.Thread:
    """Stop the server when the process ``pid`` is gone (the launcher that started it): a server never outlives its
    launcher, even when that one is killed and cannot clean up."""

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
