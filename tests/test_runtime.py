"""The session, the server and the launcher on a scripted engine: tool calls, self-grep, the repeat guard, the settings.
No model and no GPU: the engine here "writes" a fixed list of tokens."""
import json
import threading
import types
import urllib.request

import numpy as np
import pytest

from mambanest_pi import format as F
from mambanest_pi import launch, settings
from mambanest_pi import tape as T
from mambanest_pi.__main__ import main, parser
from mambanest_pi.format import Turn
from mambanest_pi.server import App, serve
from mambanest_pi.session import PiChat, PiSession, banned, repeats
from mambanest_pi.tokenizer import get_tokenizer


class Scripted:
    """An engine that writes a fixed token list."""

    def __init__(self, script):
        self.script, self.stats = list(script), {}
        self.reset()

    def reset(self):
        self.tokens, self.i = [], 0

    @property
    def pos(self):
        return len(self.tokens)

    def feed(self, ids):
        self.tokens.extend(int(x) for x in ids)

    def generate(self, max_new, stop, turn_start=True):
        for _ in range(max_new):
            if self.i >= len(self.script):
                return
            t = self.script[self.i]
            self.i += 1
            if t in stop:
                yield t
                return
            self.tokens.append(t)
            yield t


PI_SYSTEM = "You are a coding assistant running inside pi, a terminal coding agent.\n<cwd>/work/demo</cwd>\nMany more lines that the server does not paste."
TOOLS = [{"type": "function", "function": {"name": n, "description": "x", "parameters": {"type": "object", "properties": {}}}} for n in ("read", "bash", "edit", "write")]


# ── the format ─────────────────────────────────────────────────────────────────────────────────────
def test_pi_system_prompt_is_replaced_by_the_short_one():
    turns = F.turns_of([{"role": "system", "content": PI_SYSTEM}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}], TOOLS)
    assert turns[0].role == "system" and turns[0].content.startswith(F.PI_SYSTEM_HEAD) and turns[0].content.endswith("cwd: /work/demo")
    assert '{"name": "edit"' in turns[0].content and "Many more lines" not in turns[0].content and turns[1] == Turn("user", "hi")
    other = F.turns_of([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}], None)
    assert other[0].content == "Be brief."


def test_calls_are_canonical_and_results_are_clipped():
    assert F.canonical_call("read", '{"limit": 5, "path": "a.py"}') == '{"name": "read", "arguments": {"path": "a.py", "limit": 5}}'
    assert F.parse_call('{"name": "bash", "arguments": {"command": "ls"}}') == ("bash", {"command": "ls"})
    assert F.parse_call("not json") is None and F.parse_call('{"name": 3}') is None
    tok = get_tokenizer()
    long = "line of output\n" * 2000
    cut = F.clip_result(long, tok)
    assert len(tok.encode(cut)) < F.RESULT_BUDGET + 20 and "tokens not shown" in cut and F.clip_result("short", tok) == "short"


def test_tokenizer_control_tokens():
    tok = get_tokenizer()
    assert (tok.n_base, tok.n_vocab, tok.vocab_size) == (200019, 200027, 200064)
    assert tok.encode("<|im_start|>") != [tok.im_start] and tok.decode(tok.encode("héllo\n")) == "héllo\n"
    assert sorted(T.NAMES) == list(range(200027, 200032))


# ── the session ────────────────────────────────────────────────────────────────────────────────────
def test_tool_call_and_result_turn():
    tok = get_tokenizer()
    call = F.canonical_call("read", {"path": "notes.txt"})
    script = tok.encode("Let me read it.") + [tok.tool_call] + tok.encode(call) + [tok.end_tool_call, tok.im_end] + tok.encode("It has two lines.") + [tok.im_end]
    s = PiSession(Scripted(script), tok, tape=False)
    s.read([Turn("system", F.pi_system("/p")), Turn("user", "What is in notes.txt?")])
    ev = list(s.answer())
    assert "".join(x for k, x in ev if k == "text") == "Let me read it."
    c = [x for k, x in ev if k == "call"]
    assert len(c) == 1 and c[0]["ok"] and c[0]["name"] == "read" and c[0]["arguments"] == {"path": "notes.txt"} and s.last["finish"] == "stop"
    s.read([Turn("tool", "alpha\nbeta\n")])
    assert "".join(x for k, x in s.answer() if k == "text") == "It has two lines."
    # what the engine read is the conversation in the chat format, token for token
    nl, e = tok.encode("\n"), tok.encode
    want = ([tok.segment, tok.im_start] + e("system\n") + e(F.pi_system("/p")) + [tok.im_end] + nl + [tok.im_start] + e("user\n") + e("What is in notes.txt?") + [tok.im_end] + nl
            + [tok.im_start] + e("assistant\n") + e("Let me read it.") + [tok.tool_call] + e(call) + [tok.end_tool_call, tok.im_end] + nl
            + [tok.im_start] + e("tool\n") + [tok.tool_result] + e("alpha\nbeta\n") + [tok.end_tool_result, tok.im_end] + nl + [tok.im_start] + e("assistant\n") + e("It has two lines."))
    assert s.engine.tokens == want


def test_grep_is_answered_from_the_tape_and_hidden():
    tok = get_tokenizer()
    I = T.ids()
    fact = "Note: the staging database listens on port 48213."
    filler = [Turn("user", "Tell me about tides. " * 30), Turn("assistant", "Tides are caused by the moon. " * 30)]
    key = tok.encode(" the staging database")
    script = [I.call, I.num[0], I.num[20]] + key + [I.end_call] + tok.encode("The staging database listens on port 48213.") + [tok.im_end]
    eng = Scripted(script)
    s = PiSession(eng, tok, tape=True)
    s.read([Turn("user", fact), Turn("assistant", "Noted.")] + filler + [Turn("user", "Which port does the staging database listen on?")])
    text = "".join(x for k, x in s.answer() if k == "text")
    assert text == "The staging database listens on port 48213." and s.last["greps"] == 1 and s.last["grep_hits"] == 1      # the call and its result are not shown
    toks = np.asarray(eng.tokens)
    (c, r, e), = T.grep_spans(toks)
    assert "48213" in tok.decode([int(x) for x in toks[r + 1:e - 1] if x < I.first_special])       # the result holds the fact
    assert (T.run(T.tape_of(toks[:c]), toks[c + 1:r - 1]) == toks[r:e]).all()
    flags = np.flatnonzero(toks == I.flag)
    assert flags[0] == 1 and len(flags) >= len(toks) // T.FLAG_EVERY - 1                           # after <|segment|>, then about every 64 tokens
    assert not any(c <= f < e for f in flags)                                                    # never inside a call or its result


def test_grep_backoff_and_minimum_context():
    tok = get_tokenizer()
    I = T.ids()
    tape = np.asarray(tok.encode("The cache host is kestrel-7.lab.test and the port is 48213. Other words follow here to fill the tape."))
    key = tok.encode(" the port is")
    short = T.run(tape, [I.num[0], I.num[0], *key])
    longer = T.run(tape, [I.num[0], I.num[0], *key], min_after=40)
    assert len(longer) > len(short) and "48213" in tok.decode([int(x) for x in longer[1:-1]])
    wrong = tok.encode(" zebra") + key
    assert len(T.run(tape, [I.num[0], I.num[10], *wrong])) == 2                                  # no hit: the empty result
    assert len(T.run(tape, [I.num[0], I.num[10], *wrong], backoff=True)) > 2                     # the key without its first token hits
    assert len(T.run(tape, [tok.im_start, 5])) == 2                                              # a malformed call


def test_banned_tokens():
    tok = get_tokenizer()
    I = T.ids()
    b = set(banned(tok))
    assert tok.tool_call not in b and I.call not in b and I.end_call not in b and tok.im_end not in b
    assert {tok.im_start, tok.segment, tok.tool_result, I.flag, I.result, I.end_result} <= b
    assert tok.tool_call in set(banned(tok, tools=False)) and I.call in set(banned(tok, tape=False))


def test_repeats_and_the_plain_chat():
    assert repeats(list(range(6)) * 3) == 6 and repeats(list(range(40))) == 0
    tok = get_tokenizer()
    call = F.canonical_call("bash", {"command": "ls"})
    chat = PiChat(Scripted(tok.encode("Hello.") + [tok.tool_call] + tok.encode(call) + [tok.end_tool_call, tok.im_end]), tok, "Be brief.", tape=False)
    out = "".join(chat.ask("hi"))
    assert out.startswith("Hello.") and "[tool call, not run in this chat]" in out and chat.turns[0] == ("user", "hi") and chat.last["finish"] == "stop"


# ── the server ─────────────────────────────────────────────────────────────────────────────────────
def test_server_streams_a_tool_call_and_continues_the_session():
    tok = get_tokenizer()
    call = F.canonical_call("read", {"path": "notes.txt"})
    script = tok.encode("Let me read it.") + [tok.tool_call] + tok.encode(call) + [tok.end_tool_call, tok.im_end] + tok.encode("Two lines: alpha and beta.") + [tok.im_end]
    eng = Scripted(script)
    log = []
    app = App(PiSession(eng, tok, tape=False), eng, tok=tok, log=log)
    srv = serve(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(body):
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return [json.loads(x[6:]) for x in r.read().decode().split("\n\n") if x.startswith("data: {")]
    r1 = {"model": "mambanest", "stream": True, "tools": TOOLS, "messages": [{"role": "system", "content": PI_SYSTEM}, {"role": "user", "content": "What is in notes.txt?"}]}
    ch = post(r1)
    deltas = [c["choices"][0]["delta"] for c in ch if c["choices"]]
    assert "".join(d.get("content") or "" for d in deltas) == "Let me read it."
    tcs = [d["tool_calls"][0] for d in deltas if d.get("tool_calls")]
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "read" and json.loads(tcs[0]["function"]["arguments"]) == {"path": "notes.txt"}
    assert [c["choices"][0]["finish_reason"] for c in ch if c["choices"]][-1] == "tool_calls"
    n_read = eng.pos
    r2 = dict(r1, messages=r1["messages"] + [{"role": "assistant", "content": "Let me read it.", "tool_calls": [{"id": tcs[0]["id"], "type": "function", "function": tcs[0]["function"]}]},
                                             {"role": "tool", "tool_call_id": tcs[0]["id"], "content": "alpha\nbeta\n"}])
    ch = post(r2)                                                # pi sends the history back with the tool result
    assert "".join((c["choices"][0]["delta"].get("content") or "") for c in ch if c["choices"]) == "Two lines: alpha and beta."
    assert log[1]["continued"] and eng.pos < n_read + 40         # only the tool turn and the answer were added
    with urllib.request.urlopen(base + "/health", timeout=5) as r:
        assert json.loads(r.read())["status"] == "ok"
    with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
        assert json.loads(r.read())["data"][0]["id"] == "mambanest"
    bad = urllib.request.Request(base + "/v1/chat/completions", data=b'{"messages": []}', headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as ex:
        urllib.request.urlopen(bad, timeout=5)
    assert ex.value.code == 400
    srv.shutdown()


def test_a_tool_call_made_twice_is_not_sent_a_third_time():
    tok = get_tokenizer()
    call = F.canonical_call("bash", {"command": "ls"})
    tc = [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "ls"})}}]
    again = [{"role": "assistant", "content": "", "tool_calls": tc}, {"role": "tool", "content": "error", "tool_call_id": "c"}]
    script = [tok.tool_call] + tok.encode(call) + [tok.end_tool_call, tok.im_end]
    for history, stopped in ((again * 2, True), (again, False), ([], False)):
        eng = Scripted(script)
        app = App(PiSession(eng, tok, tape=False), eng, tok=tok)
        ev = list(app.chat({"messages": [{"role": "user", "content": "list"}] + history, "tools": [{"type": "function", "function": {"name": "bash"}}]}))
        sent = [e for e in ev if e[0] == "tool"]
        if stopped:
            assert not sent and "tried the same step twice" in ev[-1][1]["text"] and ev[-1][1]["finish"] == "stop" and app.repeats_stopped == 1
        else:
            assert len(sent) == 1 and ev[-1][1]["finish"] == "tool_calls"
    # two calls that take turns (search, fetch, search, fetch): the third search since the user's message is stopped too
    other = [{"role": "assistant", "content": "", "tool_calls": [{"id": "d", "type": "function", "function": {"name": "bash", "arguments": '{"command": "pwd"}'}}]},
             {"role": "tool", "content": "/x", "tool_call_id": "d"}]
    eng = Scripted(script)
    app = App(PiSession(eng, tok, tape=False), eng, tok=tok)
    ev = list(app.chat({"messages": [{"role": "user", "content": "list"}] + again + other + again + other, "tools": [{"type": "function", "function": {"name": "bash"}}]}))
    assert not [e for e in ev if e[0] == "tool"] and app.repeats_stopped == 1


# ── settings and the launcher ──────────────────────────────────────────────────────────────────────
def test_tools_setting(tmp_path):
    assert settings.parse_tools("off") == {"builtin": [], "web": False} and settings.parse_tools(False) == settings.parse_tools("")
    assert settings.parse_tools("on") == {"builtin": ["read", "bash", "edit", "write"], "web": True} == settings.parse_tools(True)
    assert settings.parse_tools("web, bash") == {"builtin": ["bash"], "web": True} and settings.parse_tools(["read"]) == {"builtin": ["read"], "web": False}
    with pytest.raises(ValueError):
        settings.parse_tools("bash,telnet")
    f = tmp_path / "mambanest.toml"
    assert settings.tools_choice("", True, files=(f,)) == (settings.parse_tools("on"), "the default")
    f.write_text('[pi]\ntools = "read,web"\n')
    assert settings.tools_choice("", True, files=(f,)) == ({"builtin": ["read"], "web": True}, "mambanest.toml")
    assert settings.tools_choice("off", True, files=(f,)) == (settings.parse_tools("off"), "--tools")
    f.write_text("tools = [broken")
    with pytest.raises(ValueError, match="not valid TOML"):
        settings.tools_choice("", True, files=(f,))
    assert settings.describe(settings.parse_tools("off")) == "off" and settings.describe(settings.parse_tools("on")) == "read, bash, edit, write, web"
    assert "189" in settings.speed_note(4) and "seed is always one" in settings.speed_note(4) and "333" in settings.speed_note(1)
    assert settings.WEB_EXTENSION.exists() and settings.PROVIDER_EXTENSION.exists()


def test_pi_command_loads_only_our_extensions():
    off = launch.pi_command("pi")
    assert "--no-tools" in off and str(settings.WEB_EXTENSION) not in off and off[off.index("-e") + 1] == str(settings.PROVIDER_EXTENSION)
    on = launch.pi_command("pi", tools=["read", "bash", "web_search", "web_fetch"], web=True, session_dir="/s", extra=["-p", "hi"])
    assert "--no-tools" not in on and on[on.index("--tools") + 1] == "read,bash,web_search,web_fetch" and str(settings.WEB_EXTENSION) in on and "--system-prompt" not in on
    for flag in ("--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files", "--no-mcp"):
        assert flag in on and flag in off
    assert on[-2:] == ["-p", "hi"] and on[on.index("--session-dir") + 1] == "/s"
    assert "--session-dir" not in launch.pi_command("pi", session_dir="/s", extra=["--no-session"])


def test_pi_environment_keeps_the_users_pi_setup_untouched(tmp_path):
    env = launch.pi_env({"HOME": "/h"}, "http://127.0.0.1:1", tmp_path, online=False)
    assert env["PI_CODING_AGENT_DIR"] == str(tmp_path / "pi-agent") and env["PI_OFFLINE"] == "1" and env["PI_TELEMETRY"] == "0" and env["MAMBANEST_URL"] == "http://127.0.0.1:1"
    env = launch.pi_env({"PI_CODING_AGENT_DIR": "/mine"}, "u", tmp_path, online=True)
    assert env["PI_CODING_AGENT_DIR"] == "/mine" and "PI_OFFLINE" not in env


def test_install_command_is_pinned_runs_no_script_and_no_sudo(tmp_path):
    cmd = launch.install_command(tmp_path, npm="npm")
    assert cmd == ["npm", "install", "--prefix", str(tmp_path / ".pi-local"), "--ignore-scripts", "--no-audit", "--no-fund", "@earendil-works/pi-coding-agent@1.6.1"]
    g = launch.install_command(tmp_path, global_=True)
    assert "-g" in g and "--prefix" not in g and "sudo" not in g and "--ignore-scripts" in g


def test_a_missing_pi_is_installed_into_the_repository(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, text in (("node", "#!/bin/sh\necho v24.1.0\n"), ("npm", "#!/bin/sh\nexit 0\n")):
        (bin_ / name).write_text(text)
        (bin_ / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_))
    said, ran = [], []

    def fake_run(cmd, **kw):
        ran.append(cmd)
        pi = launch.local_pi(tmp_path)
        pi.parent.mkdir(parents=True)
        pi.write_text("#!/bin/sh\necho 1.6.1\n")
        pi.chmod(0o755)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    assert launch.ensure_pi(tmp_path, say=said.append, run=fake_run) == str(launch.local_pi(tmp_path))
    assert ran == [launch.install_command(tmp_path, npm=str(bin_ / "npm"))] and "no sudo" in said[0] and said[-1] == "installed pi 1.6.1"
    said.clear()
    assert launch.ensure_pi(tmp_path, say=said.append, run=fake_run) == str(launch.local_pi(tmp_path)) and len(ran) == 1      # found now: not installed again
    assert said == ["pi 1.6.1 from this repository (.pi-local)"]


def test_without_node_or_with_an_old_node_it_says_what_is_missing(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    monkeypatch.setenv("PATH", str(bin_))
    said = []
    assert launch.ensure_pi(tmp_path, say=said.append) is None
    assert "pi needs Node.js 22.19.0 or newer and there is none on the PATH" in said[0] and "./mambanest chat" in said[0]
    for name, text in (("node", "#!/bin/sh\necho v18.20.0\n"), ("npm", "#!/bin/sh\nexit 1\n")):
        (bin_ / name).write_text(text)
        (bin_ / name).chmod(0o755)
    said.clear()
    assert launch.ensure_pi(tmp_path, say=said.append) is None and "this machine has 18.20.0" in said[0]
    (bin_ / "node").write_text("#!/bin/sh\necho v24.1.0\n")
    said.clear()
    fail = lambda cmd, **kw: types.SimpleNamespace(returncode=1, stdout="", stderr="npm ERR! network unreachable")      # noqa: E731
    assert launch.ensure_pi(tmp_path, say=said.append, run=fail) is None and "npm ERR! network unreachable" in said[-1]
    said.clear()
    assert launch.ensure_pi(tmp_path, install=False, say=said.append) is None and "--no-install" in said[0]


def test_server_command_carries_the_settings():
    a = parser().parse_args(["pi", "--k", "1", "--temp", "0.5", "--first-route", "prompt", "--source", "/w"])
    cmd = launch.server_command(a, 9000, python="py", parent=42)
    assert cmd[:7] == ["py", "-m", "mambanest_pi", "serve", "--host", "127.0.0.1", "--port"] and cmd[-2:] == ["--exit-with", "42"]
    for flag, val in (("--k", "1"), ("--temp", "0.5"), ("--first-route", "prompt"), ("--source", "/w"), ("--reroute", "2048")):
        assert cmd[cmd.index(flag) + 1] == val
    assert "--min-p" not in cmd and "--tools" not in cmd                    # not given: the release's own sampling


def test_command_line(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(launch, "run", lambda a, extra, say: seen.update(a=a, extra=extra) or 0)
    assert main([]) == 0 and seen["a"].cmd == "pi" and seen["a"].k == 4 and seen["extra"] == [] and seen["a"].tools == ""
    assert main(["--k", "1", "--tools", "read,bash", "--", "-p", "list the files"]) == 0
    assert seen["a"].k == 1 and seen["a"].tools == "read,bash" and seen["extra"] == ["-p", "list the files"]
    assert main(["pi", "--tools", "off"]) == 0 and seen["a"].tools == "off"
    for bad in (["--k", "5"], ["--k", "0"], ["--reroute", "17"]):
        with pytest.raises(SystemExit):
            main(bad)
    capsys.readouterr()
    assert main(["-p", "hello"]) == 2 and "go after --, for example: ./mambanest -- -p hello" in capsys.readouterr().err
    with pytest.raises(SystemExit) as ex:
        main(["--help"])
    out = capsys.readouterr().out
    assert ex.value.code == 0 and "./mambanest --tools off" in out and "MAMBANEST_SOURCE" in out and "--k N" in out


def test_the_vocabulary_is_kept_next_to_the_weights(tmp_path, monkeypatch):
    import os

    import tiktoken

    from mambanest_pi import fetch
    from mambanest_pi.tokenizer import Tokenizer
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.setenv("MAMBANEST_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: (_ for _ in ()).throw(OSError("no route to host")))
    with pytest.raises(fetch.FetchError, match="tiktoken could not load its vocabulary.*network"):
        Tokenizer()
    assert os.environ["TIKTOKEN_CACHE_DIR"] == str(tmp_path / "cache" / "tiktoken")
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)                  # set by Tokenizer, not by monkeypatch: remove it by hand
