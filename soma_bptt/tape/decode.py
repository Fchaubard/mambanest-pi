"""Decoding with the tape tool, under the inference rule of the grow-only run.

The recurrent state restarts at every ``<|segment|>`` and at every position that is a multiple of ``route_every`` (4,096),
exactly as in training (``SomaLM.step``). The decoder keeps the tape (every token of the session except grep calls and
their results), answers a grep call the model writes (``tape/tool.py``), feeds the result back as ordinary input and lets
the model go on. ``tool = False`` masks the call marker: the model must answer from its state alone.

Rows of one batch share the position counter, so their prompts must have one length.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from . import tool as T


@dataclass
class Row:
    tape: list                       # the session without grep calls and results
    out: list = field(default_factory=list)          # document tokens the model wrote
    transcript: list = field(default_factory=list)   # everything after the prompt: text, calls, results
    mode: str = "free"               # free | call | feed
    body: list = field(default_factory=list)
    queue: list = field(default_factory=list)
    calls: int = 0                   # grep calls made
    hits: int = 0                    # grep calls with a non-empty result
    call_tokens: int = 0             # tokens the model wrote for calls (markers included)
    result_tokens: int = 0           # tokens the decoder fed back (markers included)
    other_calls: int = 0             # tool calls that were not grep (left in the text)
    p_call: float = 0.0              # the largest probability of the call marker at a free step
    done: bool = False
    flag_due: bool = False           # a flag that could not be fed at its place (a call was running, or its key was being written)
    since: int = 0                   # document tokens written since the start or the last result


def _boundaries(tokens: np.ndarray, segment_token: int, route_every: int) -> np.ndarray:
    b = tokens == segment_token
    b[:, 0] = True
    if route_every and route_every > 0:
        b[:, ::route_every] = True
    return b


@torch.no_grad()
def forward_states(model, tokens: torch.Tensor):
    """Hidden states and the recurrent state after ``tokens`` (B, L), which start at a state restart (a multiple of
    ``route_every``). Mixer-only blocks without memory reads (the grow-only body); returns ``(hidden, [state per block])``."""
    cfg = model.cfg
    assert not any(b.has_ffn or b.read_block for b in model.blocks), "forward_states: mixer-only blocks without reads"
    bnd = _boundaries(tokens.cpu().numpy().copy(), int(cfg.segment_token), int(cfg.route_every))
    if not cfg.reset_state_at_boundaries:
        bnd[:] = False
        bnd[:, 0] = True
    seq = torch.from_numpy(np.cumsum(bnd, axis=1).astype(np.int32) - 1).to(tokens.device)
    reset0 = torch.ones(tokens.shape[0], dtype=torch.bool, device=tokens.device)
    h = model.embed(tokens)
    states = []
    for blk in model.blocks:
        h, st = blk.core(h, None, None, None, None, None, None, seq, reset0)
        states.append(st)
    return model.norm_f(h), states


class TapeDecoder:
    def __init__(self, model, tool: bool = True, threshold: float = 0.0, max_calls: int = 4, batch_tokens: int = 1 << 18,
                 flag: bool = False) -> None:
        """``threshold``: a call starts when the call marker is the most likely token, or, with ``threshold`` > 0, when its
        probability is at least ``threshold``. ``max_calls``: grep calls per row and generation. ``flag``: the decoder
        feeds the "tape on" flag as the training text has it (``tool.add_flags``): in the prompt, and while it generates
        at every position that is a multiple of ``FLAG_EVERY``."""
        self.model = model.eval()
        self.cfg = model.cfg
        self.tool, self.threshold, self.max_calls = bool(tool), float(threshold), int(max_calls)
        self.flag = bool(flag)
        self.batch_tokens = int(batch_tokens)
        self.I = T.ids()
        self.device = next(model.parameters()).device
        assert self.cfg.n_sets == 1, "the tape decoder runs one body (E = 1)"

    # ── prefill ────────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def prefill(self, prompts: np.ndarray):
        """The decode state after the prompts and the logits for the next token. Only the tokens since the last forced
        restart can reach the state, so only they are run: in one parallel pass, then token by token near the end."""
        cfg, dev = self.cfg, self.device
        B, L = prompts.shape
        R = int(cfg.route_every) if (cfg.route_every and cfg.reset_state_at_boundaries) else 0
        pos0 = ((L - 1) // R) * R if R else 0
        tail = np.ascontiguousarray(prompts[:, pos0:]).astype(np.int64)
        P = tail.shape[1]
        dec = self.model.init_decode(B, dev, forced_set=0)
        dec["pos"] = pos0
        J = 0
        simple = not any(b.has_ffn or b.read_block for b in self.model.blocks)
        if simple and P > 16:
            bnd = _boundaries(tail.copy(), int(cfg.segment_token), R).any(0)
            J = P - 8
            while J > 0 and bnd[max(0, J - 3):J].any():      # the carried conv window may not straddle a restart
                J -= 1
        if J > 0:
            dt = self.model.embed.weight.dtype
            _h, states = forward_states(self.model, torch.from_numpy(tail[:, :J]).to(dev))
            dec["states"] = [blk.mixer.unflatten(*(t.to(dt) for t in blk.mixer.flatten(st))) for blk, st in zip(self.model.blocks, states)]
            dec["pos"] = pos0 + J
        logits = None
        for j in range(J, P):
            logits = self.model.step(torch.from_numpy(tail[:, j]).to(dev), dec)
        return dec, logits

    # ── generation ─────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def generate(self, prompts: np.ndarray, max_new: int = 16, stop: tuple = ()) -> list[Row]:
        """Greedy continuation of every prompt by ``max_new`` document tokens (calls and results do not count)."""
        I = self.I
        prompts = np.asarray(prompts)
        B = prompts.shape[0]
        rows = [Row(tape=[int(x) for x in T.tape_of(prompts[b])]) for b in range(B)]
        if self.flag:
            # as in the training text: no flag in the last tokens before a possible call; it is fed a few tokens later
            fl = [T.add_flags(prompts[b], end_guard=T.FLAG_GUARD) for b in range(B)]
            for b in range(B):
                rows[b].flag_due = fl[b].shape[0] < T.add_flags(prompts[b]).shape[0]
            n = min(f.shape[0] for f in fl)               # one length for the batch (rows differ only when they hold calls or files)
            prompts = np.stack([f[:n] for f in fl])
        dec, logits = self.prefill(prompts)
        dev = self.device
        guard = max_new + self.max_calls * (T.MAX_CALL + 2 + 3 * (2 * T.CAP + T.MAX_KEY + 1) + 2) + 8 + max_new // 64 + 4
        for _ in range(guard):
            lf = logits.float()
            p_call = torch.softmax(lf, -1)[:, I.call].cpu().numpy()
            top = lf.argmax(-1).cpu().numpy()
            lf2 = lf.clone()
            lf2[:, I.call] = float("-inf")
            top_text = lf2.argmax(-1).cpu().numpy()             # the most likely token that is not the call marker
            nxt = np.full(B, I.eot, dtype=np.int64)
            for b, r in enumerate(rows):
                if self.flag and r.mode != "free" and dec["pos"] % T.FLAG_EVERY == 0:
                    r.flag_due = True
                if r.mode == "feed":
                    tok = r.queue.pop(0)
                    r.result_tokens += 1
                    r.transcript.append(tok)
                    if not r.queue:
                        r.mode = "free"
                        r.since = T.FLAG_GUARD              # after a result a flag may come at once, as in the training text
                elif r.mode == "call":
                    tok = int(top[b])
                    if len(r.body) >= T.MAX_CALL:
                        tok = I.end_call                # a call that does not end is cut here
                    r.transcript.append(tok)
                    if tok == I.end_call:
                        res = T.run(np.asarray(r.tape, dtype=np.int64), r.body)
                        r.calls += 1
                        r.hits += int(res.shape[0] > 2)
                        r.call_tokens += len(r.body) + 2
                        r.queue = [int(x) for x in res]
                        r.mode = "feed"
                        r.body = []
                    else:
                        r.body.append(tok)
                else:
                    if r.done or len(r.out) >= max_new:
                        r.done = True
                        tok = I.eot
                    elif self.flag and (r.flag_due or dec["pos"] % T.FLAG_EVERY == 0) and r.since >= T.FLAG_GUARD:
                        tok = I.flag                         # the decoder's own token: not text, not on the tape
                        r.flag_due = False
                        r.transcript.append(tok)
                    else:
                        if self.flag and dec["pos"] % T.FLAG_EVERY == 0:
                            r.flag_due = True                # its place falls where a key may be forming: a little later
                        r.p_call = max(r.p_call, float(p_call[b]))
                        want = int(top[b]) == I.call or (self.threshold > 0 and float(p_call[b]) >= self.threshold)
                        if self.tool and want and r.calls < self.max_calls:
                            tok = I.call
                            r.mode, r.body = "call", []
                            r.transcript.append(tok)
                        else:
                            tok = int(top_text[b])           # the call marker is never written as text
                            r.out.append(tok)
                            r.tape.append(tok)
                            r.transcript.append(tok)
                            r.since += 1
                            if tok in stop:
                                r.done = True
                nxt[b] = tok
            if all(r.done and r.mode == "free" for r in rows):
                break
            logits = self.model.step(torch.from_numpy(nxt).to(dev), dec)
        return rows
