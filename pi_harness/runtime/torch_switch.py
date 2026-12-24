"""One body at a time on PyTorch (PIMIX.md section 11.5): the pi seed, or the tool-session expert once the session has tools.

A SWITCH bundle is a folder with ``spec.json`` only:
    {"kind": "switch", "expert": "pi:<run>/step_<n>", "rule": "call" | "sys" | "sys|call"}
  call   at the start of an assistant turn: the expert once a tool call or a tool result is in the session, else the seed
  sys    the expert for the whole session when its system turn names pi's four built-in tools (read, bash, edit, write)
The switch is one way within a session (seed -> expert). The body that comes in reads the whole session first (state carried, as
the bodies were post-trained); only the body in use is stepped, so decoding costs one body."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Sequence

import torch

from .torch_engine import TorchEngine


class SwitchEngine(TorchEngine):
    def __init__(self, seed, expert, rule: str, tok, **kw) -> None:
        super().__init__([seed, expert], names=["seed", "expert"], **kw)
        self.rule, self.tok = rule, tok
        self.sys_tok = tok.encode("system\n")

    def reset(self) -> None:
        super().reset()
        self.active = 0
        self.members = ["seed"]
        self.switch_log = getattr(self, "switch_log", [])

    @torch.no_grad()
    def _step(self, t: int) -> None:
        m, d = self.models[self.active], self.dec[self.active]
        x = torch.tensor([t], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            self.lp = torch.log_softmax(m.step(x, d).float()[0], -1)
        self.tokens.append(int(t))

    def _has_tools(self) -> bool:
        tk = self.tokens
        if "call" in self.rule and (self.tok.tool_call in tk or self.tok.tool_result in tk):
            return True
        if "sys" in self.rule:
            ims = [i for i, t in enumerate(tk[:8000]) if t == self.tok.im_start][:2]
            if ims and tk[ims[0] + 1:ims[0] + 1 + len(self.sys_tok)] == self.sys_tok:
                from soma_bptt.data.cluster import CONTENT_VOCAB
                txt = self.tok.decode([t for t in tk[ims[0]:ims[1] if len(ims) > 1 else len(tk)] if t < CONTENT_VOCAB]).lower()
                return all(w in txt for w in ("read", "bash", "edit", "write"))
        return False

    def _switch(self) -> None:
        hist = list(self.tokens)
        self.active, self.members = 1, ["expert"]
        self.dec[1] = self.models[1].init_decode(1, self.device, forced_set=0)
        self.tokens = []
        for t in hist:                                      # the expert reads the session so far
            self._step(t)
        self.stats["prefill_tokens"] += len(hist)
        self.switch_log.append({"pos": len(hist)})

    def generate(self, max_new: int = 512, stop: Sequence[int] = (), turn_start: bool = True) -> Iterator[int]:
        if turn_start and self.active == 0 and self._has_tools():
            self._switch()
        yield from super().generate(max_new, stop, turn_start)


def load(bundle: str, seed_dir: str, tok, fetch, device: str = "cuda", snaps: str = "/workspace/pi_experts", **kw) -> SwitchEngine:
    from soma_bptt.grow.evalcache import load_model
    spec = json.loads((Path(bundle) / "spec.json").read_text())
    seed = load_model(seed_dir, device=device)[0]
    st = json.loads((Path(seed_dir) / "state.json").read_text())
    parent = st.get("body_only") or seed_dir
    key = spec["expert"]
    d = Path(snaps) / key.replace(":", "_")
    if not (d / "state.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        fetch(key, d)
    ex = load_model(str(d), parent, device)[0]
    ex.embed = seed.embed
    return SwitchEngine(seed, ex, spec.get("rule", "call"), tok, device=device, **kw)
