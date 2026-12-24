"""PyTorch runtime adapter for p1align2.Net / p1align2c.Net aligned GRU hidden-state combiners.

Runs step-by-step hidden-state alignment and causal GRU weighting before a single output-head
projection and single softmax (never per-expert softmaxes).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from .hidden_mlx import resolve_align_body_ids


def is_aligned_gru_checkpoint(ck: dict) -> bool:
    """Return True if ``ck`` is a p1align2.Net or p1align2c.Net checkpoint (not raw_comb.HiddenCombiner)."""
    cls_name = str(ck.get("cls", ""))
    if cls_name in ("p1align2.Net", "p1align2c.Net"):
        return True
    state = ck.get("net") or ck.get("state") or {}
    return "gru.weight_ih_l0" in state and "p.weight" in state


class AlignedGRUCombiner(torch.nn.Module):
    """Runtime PyTorch adapter matching p1align2.Net / p1align2c.Net token-for-token."""

    def __init__(
        self,
        *,
        n_bodies: int,
        wkind: str = "pos",
        akind: str = "diag",
        dim: int = 1024,
        proj_dim: int = 64,
        hidden_dim: int = 64,
        k_slots: int = 4,
        has_cache: bool = False,
        rank: int = 0,
        body_keys: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        if wkind not in ("simplex", "pos", "signed"):
            raise ValueError(f"unsupported wkind {wkind!r}")
        self.n_bodies = int(n_bodies)
        self.wkind = str(wkind)
        self.akind = str(akind)
        self.dim = int(dim)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.k_slots = int(k_slots)
        self.has_cache = bool(has_cache)
        self.input_set = "hidden"
        self.body_keys = list(body_keys) if body_keys is not None else None

        self.register_buffer("input_code", torch.tensor(0))
        in_dim = self.k_slots * self.proj_dim + (4 if self.has_cache else 0)
        self.p = torch.nn.Linear(self.dim, self.proj_dim)
        self.a = torch.nn.Sequential(torch.nn.Linear(in_dim, self.hidden_dim), torch.nn.SiLU())
        self.gru = torch.nn.GRU(self.hidden_dim, self.hidden_dim, batch_first=True)
        self.o = torch.nn.Linear(2 * self.hidden_dim, self.k_slots + (1 if self.has_cache else 0))
        self.scale = torch.nn.Parameter(torch.zeros(1))
        if self.has_cache:
            self.leps = torch.nn.Parameter(torch.tensor(-6.0))
            self.register_buffer("cmu", torch.zeros(4, dtype=torch.float32))
            self.register_buffer("csd", torch.ones(4, dtype=torch.float32))
        else:
            self.leps = None
            self.cmu = None
            self.csd = None

        # Per-expert alignment parameters (seed = n_bodies - 1 stays identity)
        self.align = torch.nn.Module()
        self.align.kind = self.akind
        self.align.c = torch.nn.Parameter(torch.zeros(self.n_bodies, self.dim))
        if self.akind == "scalar":
            self.align.a = torch.nn.Parameter(torch.zeros(self.n_bodies, 1))
        elif self.akind != "none":
            self.align.a = torch.nn.Parameter(torch.zeros(self.n_bodies, self.dim))
        if self.akind.startswith("lr"):
            r = int(rank or int(self.akind[2:]))
            self.align.U = torch.nn.Parameter(torch.zeros(self.n_bodies, self.dim, r))
            self.align.V = torch.nn.Parameter(torch.zeros(self.n_bodies, r, self.dim))
        if self.akind == "full":
            self.align.W = torch.nn.Parameter(torch.zeros(self.n_bodies, self.dim, self.dim))

    @classmethod
    def from_checkpoint(
        cls,
        ck: dict,
        expected_body_keys: Optional[Sequence[str]] = None,
    ) -> "AlignedGRUCombiner":
        """Validate and instantiate from a saved p1align2.Net / p1align2c.Net checkpoint dict."""
        if ck.get("diagnostic_only") or ck.get("seed_clamp_gru"):
            raise ValueError("seed-clamped diagnostic cannot be deployed")
        if ck.get("input_set") != "hidden":
            raise ValueError(f"AlignedGRUCombiner requires input_set='hidden', got {ck.get('input_set')!r}")
        state = dict(ck.get("net") or ck.get("state") or {})
        if not state:
            raise ValueError("checkpoint missing 'net'/'state' dict")
        code = state.get("input_code")
        if code is None or int(code) != 0:
            raise ValueError("combiner checkpoint input_code mismatch (expected 0 for hidden-only)")

        ck_keys = ck.get("body_keys")
        if expected_body_keys is not None and ck_keys is None:
            raise ValueError("combiner checkpoint missing body_keys")
        if expected_body_keys is not None and ck_keys is not None:
            if list(ck_keys) != list(expected_body_keys):
                raise ValueError("combiner checkpoint body_keys differ from bundle expert_keys")

        p_w = state["p.weight"]
        proj_dim, dim = int(p_w.shape[0]), int(p_w.shape[1])
        hidden_dim = int(state["gru.weight_hh_l0"].shape[1])
        a0_in = int(state["a.0.weight"].shape[1])
        o_out = int(state["o.weight"].shape[0])
        has_cache = "leps" in state or str(ck.get("cls", "")) == "p1align2c.Net"
        k_slots = o_out - (1 if has_cache else 0)
        expected_in = k_slots * proj_dim + (4 if has_cache else 0)
        if a0_in != expected_in:
            raise ValueError(
                f"unexpected combiner input width {a0_in} (expected {expected_in} for hidden-only "
                f"k={k_slots}, proj={proj_dim}, has_cache={has_cache})"
            )

        n_bodies = int(state["align.c"].shape[0])
        akind = str(ck.get("ak") or ck.get("akind") or ("none" if "align.a" not in state else ("scalar" if state["align.a"].shape[-1] == 1 else "diag")))
        if "align.U" in state and not akind.startswith("lr"):
            akind = f"lr{int(state['align.U'].shape[-1])}"
        if "align.W" in state and akind != "full":
            akind = "full"
        rank = int(state["align.U"].shape[-1]) if "align.U" in state else 0
        wkind = str(ck.get("wk") or ck.get("wkind") or "pos")

        inst = cls(
            n_bodies=n_bodies,
            wkind=wkind,
            akind=akind,
            dim=dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            k_slots=k_slots,
            has_cache=has_cache,
            rank=rank,
            body_keys=ck_keys,
        )
        # Load core parameters (allow optional buffers like cmu/csd to be populated below)
        missing, unexpected = inst.load_state_dict(state, strict=False)
        allowed_missing = {"cmu", "csd"} if has_cache else set()
        bad_missing = [m for m in missing if m not in allowed_missing]
        if bad_missing or unexpected:
            raise ValueError(f"AlignedGRUCombiner state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")
        if has_cache:
            if "cmu" in ck:
                inst.cmu.copy_(torch.as_tensor(np.asarray(ck["cmu"], dtype=np.float32)))
            if "csd" in ck:
                inst.csd.copy_(torch.as_tensor(np.asarray(ck["csd"], dtype=np.float32)))
        return inst

    def init_state(self, device: Optional[torch.device | str] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        dev = device if device is not None else self.p.weight.device
        return torch.zeros((1, 1, self.hidden_dim), device=dev, dtype=dtype)

    def align_step(self, hs: torch.Tensor, body_ids: Sequence[int]) -> torch.Tensor:
        """Align ``hs`` (K, d) into the seed's frame. Slot 0 / seed stays identity; unknown IDs fail closed."""
        if hs.ndim != 2 or hs.shape[0] != len(body_ids):
            raise ValueError(f"expected hs shape ({len(body_ids)}, {self.dim}), got {tuple(hs.shape)}")
        if self.akind == "none":
            return hs.float()
        seed_id = self.n_bodies - 1
        out = hs.float().clone()
        for s in range(1, hs.shape[0]):
            b = int(body_ids[s])
            if b == seed_id:
                continue
            if b < 0 or b > seed_id:
                raise ValueError(f"unknown expert body_id {b} in slot {s} (valid 0..{seed_id})")
            x = out[s]
            y = x * torch.exp(self.align.a[b]) + self.align.c[b]
            if self.akind.startswith("lr"):
                y = y + (x @ self.align.U[b]) @ self.align.V[b]
            if self.akind == "full":
                y = y + x @ self.align.W[b]
            out[s] = y
        return out

    def step(
        self,
        hs: torch.Tensor,
        body_ids: Sequence[int],
        gh: Optional[torch.Tensor] = None,
        cache_ctx: Optional[Sequence[float] | np.ndarray | torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Run one causal step on ``hs`` (K, d) -> ``(h_mix (d,), weights (K,), new_gh (1, 1, H), cache_gate)``."""
        if hs.shape[0] != self.k_slots:
            raise ValueError(f"AlignedGRUCombiner expects {self.k_slots} slots, got {hs.shape[0]}")
        za = self.align_step(hs, body_ids)                                  # (K, d)
        fz = self.p(za / 32.0).reshape(1, 1, -1)                            # (1, 1, K * 64)
        if self.has_cache:
            if cache_ctx is None:
                raise ValueError("cache checkpoint requires cache context")
            else:
                cx_raw = torch.as_tensor(cache_ctx, device=fz.device, dtype=fz.dtype).reshape(1, 1, 4)
                cx = (cx_raw - self.cmu) / self.csd
            inp = torch.cat([fz, cx], dim=-1)
        else:
            inp = fz
        e = self.a(inp)                                                     # (1, 1, H)
        gh0 = self.init_state(device=e.device, dtype=e.dtype) if gh is None else gh
        gru_out, gh2 = self.gru(e, gh0)                                     # (1, 1, H), (1, 1, H)
        o_all = self.o(torch.cat([e, gru_out], dim=-1))[0, 0]               # (K,) or (K+1,)
        if self.has_cache:
            gt: Optional[torch.Tensor] = torch.nn.functional.softplus(o_all[self.k_slots] - 2.0)
            o = o_all[:self.k_slots]
        else:
            gt = None
            o = o_all
        if self.wkind == "simplex":
            bt = torch.softmax(o, dim=-1) * torch.exp(self.scale)
        elif self.wkind == "pos":
            bt = torch.nn.functional.softplus(o + 0.5413) / 4.0
        else:
            bt = o + 0.25
        h_mix = (bt[:, None] * za).sum(dim=0)                               # (d,)
        return h_mix, bt, gh2, gt

    def cache_logit_delta(self, cp: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Additive sparse cache logit term ``g_t * (log(cp + eps) - log(eps))`` matching p1align2cB.py."""
        if not self.has_cache or self.leps is None:
            raise ValueError("cache_logit_delta called on non-cache AlignedGRUCombiner")
        eps = torch.exp(self.leps)
        return gt * (torch.log(cp.float() + eps) - torch.log(eps))


def load_hidden_combiner(
    ck: dict,
    expected_body_keys: Optional[Sequence[str]] = None,
) -> torch.nn.Module:
    """Dispatch hidden-only combiner checkpoint to AlignedGRUCombiner (p1align2/c), SetHiddenCombiner, or HiddenCombiner (MLP)."""
    if is_aligned_gru_checkpoint(ck):
        return AlignedGRUCombiner.from_checkpoint(ck, expected_body_keys=expected_body_keys)
    state = ck.get("state") or ck.get("net") or {}
    if ck.get("arch") == "set_mlp" or "in_proj.weight" in state:
        from pi_harness.mix.set_hidden_comb import SetHiddenCombiner
        return SetHiddenCombiner.load(ck)
    from pi_harness.mix.raw_comb import HiddenCombiner
    return HiddenCombiner.load(ck)


def resolve_member_ids(members: Sequence[str], expert_names: Sequence[str], n_bodies: int) -> list[int]:
    """Map MixEngine member names to alignment body IDs, rejecting unknown experts."""
    body_map = {name: i for i, name in enumerate(expert_names)}
    return resolve_align_body_ids(members, body_map, n_bodies)
