"""Live `/seed_size 80k | 400k | 800k | 4m | 8m | 40m | 80m | 400m | 800m | 4b` Dual-Width GRPO T-Shirt Seed Upgrade for MambaNest MLX (`pi`).

Architecture (`DualWidthSeedEngine`, drop-in wrapper over `HiddenEngine(soma_bptt.chat.engine.Engine)`):
  * `seed_size == "80m"`:
      Runs the standard 1-head `HiddenEngine` (`k` stacked `d=1024` `11`-block bodies with the `80m` SFT+GRPO seed in slot 0 ->
      aligned `1024`-d hidden fusion -> ONE `1024 x 200,064` `int8` head matmul -> `~510 tok/s` on M4 Max) with zero overhead.
  * `seed_size in ("8m", "40m", "400m", "800m", "4b")`:
      Runs **2-Head Heterogeneous GRPO Seed + `81M` Expert Mixing** inside a single `mx.compile`d decode step:
        1. SFT+GRPO T-shirt seed (`d_big` in `{512, 768, 1536, 2048, 3584}`, `L_big` in `{4, 10, 30, 31, 51}`, `int6` group-64 body)
           embeds from & projects through its own tied `int8` group-64 head (`d_big x 200,064`, with `0..200018` vocab rows frozen
           and `200019..200031` chat/tool/tape/grep rows calibrated) -> `lp_seed`.
        2. The `k - 1` routed `81M` experts (`d = 1024`, `11` blocks, `int6` group-64 bodies) embed from the shared
           `81M` `int8` head, align into the `1024`-d shared head frame (`HiddenCombinerMLX.align_mx`), fuse into ONE
           `1024`-d vector `h_exp_mix` (via `HiddenCombinerMLX` expert-panel fusion or router weights), and project
           through the shared `81M` `int8` head (`1024 x 200,064`) -> `lp_experts`.
        3. **Only 2 head matmuls total, zero retraining of any `81M` expert!** Combines exact log-probabilities:
               `lm = mx.logaddexp(log(w_seed) + lp_seed, log(1 - w_seed) + lp_experts)`
           and samples through `Engine._pick(lm, key, recent)` so `call_greedy`, repetition/frequency/presence penalties,
           token bans, and `PiSession` `<|tape_on|>` / `<|grep|>` self-grep tape are 100% preserved!
  * Live mid-session hot-swap (`engine.set_seed_size("800m")`):
      Loads `tshirt_seeds_grpo/<size>/{meta.json, body_int6.safetensors, head_int8.safetensors}` from local cache (or fetches
      on demand with SHA-256 verification) and catches up the newly selected seed on `self.tokens[self.win_start:]` without
      dropping conversation context, tool state, or `<|grep|>` tape.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence

os.environ.setdefault("MLX_METAL_GPU_ARCH", "applegpu_g16g")
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from soma_bptt.chat import engine as E  # noqa: E402
from soma_bptt.chat import fetch as F  # noqa: E402
from pi_harness.runtime.hidden_mlx import (  # noqa: E402
    HiddenCombinerMLX,
    apply_sparse_cache_mx,
    hidden_engine,
    resolve_align_body_ids,
)

TSHIRT_RELEASE_SUBDIR = os.environ.get("MAMBANEST_TSHIRT_SUBDIR", "tshirt_seeds_grpo_v7").strip() or "tshirt_seeds_grpo_v7"
TSHIRT_LEGACY_SUBDIR = "tshirt_seeds_grpo_v7"
TSHIRT_FALLBACK_SUBDIRS = ("tshirt_seeds_grpo_v10", "tshirt_seeds_sft_v10", "tshirt_seeds_grpo_v9", "tshirt_seeds_grpo_v7", "tshirt_seeds_grpo_v5_r4", "tshirt_seeds_grpo_v5_r3", "tshirt_seeds_grpo_v3", "tshirt_seeds_sft")
DUAL_WIDTH_GATE_FILE = "dual_width_gate_mlp64.safetensors"
GATE_TRAINED_SIZES = frozenset({"40m", "80m", "400m", "800m", "4b"})
V10_GATE_BOUNDS = {
    # Capacity-proportional priors S / (S + 3 * 81M): (prior_w, floor_w, conf_floor_w, ceil_w)
    "40m": (0.15, 0.08, 0.14, 0.25),
    "80m": (0.50, 0.45, 0.58, 0.92),
    "400m": (0.62, 0.45, 0.76, 0.93),
    "800m": (0.74, 0.55, 0.86, 0.96),
    "4b": (0.88, 0.75, 0.95, 0.985),
}
GATE_SEED_PRIORS = {
    "40m": 0.35,
    "80m": 0.50,
    "400m": 0.58,
    "800m": 0.68,
    "4b": 0.75,
}
VALID_SEED_SIZES = ("80k", "400k", "800k", "4m", "8m", "40m", "80m", "400m", "800m", "4b")
SEED_SIZE_ALIASES = {
    "": "800m",
    "default": "800m",
    "72k": "80k",
    "373k": "400k",
    "780k": "800k",
    "3.9m": "4m",
    "8.5m": "8m",
    "41m": "40m",
    "81m": "80m",
    "448m": "400m",
    "812m": "800m",
    "4.08b": "4b",
    "4.1b": "4b",
}
REMOTE_SEED_KEY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "80m": ("80m", "80m_x1g"),
    "400m": ("400m", "400m_pass1"),
}
DEFAULT_BIG_SEED_WEIGHTS = {
    "80k": 0.01,
    "400k": 0.02,
    "800k": 0.03,
    "4m": 0.05,
    "8m": 0.08,
    "40m": 0.20,
    "80m": 0.50,
    "400m": 0.58,
    "800m": 0.68,
    "4b": 0.75,
}
SUB_80M_PRIORS: dict[str, tuple[float, float, float]] = {
    "80k": (0.01, 0.005, 0.02),
    "400k": (0.02, 0.01, 0.04),
    "800k": (0.03, 0.015, 0.05),
    "4m": (0.05, 0.025, 0.08),
    "8m": (0.08, 0.04, 0.12),
    "40m": (0.20, 0.12, 0.25),
}


def normalize_seed_size(seed_size: Optional[str]) -> str:
    s = str(seed_size or os.environ.get("MAMBANEST_SEED_SIZE") or "800m").strip().lower()
    s = SEED_SIZE_ALIASES.get(s, s)
    if s not in VALID_SEED_SIZES:
        raise ValueError(f"seed_size must be one of {', '.join(VALID_SEED_SIZES)} (got {seed_size!r})")
    return s


def default_tshirt_source(pi_source: str = "") -> str:
    """Resolve `s3://<bucket>/pi_harness/release/mlx/tshirt_seeds_grpo_v3` (or `<pi_source>/tshirt_seeds_grpo_v3`)."""
    override = os.environ.get("MAMBANEST_TSHIRT_SOURCE", "").strip()
    if override:
        return override.rstrip("/")
    if pi_source:
        p = Path(pi_source)
        if p.is_dir():
            for sub in ("tshirt_seeds_grpo_v10", TSHIRT_RELEASE_SUBDIR, TSHIRT_LEGACY_SUBDIR):
                if (p / sub).is_dir():
                    return str(p / sub)
        return pi_source.rstrip("/") + "/" + TSHIRT_RELEASE_SUBDIR
    from pi_harness.runtime import mac
    base = mac.source("", lib=TSHIRT_RELEASE_SUBDIR).rstrip("/")
    if Path(base).is_dir():
        for sub in ("tshirt_seeds_grpo_v10", TSHIRT_RELEASE_SUBDIR, TSHIRT_LEGACY_SUBDIR):
            if (Path(base) / sub).is_dir():
                return str(Path(base) / sub)
    return base + "/" + TSHIRT_RELEASE_SUBDIR


class DualWidthGateMLX:
    """`12 -> 64 (SiLU) -> 64 (SiLU) -> 1` residual per-token seed-vs-expert mixing gate (`DualWidthGateMLP64`, 20.6 KB)."""

    def __init__(self, weights: dict[str, mx.array], floor_w: float = 0.22, ceil_w: float = 0.92) -> None:
        self.fc1_w_t = weights["fc1.weight"].astype(mx.float32).T
        self.fc1_b = weights["fc1.bias"].astype(mx.float32)
        self.fc2_w_t = weights["fc2.weight"].astype(mx.float32).T
        self.fc2_b = weights["fc2.bias"].astype(mx.float32)
        self.fc3_w_t = weights["fc3.weight"].astype(mx.float32).T
        self.fc3_b = weights["fc3.bias"].astype(mx.float32)
        self.floor_w = float(floor_w)
        self.ceil_w = float(ceil_w)
        self._idx_200032 = mx.arange(200032)
        mx.eval(self.fc1_w_t, self.fc1_b, self.fc2_w_t, self.fc2_b, self.fc3_w_t, self.fc3_b, self._idx_200032)

    @classmethod
    def load(cls, path: Path) -> "DualWidthGateMLX":
        raw = mx.load(str(path))
        return cls(raw)

    def predict_w_and_ent_1d(
        self,
        lp_seed: mx.array,
        lp_exp: mx.array,
        logit_prior,
        floor_w=None,
        ceil_w=None,
        conf_floor_w=None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Exact single-token (`(V,)`) `(w_seed, hs_raw, he_raw)` inside `mx.compile` (`first_dual`).
        Accepts either Python floats or 0-D `mx.array` scalars for prior/bounds so panel changes never recompile."""
        ps = mx.exp(lp_seed)
        pe = mx.exp(lp_exp)
        hs_raw = -mx.sum(ps * lp_seed)
        he_raw = -mx.sum(pe * lp_exp)
        hs = mx.clip(hs_raw, 0.0, 12.0)
        he = mx.clip(he_raw, 0.0, 12.0)

        sub_s = lp_seed[:200032]
        sub_e = lp_exp[:200032]
        is1 = mx.argmax(sub_s)
        ie1 = mx.argmax(sub_e)
        vs1 = sub_s[is1]
        ve1 = sub_e[ie1]
        neg_inf = mx.array(-1e9, dtype=mx.float32)
        vs2 = mx.max(mx.where(self._idx_200032 == is1, neg_inf, sub_s))
        ve2 = mx.max(mx.where(self._idx_200032 == ie1, neg_inf, sub_e))

        t1s = mx.clip(vs1, -12.0, 0.0)
        t1e = mx.clip(ve1, -12.0, 0.0)
        ms = mx.clip(vs1 - vs2, 0.0, 12.0)
        me = mx.clip(ve1 - ve2, 0.0, 12.0)
        agree = (is1 == ie1).astype(mx.float32)
        lpt = mx.clip(lp_exp[200021], -12.0, 0.0) * (1.0 / 6.0)
        lpg = mx.clip(lp_exp[200028], -12.0, 0.0) * (1.0 / 6.0)

        lp_c = logit_prior if isinstance(logit_prior, mx.array) else mx.array(float(logit_prior), dtype=mx.float32)
        x = mx.stack(
            [
                lp_c,
                hs * 0.25,
                he * 0.25,
                (he - hs) * 0.5,
                t1s * 0.25,
                t1e * 0.25,
                (t1s - t1e) * 0.5,
                ms * 0.25,
                me * 0.25,
                agree,
                lpt,
                lpg,
            ]
        )
        h1 = x @ self.fc1_w_t + self.fc1_b
        h1 = h1 * mx.sigmoid(h1)
        h2 = h1 @ self.fc2_w_t + self.fc2_b
        h2 = h2 * mx.sigmoid(h2)
        delta = (h2 @ self.fc3_w_t + self.fc3_b)[0]
        fl = mx.array(self.floor_w, dtype=mx.float32) if floor_w is None else (floor_w if isinstance(floor_w, mx.array) else mx.array(float(floor_w), dtype=mx.float32))
        cl = mx.array(self.ceil_w, dtype=mx.float32) if ceil_w is None else (ceil_w if isinstance(ceil_w, mx.array) else mx.array(float(ceil_w), dtype=mx.float32))
        if conf_floor_w is not None:
            cfl = conf_floor_w if isinstance(conf_floor_w, mx.array) else mx.array(float(conf_floor_w), dtype=mx.float32)
            eff_fl = mx.where((cfl > fl) & (hs < he), cfl, fl)
            w_out = mx.clip(mx.sigmoid(lp_c + delta), eff_fl, cl)
        else:
            w_out = mx.clip(mx.sigmoid(lp_c + delta), fl, cl)
        return w_out, hs_raw, he_raw

    def predict_w_1d(
        self,
        lp_seed: mx.array,
        lp_exp: mx.array,
        logit_prior,
        floor_w=None,
        ceil_w=None,
        conf_floor_w=None,
    ) -> mx.array:
        """Exact single-token (`(V,)`) `w_seed` inside `mx.compile` (`first_dual` / `_mix_dual`)."""
        return self.predict_w_and_ent_1d(lp_seed, lp_exp, logit_prior, floor_w=floor_w, ceil_w=ceil_w, conf_floor_w=conf_floor_w)[0]

    def predict_w_and_ent_batch(
        self,
        lp_seed_2d: mx.array,
        lp_exp_2d: mx.array,
        logit_prior,
        floor_w=None,
        ceil_w=None,
        conf_floor_w=None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Exact batched (`(M, V)`) `(w_seed, hs_raw, he_raw)` inside `mx.compile` (`_spec_round_fn`)."""
        ps = mx.exp(lp_seed_2d)
        pe = mx.exp(lp_exp_2d)
        hs_raw = -mx.sum(ps * lp_seed_2d, axis=-1)
        he_raw = -mx.sum(pe * lp_exp_2d, axis=-1)
        hs = mx.clip(hs_raw, 0.0, 12.0)
        he = mx.clip(he_raw, 0.0, 12.0)

        sub_s = lp_seed_2d[:, :200032]
        sub_e = lp_exp_2d[:, :200032]
        is1 = mx.argmax(sub_s, axis=-1)
        ie1 = mx.argmax(sub_e, axis=-1)
        vs1 = mx.take_along_axis(sub_s, is1[:, None], axis=-1)[:, 0]
        ve1 = mx.take_along_axis(sub_e, ie1[:, None], axis=-1)[:, 0]
        neg_inf = mx.array(-1e9, dtype=mx.float32)
        idx_row = self._idx_200032[None, :]
        vs2 = mx.max(mx.where(idx_row == is1[:, None], neg_inf, sub_s), axis=-1)
        ve2 = mx.max(mx.where(idx_row == ie1[:, None], neg_inf, sub_e), axis=-1)

        t1s = mx.clip(vs1, -12.0, 0.0)
        t1e = mx.clip(ve1, -12.0, 0.0)
        ms = mx.clip(vs1 - vs2, 0.0, 12.0)
        me = mx.clip(ve1 - ve2, 0.0, 12.0)
        agree = (is1 == ie1).astype(mx.float32)
        lpt = mx.clip(lp_exp_2d[:, 200021], -12.0, 0.0) * (1.0 / 6.0)
        lpg = mx.clip(lp_exp_2d[:, 200028], -12.0, 0.0) * (1.0 / 6.0)

        T = int(lp_seed_2d.shape[0])
        lp_c = logit_prior if isinstance(logit_prior, mx.array) else mx.array(float(logit_prior), dtype=mx.float32)
        lp_vec = mx.broadcast_to(lp_c, (T,))
        x = mx.stack(
            [
                lp_vec,
                hs * 0.25,
                he * 0.25,
                (he - hs) * 0.5,
                t1s * 0.25,
                t1e * 0.25,
                (t1s - t1e) * 0.5,
                ms * 0.25,
                me * 0.25,
                agree,
                lpt,
                lpg,
            ],
            axis=-1,
        )
        h1 = x @ self.fc1_w_t + self.fc1_b
        h1 = h1 * mx.sigmoid(h1)
        h2 = h1 @ self.fc2_w_t + self.fc2_b
        h2 = h2 * mx.sigmoid(h2)
        delta = (h2 @ self.fc3_w_t + self.fc3_b)[:, 0]
        fl = mx.array(self.floor_w, dtype=mx.float32) if floor_w is None else (floor_w if isinstance(floor_w, mx.array) else mx.array(float(floor_w), dtype=mx.float32))
        cl = mx.array(self.ceil_w, dtype=mx.float32) if ceil_w is None else (ceil_w if isinstance(ceil_w, mx.array) else mx.array(float(ceil_w), dtype=mx.float32))
        if conf_floor_w is not None:
            cfl = conf_floor_w if isinstance(conf_floor_w, mx.array) else mx.array(float(conf_floor_w), dtype=mx.float32)
            eff_fl = mx.where((cfl > fl) & (hs < he), cfl, fl)
            w_out = mx.clip(mx.sigmoid(lp_vec + delta), eff_fl, cl)
        else:
            w_out = mx.clip(mx.sigmoid(lp_vec + delta), fl, cl)
        return w_out, hs_raw, he_raw

    def predict_w_batch(
        self,
        lp_seed_2d: mx.array,
        lp_exp_2d: mx.array,
        logit_prior: float,
        floor_w: Optional[float] = None,
        ceil_w: Optional[float] = None,
        conf_floor_w: Optional[float] = None,
    ) -> mx.array:
        """Exact batched (`(T, V)`) `w_seed` `(T,)` for `engine.score(...)`."""
        ps = mx.exp(lp_seed_2d)
        pe = mx.exp(lp_exp_2d)
        hs = mx.clip(-mx.sum(ps * lp_seed_2d, axis=-1), 0.0, 12.0)
        he = mx.clip(-mx.sum(pe * lp_exp_2d, axis=-1), 0.0, 12.0)

        sub_s = lp_seed_2d[:, :200032]
        sub_e = lp_exp_2d[:, :200032]
        is1 = mx.argmax(sub_s, axis=-1)
        ie1 = mx.argmax(sub_e, axis=-1)
        vs1 = mx.take_along_axis(sub_s, is1[:, None], axis=-1)[:, 0]
        ve1 = mx.take_along_axis(sub_e, ie1[:, None], axis=-1)[:, 0]
        neg_inf = mx.array(-1e9, dtype=mx.float32)
        idx_row = self._idx_200032[None, :]
        vs2 = mx.max(mx.where(idx_row == is1[:, None], neg_inf, sub_s), axis=-1)
        ve2 = mx.max(mx.where(idx_row == ie1[:, None], neg_inf, sub_e), axis=-1)

        t1s = mx.clip(vs1, -12.0, 0.0)
        t1e = mx.clip(ve1, -12.0, 0.0)
        ms = mx.clip(vs1 - vs2, 0.0, 12.0)
        me = mx.clip(ve1 - ve2, 0.0, 12.0)
        agree = (is1 == ie1).astype(mx.float32)
        lpt = mx.clip(lp_exp_2d[:, 200021], -12.0, 0.0) * (1.0 / 6.0)
        lpg = mx.clip(lp_exp_2d[:, 200028], -12.0, 0.0) * (1.0 / 6.0)

        T = int(lp_seed_2d.shape[0])
        lp_vec = mx.full((T,), logit_prior, dtype=mx.float32)
        x = mx.stack(
            [
                lp_vec,
                hs * 0.25,
                he * 0.25,
                (he - hs) * 0.5,
                t1s * 0.25,
                t1e * 0.25,
                (t1s - t1e) * 0.5,
                ms * 0.25,
                me * 0.25,
                agree,
                lpt,
                lpg,
            ],
            axis=-1,
        )
        h1 = x @ self.fc1_w_t + self.fc1_b
        h1 = h1 * mx.sigmoid(h1)
        h2 = h1 @ self.fc2_w_t + self.fc2_b
        h2 = h2 * mx.sigmoid(h2)
        delta = (h2 @ self.fc3_w_t + self.fc3_b)[:, 0]
        fl = self.floor_w if floor_w is None else float(floor_w)
        cl = self.ceil_w if ceil_w is None else float(ceil_w)
        if conf_floor_w is not None and float(conf_floor_w) > fl:
            eff_fl = mx.where(hs < he, mx.array(float(conf_floor_w), dtype=mx.float32), mx.array(fl, dtype=mx.float32))
            return mx.clip(mx.sigmoid(lp_vec + delta), eff_fl, cl)
        return mx.clip(mx.sigmoid(lp_vec + delta), fl, cl)


class TShirtSeedStore:
    """Lazy, SHA-256-verified fetcher & loader for `tshirt_seeds_grpo/<size>/{meta.json, body_int6.safetensors, head_int8.safetensors}`."""

    def __init__(
        self,
        source_spec: str = "",
        cache_root: Optional[Path] = None,
        min_free_gb: Optional[float] = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self._source_spec = source_spec
        self.cache_root = Path(cache_root or F.default_cache())
        if self._source_spec:
            sp = Path(self._source_spec)
            if sp.is_dir():
                self.cache_dir = sp
            else:
                self.cache_dir = self.cache_root / sp.name
        else:
            self.cache_dir = self.cache_root / TSHIRT_RELEASE_SUBDIR
        self.legacy_cache_dir = self.cache_root / TSHIRT_LEGACY_SUBDIR
        self.fallback_cache_dirs = [self.cache_root / sub for sub in TSHIRT_FALLBACK_SUBDIRS]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_free_gb = float(os.environ.get("MAMBANEST_MIN_FREE_GB", "2")) if min_free_gb is None else float(min_free_gb)
        self.log = log
        self._source: Optional[F.Source] = None
        self._legacy_source: Optional[F.Source] = None
        self._fallback_sources: Optional[list[tuple[str, F.Source]]] = None
        self._remote_resolved: dict[str, tuple[F.Source, str, str]] = {}
        self._gate_mlx: Optional[DualWidthGateMLX] = None
        self._gate_checked: bool = False

    @property
    def source_spec(self) -> str:
        if not self._source_spec:
            self._source_spec = default_tshirt_source()
        return self._source_spec

    @property
    def source(self) -> F.Source:
        if self._source is None:
            self._source = F.Source(self.source_spec)
        return self._source

    @property
    def fallback_sources(self) -> list[tuple[str, F.Source]]:
        if self._fallback_sources is None:
            out: list[tuple[str, F.Source]] = []
            spec = self.source_spec
            if spec.endswith("/" + TSHIRT_RELEASE_SUBDIR):
                base_p = spec[: -len(TSHIRT_RELEASE_SUBDIR)]
                for sub in TSHIRT_FALLBACK_SUBDIRS:
                    out.append((sub, F.Source(base_p + sub)))
            self._fallback_sources = out
        return self._fallback_sources

    @property
    def legacy_source(self) -> Optional[F.Source]:
        if self._legacy_source is None:
            fbs = self.fallback_sources
            if fbs:
                self._legacy_source = fbs[0][1]
        return self._legacy_source

    def load_gate_mlx(self) -> Optional[DualWidthGateMLX]:
        """Load `dual_width_gate_mlp64.safetensors` (`20.6 KB`) from local cache (or fetch once if online)."""
        if os.environ.get("MAMBANEST_DUAL_GATE", "1") == "0":
            return None
        if self._gate_checked:
            return self._gate_mlx
        self._gate_checked = True
        gp = self.cache_dir / DUAL_WIDTH_GATE_FILE
        if not gp.is_file() or gp.stat().st_size < 1024:
            copied = False
            for fb_dir in self.fallback_cache_dirs:
                leg_gp = fb_dir / DUAL_WIDTH_GATE_FILE
                if leg_gp.is_file() and leg_gp.stat().st_size >= 1024:
                    gp.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(leg_gp, gp)
                    except OSError:
                        import shutil
                        shutil.copy2(leg_gp, gp)
                    copied = True
                    break
            if not copied and os.environ.get("MAMBANEST_OFFLINE", "") in ("", "0"):
                try:
                    F.fetch(self.source, DUAL_WIDTH_GATE_FILE, gp, min_free_gb=0.0)
                except Exception:
                    for _sub, fb_src in self.fallback_sources:
                        try:
                            F.fetch(fb_src, DUAL_WIDTH_GATE_FILE, gp, min_free_gb=0.0)
                            break
                        except Exception:
                            pass
        if gp.is_file() and gp.stat().st_size >= 1024:
            try:
                self._gate_mlx = DualWidthGateMLX.load(gp)
            except Exception:
                self._gate_mlx = None
        return self._gate_mlx

    def _read_remote_meta(self, size: str) -> tuple[F.Source, str, str, dict]:
        candidates = (size,) + tuple(k for k in REMOTE_SEED_KEY_CANDIDATES.get(size, ()) if k != size)
        sources: list[tuple[str, F.Source]] = [(TSHIRT_RELEASE_SUBDIR, self.source), *self.fallback_sources]
        last_err: Optional[Exception] = None
        for sub_name, src in sources:
            for rkey in candidates:
                try:
                    data = src.read_json(f"{rkey}/meta.json")
                    self._remote_resolved[size] = (src, sub_name, rkey)
                    return src, sub_name, rkey, data
                except Exception as ex:
                    last_err = ex
        assert last_err is not None
        raise last_err

    def _find_cached_fallback_meta(self, size: str) -> Optional[tuple[str, dict]]:
        for sub_name, fb_dir in zip(TSHIRT_FALLBACK_SUBDIRS, self.fallback_cache_dirs):
            leg_mp = fb_dir / size / "meta.json"
            if leg_mp.is_file():
                d = json.loads(leg_mp.read_text())
                return sub_name, dict(
                    d,
                    remote_legacy=(not _has_trained_special_rows(d)),
                    cache_legacy_only=True,
                    cache_fallback_subdir=sub_name,
                )
        return None

    def meta(self, size: str) -> dict:
        size = normalize_seed_size(size)
        d = self.cache_dir / size
        d.mkdir(parents=True, exist_ok=True)
        mp = d / "meta.json"
        if not mp.exists():
            if os.environ.get("MAMBANEST_OFFLINE", "") not in ("", "0"):
                fb_hit = self._find_cached_fallback_meta(size)
                if fb_hit is not None:
                    return fb_hit[1]
                raise F.FetchError(f"tshirt seed {size}/meta.json not in local cache ({mp}) and MAMBANEST_OFFLINE is set")
            else:
                # If a locally cached v5_r4/v3 fallback already exists on disk AND v7 isn't on Wasabi yet, check Wasabi v7 first, then reuse local fallback immediately!
                try:
                    src_used, sub_name, rkey, data = self._read_remote_meta(size)
                    from_fallback = (sub_name != TSHIRT_RELEASE_SUBDIR)
                    data = dict(
                        data,
                        remote_subdir=rkey,
                        remote_legacy=(from_fallback and not _has_trained_special_rows(data)),
                    )
                    if from_fallback:
                        fb_mp = self.cache_root / sub_name / size / "meta.json"
                        fb_mp.parent.mkdir(parents=True, exist_ok=True)
                        if not fb_mp.is_file():
                            tmp_fb = fb_mp.with_name("meta.json.part")
                            tmp_fb.write_text(json.dumps(data, indent=2) + "\n")
                            os.replace(tmp_fb, fb_mp)
                        return dict(data, cache_legacy_only=True, cache_fallback_subdir=sub_name)
                    tmp = mp.with_name("meta.json.part")
                    tmp.write_text(json.dumps(data, indent=2) + "\n")
                    os.replace(tmp, mp)
                except Exception:
                    fb_hit = self._find_cached_fallback_meta(size)
                    if fb_hit is not None:
                        return fb_hit[1]
                    raise
        return json.loads(mp.read_text())

    def ensure_files(self, size: str, quiet: bool = False, verify_sha256: bool = False) -> tuple[Path, Path, dict]:
        """Ensure `(body_path, head_path, meta)` exist locally and match manifest byte sizes (& SHA-256 on fetch or `verify_sha256`)."""
        size = normalize_seed_size(size)
        meta = self.meta(size)
        res_pair = self._remote_resolved.get(size)
        fb_sub = str(meta.get("cache_fallback_subdir") or TSHIRT_LEGACY_SUBDIR)
        if res_pair is not None:
            src_used, fb_sub_res, rkey = res_pair
            if meta.get("cache_legacy_only"):
                fb_sub = fb_sub_res
        else:
            src_map = dict(self.fallback_sources)
            src_used = src_map.get(fb_sub, self.source) if meta.get("cache_legacy_only") else self.source
            rkey = str(
                meta.get("remote_subdir")
                or ("80m_x1g" if (size == "80m" and "x1g-grpo" in str(meta.get("label", ""))) else ("400m_pass1" if (size == "400m" and "grpo-v3" in str(meta.get("label", ""))) else size))
            )
        d = (self.cache_root / fb_sub / size) if meta.get("cache_legacy_only") else (self.cache_dir / size)
        d.mkdir(parents=True, exist_ok=True)
        out_paths = []
        for role in ("body", "head"):
            info = meta[role]
            fn = info["file"]
            fp = d / fn
            have_ok = fp.exists() and fp.stat().st_size == int(info["bytes"])
            if not have_ok:
                for cand_dir in self.fallback_cache_dirs:
                    leg_fp = cand_dir / size / fn
                    if leg_fp.is_file() and leg_fp.stat().st_size == int(info["bytes"]):
                        try:
                            if fp.exists():
                                fp.unlink()
                            os.link(leg_fp, fp)
                            have_ok = True
                            break
                        except OSError:
                            pass
            if have_ok and verify_sha256:
                if F.sha256_file(fp) != str(info["sha256"]):
                    fp.unlink()
                    have_ok = False
            if not have_ok:
                if os.environ.get("MAMBANEST_OFFLINE", "") not in ("", "0"):
                    raise F.FetchError(f"tshirt seed {size}/{fn} not on disk and MAMBANEST_OFFLINE is set")
                t0 = time.time()
                if not quiet:
                    self.log(f"  fetching T-shirt {size} {role} ({info['bytes'] / 1e6:.1f} MB) ...")
                fetched = False
                for cand_src in [src_used, *[s for _n, s in self.fallback_sources if s is not src_used]]:
                    try:
                        F.fetch(
                            cand_src,
                            f"{rkey}/{fn}",
                            fp,
                            size=int(info["bytes"]),
                            sha256=str(info["sha256"]),
                            min_free_gb=self.min_free_gb,
                        )
                        fetched = True
                        break
                    except Exception:
                        continue
                if not fetched:
                    raise F.FetchError(f"failed fetching T-shirt {size}/{fn} across release + fallback sources")
                if not quiet:
                    self.log(f"  fetched T-shirt {size} {role}: {info['bytes'] / 1e6:.1f} MB in {time.time() - t0:.1f}s, checksum ok")
            out_paths.append(fp)
        return out_paths[0], out_paths[1], meta

    def load_mlx(self, size: str, dt=mx.float16, quiet: bool = False) -> tuple[dict, dict, dict]:
        """Return `(body_dict, head_dict, meta_dict)` loaded in MLX."""
        body_p, head_p, meta = self.ensure_files(size, quiet=quiet)
        body = E.load_body(body_p, dt)
        head = E.load_head(head_p, dt)
        return body, head, meta


def _stack_dims(stack: dict) -> tuple[int, int, int, int, int]:
    """`(din, nh, cdim, dconv, ds)` for an arbitrary T-shirt Mamba-2 body stack."""
    lay, _ = E.layers_of(stack["flat"], stack["L"], stack["bits"], stack["n_lin"])
    din = int(lay[0]["gnorm"].shape[-1])
    nh = int(lay[0]["A"].shape[-1])
    cdim = int(lay[0]["conv_w"].shape[1])
    dconv = int(lay[0]["conv_w"].shape[2])
    return din, nh, cdim, dconv, (cdim - din) // 2


def _has_trained_special_rows(meta: Optional[dict]) -> bool:
    """True when rows `200019..200031` (`<|im_start|>..<|end_grep_result|>`, including `<|tape_on|>` `200027`) are trained in `head_int8`."""
    if not meta:
        return False
    return bool(meta.get("grpo_post_trained", False) or meta.get("unfrozen_special_rows"))


def _filter_big_ids(ids: Sequence[int], pi_trained: bool = True, special_trained: bool = False) -> list[int]:
    """Sanitize token IDs before feeding a DualWidth T-shirt seed (`8m`, `40m`, `400m`, `800m`, `4b`):
      * When `special_trained=True` (GRPO seed with calibrated `200019..200031` head rows), keep `0..200031` intact
        so `<|tape_on|>` and `<|grep|>..<|end_grep_result|>` notes flow directly in the trained grammar.
      * Legacy pre-GRPO fallback (`special_trained=False`): drop `<|tape_on|>` (`200027`) and map `>= 200028`
        (plus `200019..200024` when `not pi_trained`) to newline (`198`)."""
    if special_trained:
        return [198 if int(x) >= 200032 else int(x) for x in ids]
    out: list[int] = []
    for x in ids:
        ix = int(x)
        if ix == 200027:
            continue
        if ix >= 200028 or (not pi_trained and 200019 <= ix <= 200024):
            out.append(198)
        else:
            out.append(ix)
    return out


def _embed_with_head(head: dict, d_model: int, ids: mx.array, dt) -> mx.array:
    arr, bits = head["arrays"], head["bits"]
    if bits:
        flat = ids.reshape(-1)
        rows = mx.dequantize(arr[0][flat], arr[1][flat], arr[2][flat], group_size=E.GROUP, bits=bits).astype(dt)
        return rows.reshape(*ids.shape, d_model)
    return arr[0][ids].astype(dt)


def _logits_with_head(head: dict, h: mx.array) -> mx.array:
    arr, bits = head["arrays"], head["bits"]
    if bits:
        lg = mx.quantized_matmul(h, arr[0], arr[1], arr[2], transpose=True, group_size=E.GROUP, bits=bits).astype(E.F32)
    else:
        lg = (h @ arr[0].T).astype(E.F32)
    sp = head.get("special_fp16")
    if sp is not None:
        lg_sp = (h @ sp.T).astype(E.F32)
        sp_idx = mx.arange(200019, 200032, dtype=mx.int32)
        lg = lg.at[..., sp_idx].add(lg_sp - lg[..., 200019:200032])
    return lg


def fuse_experts_only_mx(
    combiner: Optional[HiddenCombinerMLX],
    weights_mode: str,
    h_exp: mx.array,
    exp_align_slots: Optional[dict],
    logw_exp: mx.array,
) -> tuple[mx.array, mx.array]:
    """Fuse `k_exp` (`k - 1`) `81M` expert hidden states `(k_exp, 1024)` into ONE aligned `1024`-d hidden vector
    `(h_exp_mix (1024,), b_exp (k_exp,))` in the shared `81M` head frame, with ZERO `80m` seed body execution!"""
    za = combiner.align_mx(h_exp, exp_align_slots) if isinstance(combiner, HiddenCombinerMLX) else h_exp.astype(mx.float32)
    k_exp = int(za.shape[0])
    if k_exp == 1:
        return za[0], mx.ones((1,), dtype=mx.float32)

    if isinstance(combiner, HiddenCombinerMLX) and weights_mode == "combiner" and combiner.arch in ("set_mlp", "mlp"):
        w = combiner.mx_weights()
        if combiner.arch == "set_mlp":
            p0 = (za * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w["in_proj.weight"].T + w["in_proj.bias"]
            p = p0 * mx.sigmoid(p0)
            ctx = mx.mean(p, axis=0, keepdims=True)
            q = ctx @ w["q_proj.weight"].T + w["q_proj.bias"]
            k_proj = p @ w["k_proj.weight"].T + w["k_proj.bias"]
            qk = mx.sum(q * k_proj, axis=-1) * mx.array(1.0 / math.sqrt(float(combiner.width)), dtype=mx.float32)
            cat = mx.concatenate([p, p - mx.broadcast_to(ctx, p.shape)], axis=-1)
            hs0 = cat @ w["h_proj.weight"].T + w["h_proj.bias"]
            lwf = logw_exp.astype(mx.float32)
            lw = lwf - mx.logsumexp(lwf, axis=0)
            if "geom_proj.weight" in w:
                sq = za * za
                rms = mx.sqrt(mx.mean(sq, axis=-1) + mx.array(1e-6, dtype=mx.float32)) * mx.array(1.0 / 8.0, dtype=mx.float32)
                u = za * mx.rsqrt(mx.sum(sq, axis=-1, keepdims=True) + mx.array(1e-6, dtype=mx.float32))
                u_mean = mx.mean(u, axis=0, keepdims=True)
                u_anchor = u_mean * mx.rsqrt(mx.sum(u_mean * u_mean, axis=-1, keepdims=True) + mx.array(1e-6, dtype=mx.float32))
                cos_anchor = mx.sum(u * u_anchor, axis=-1)
                cos_panel = mx.sum(u * u_mean, axis=-1)
                is_seed = mx.zeros((k_exp,), dtype=mx.float32)
                g = mx.stack([rms, cos_anchor, cos_panel, is_seed, lw], axis=-1)
                hs0 = hs0 + (g @ w["geom_proj.weight"].T + w["geom_proj.bias"])
            hs = hs0 * mx.sigmoid(hs0)
            delta = (hs @ w["out_proj.weight"].T + w["out_proj.bias"])[:, 0] + qk
            scores = delta + w["prior_eta"].reshape(()) * lw
            b_exp = mx.softmax(scores, axis=0)
            return (b_exp[:, None] * za).sum(axis=0), b_exp
        # arch == "mlp"
        z0 = (za * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w["net.0.weight"].T + w["net.0.bias"]
        u = z0 * mx.sigmoid(z0)
        scores = (u @ w["net.2.weight"].T + w["net.2.bias"])[:, 0]
        b_exp = mx.softmax(scores, axis=0)
        return (b_exp[:, None] * za).sum(axis=0), b_exp

    if weights_mode == "equal":
        b_exp = mx.full((k_exp,), 1.0 / float(k_exp), dtype=mx.float32)
    else:
        b_exp = mx.softmax(logw_exp.astype(mx.float32), axis=0)
    return (b_exp[:, None] * za).sum(axis=0), b_exp


def fuse_experts_batch_mx(
    combiner: Optional[HiddenCombinerMLX],
    weights_mode: str,
    h_exp_kTd: mx.array,
    exp_align_slots: Optional[dict],
    logw_exp: mx.array,
) -> mx.array:
    """Vectorized batched equivalent of `fuse_experts_only_mx`: `(k_exp, T, 1024) -> (T, 1024)` float32."""
    hf = h_exp_kTd.astype(mx.float32)  # (K, T, D)
    if isinstance(combiner, HiddenCombinerMLX) and exp_align_slots is not None:
        za = hf * exp_align_slots["scale"][:, None, :] + exp_align_slots["bias"][:, None, :]
    else:
        za = hf
    k_exp = int(za.shape[0])
    if k_exp == 1:
        return za[0]
    # Transpose to (T, K, D) for batched combiner matmuls
    za_tkd = mx.swapaxes(za, 0, 1)
    T_len = int(za_tkd.shape[0])
    if isinstance(combiner, HiddenCombinerMLX) and weights_mode == "combiner" and combiner.arch in ("set_mlp", "mlp"):
        w = combiner.mx_weights()
        if combiner.arch == "set_mlp":
            p0 = (za_tkd * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w["in_proj.weight"].T + w["in_proj.bias"]
            p = p0 * mx.sigmoid(p0)
            ctx = mx.mean(p, axis=1, keepdims=True)
            q = ctx @ w["q_proj.weight"].T + w["q_proj.bias"]
            k_proj = p @ w["k_proj.weight"].T + w["k_proj.bias"]
            qk = mx.sum(q * k_proj, axis=-1) * mx.array(1.0 / math.sqrt(float(combiner.width)), dtype=mx.float32)
            cat = mx.concatenate([p, p - mx.broadcast_to(ctx, p.shape)], axis=-1)
            hs0 = cat @ w["h_proj.weight"].T + w["h_proj.bias"]
            lwf = logw_exp.astype(mx.float32)
            lw = mx.broadcast_to((lwf - mx.logsumexp(lwf, axis=0))[None, :], (T_len, k_exp))
            if "geom_proj.weight" in w:
                sq = za_tkd * za_tkd
                rms = mx.sqrt(mx.mean(sq, axis=-1) + mx.array(1e-6, dtype=mx.float32)) * mx.array(1.0 / 8.0, dtype=mx.float32)
                u = za_tkd * mx.rsqrt(mx.sum(sq, axis=-1, keepdims=True) + mx.array(1e-6, dtype=mx.float32))
                u_mean = mx.mean(u, axis=1, keepdims=True)
                u_anchor = u_mean * mx.rsqrt(mx.sum(u_mean * u_mean, axis=-1, keepdims=True) + mx.array(1e-6, dtype=mx.float32))
                cos_anchor = mx.sum(u * u_anchor, axis=-1)
                cos_panel = mx.sum(u * u_mean, axis=-1)
                is_seed = mx.zeros((T_len, k_exp), dtype=mx.float32)
                g = mx.stack([rms, cos_anchor, cos_panel, is_seed, lw], axis=-1)
                hs0 = hs0 + (g @ w["geom_proj.weight"].T + w["geom_proj.bias"])
            hs = hs0 * mx.sigmoid(hs0)
            delta = (hs @ w["out_proj.weight"].T + w["out_proj.bias"])[..., 0] + qk
            scores = delta + w["prior_eta"].reshape(()) * lw
            b_exp = mx.softmax(scores, axis=-1)
            return mx.sum(b_exp[:, :, None] * za_tkd, axis=1)
        z0 = (za_tkd * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w["net.0.weight"].T + w["net.0.bias"]
        u = z0 * mx.sigmoid(z0)
        scores = (u @ w["net.2.weight"].T + w["net.2.bias"])[..., 0]
        b_exp = mx.softmax(scores, axis=-1)
        return mx.sum(b_exp[:, :, None] * za_tkd, axis=1)
    if weights_mode == "equal":
        b_exp = mx.full((1, k_exp, 1), 1.0 / float(k_exp), dtype=mx.float32)
    else:
        b_exp = mx.softmax(logw_exp.astype(mx.float32), axis=0)[None, :, None]
    return mx.sum(b_exp * za_tkd, axis=1)


def dual_width_seed_engine(base=None):
    """Return `DualWidthSeedEngine` wrapping `HiddenEngine(E.Engine)` with live `/seed_size 8m|40m|80m|400m|800m|4b`."""
    HiddenBase = base if base is not None else hidden_engine(E.Engine)

    class DualWidthSeedEngine(HiddenBase):
        def __init__(
            self,
            *args,
            seed_size: str = "80m",
            tshirt_store: Optional[TShirtSeedStore] = None,
            big_seed_weight: Optional[float] = None,
            manifest_seed_floor: float = 0.0,
            gate_override_path: Optional[Path] = None,
            **kw,
        ) -> None:
            self.seed_size = "80m"
            self.tshirt_store = tshirt_store or TShirtSeedStore()
            self._manifest_seed_floor = float(manifest_seed_floor or 0.0)
            self._big_seed_weight_override = float(big_seed_weight) if big_seed_weight is not None else (
                float(os.environ["MAMBANEST_BIG_SEED_WEIGHT"]) if os.environ.get("MAMBANEST_BIG_SEED_WEIGHT") else None
            )
            self._meta_80m: Optional[dict] = None
            self._80m_wired: bool = False
            self._big_meta: Optional[dict] = None
            self._big_head: Optional[dict] = None
            self._big_body: Optional[dict] = None
            self._big_stack: Optional[dict] = None
            self._big_d: int = 0
            self._big_states: Optional[list] = None
            self._big_h: Optional[mx.array] = None
            self._exp_stack: Optional[dict] = None
            self._exp_states: Optional[list] = None
            self._exp_h: Optional[mx.array] = None
            self._exp_align_slots: Optional[dict] = None
            self._exp_logw: Optional[mx.array] = None
            self._dual_gate: Optional[DualWidthGateMLX] = (
                DualWidthGateMLX.load(Path(gate_override_path))
                if (gate_override_path is not None and Path(gate_override_path).is_file() and os.environ.get("MAMBANEST_DUAL_GATE", "1") != "0")
                else self.tshirt_store.load_gate_mlx()
            )
            self._anchor_in_tool: bool = False
            self._dual_fns: dict = {}
            self._align_ones = mx.ones((1, 1), dtype=E.F32)
            self._align_zeros = mx.zeros((1, 1), dtype=E.F32)
            self._sc_zero_ids = mx.zeros((16,), dtype=mx.int32)
            self._sc_zero_delta = mx.zeros((16,), dtype=E.F32)
            mx.eval(self._align_ones, self._align_zeros, self._sc_zero_ids, self._sc_zero_delta)
            # Phase 2 lossless speculative decoding state (exact decode-layout body_verify_m)
            self._spec_drafter_mode: str = os.environ.get("MAMBANEST_SPEC_DRAFTER", "80m").strip().lower()
            self._spec_gamma: int = max(0, int(os.environ.get("MAMBANEST_SPEC_GAMMA", "4")))
            self._spec_adaptive: bool = os.environ.get("MAMBANEST_SPEC_ADAPTIVE", "1") != "0"
            self._draft_loaded_mode: str = ""
            self._draft_body: Optional[dict] = None
            self._draft_head: Optional[dict] = None
            self._draft_meta: Optional[dict] = None
            self._draft_stack: Optional[dict] = None
            self._draft_d: int = 0
            self._draft_states: Optional[list] = None
            self._draft_pos: int = 0
            self._draft_win_start: int = 0
            self._draft_k4_stack: Optional[dict] = None
            self._draft_k4_members: tuple[str, ...] = ()
            self._spec_fns: dict = {}
            self._spec_stats: dict = {"rounds": 0, "drafted": 0, "accepted": 0, "draft_s": 0.0, "verify_s": 0.0, "sync_s": 0.0}

            target_size = normalize_seed_size(seed_size)
            if len(args) >= 2:
                self._wire_80m_grpo_seed_body(args[1], eager=(target_size == "80m"))
            super().__init__(*args, **kw)
            if target_size != "80m" or self._80m_is_v10_dual():
                self.set_seed_size(target_size, _force=True)

        def _80m_is_v10_dual(self) -> bool:
            """True when `tshirt_seeds_grpo_v10/80m/meta.json` has `v10_post_trained: true` (own trained `200019..200031` wire rows + `DualWidthGateMLP64`)."""
            m = self._meta_80m
            if m is None:
                try:
                    m = self.tshirt_store.meta("80m")
                    self._meta_80m = m
                except Exception:
                    return False
            return bool((m or {}).get("v10_post_trained", False))

        def _wire_80m_grpo_seed_body(self, get_body_fn, eager: bool = False) -> None:
            """Point slot-0 `get_body('seed')` in 1-head `80m` `HiddenEngine` mode to `tshirt_seeds_grpo/80m/body_int6.safetensors`."""
            if self._80m_wired:
                return
            cached_meta = self.tshirt_store.cache_dir / "80m" / "meta.json"
            if not eager and not cached_meta.is_file():
                return
            try:
                body_80m_p, _head_80m_p, meta_80m = self.tshirt_store.ensure_files("80m", quiet=True)
            except Exception:
                return
            self._meta_80m = meta_80m
            if hasattr(get_body_fn, "path_of"):
                orig_path_of = get_body_fn.path_of
                get_body_fn.path_of = lambda nm, _p=str(body_80m_p), _orig=orig_path_of: (_p if nm == "seed" else _orig(nm))
                if hasattr(get_body_fn, "bodies") and "seed" in get_body_fn.bodies:
                    b_old = get_body_fn.bodies.pop("seed")
                    del b_old
                    if hasattr(get_body_fn, "sizes"):
                        get_body_fn.sizes.pop("seed", None)
                self._80m_wired = True

        @property
        def is_dual_width(self) -> bool:
            return self._big_stack is not None

        def _need(self) -> list[int]:
            if isinstance(self.combiner, HiddenCombinerMLX):
                return []
            return super()._need()

        def _router_seed_prob_np(self, fallback: float = 0.5) -> float:
            """Thread-safe pure-NumPy router seed probability (avoids cross-thread MLX ops in `/status`)."""
            lw_arr = getattr(self, "lw", None)
            if isinstance(lw_arr, np.ndarray) and len(lw_arr) == len(self.members):
                return float(np.exp(lw_arr[0]))
            z = getattr(self, "_logw_np", None)
            if isinstance(z, np.ndarray) and len(z) == len(self.members):
                zf = z.astype(np.float64)
                zf = zf - zf.max()
                ez = np.exp(zf)
                return float(ez[0] / ez.sum())
            return float(fallback)

        def active_seed_weight(self) -> float:
            if not self.is_dual_width:
                if len(self.members) <= 1:
                    return 1.0
                return self._router_seed_prob_np(0.5)
            if len(self.members) <= 1:
                return 1.0
            if self.weights == "equal":
                return 1.0 / float(len(self.members))
            if self._big_seed_weight_override is not None:
                return float(np.clip(self._big_seed_weight_override, 0.01, 0.99))
            pi_trained = bool((self._big_meta or {}).get("pi_post_trained", False))
            top_exp = self.members[1] if len(self.members) > 1 else ""
            if self.seed_size in SUB_80M_PRIORS:
                # Sub-80M T-shirt seeds (80K..40M) mixed with 3 x 81M routed experts (237M):
                # use size-proportional prior so the router's 80M-calibrated w_router never overweights a small seed.
                sub_base, sub_floor, sub_cap = SUB_80M_PRIORS[self.seed_size]
                if top_exp in ("pi81m-v2r11-liveweb-grounding", "pi81m-v2r11-workspace-refactor"):
                    return float(sub_floor)
                w_router = self._router_seed_prob_np(sub_base)
                if w_router < 0.25:
                    return float(np.clip(sub_floor + (sub_base - sub_floor) * (w_router / 0.25), sub_floor, sub_base))
                return float(np.clip(min(sub_base, w_router), sub_floor, sub_cap))
            raw_def = (self._big_meta or {}).get("default_seed_weight", DEFAULT_BIG_SEED_WEIGHTS.get(self.seed_size, 0.60))
            base_w = float(np.clip(raw_def, 0.15, 0.85))
            if not pi_trained:
                base_w = min(base_w, 0.28)
            w_router = self._router_seed_prob_np(base_w)
            size_floors = {"400m": 0.45, "800m": 0.55, "4b": 0.65}
            size_caps = {"400m": 0.85, "800m": 0.90, "4b": 0.92}
            floor_w = size_floors.get(self.seed_size, 0.45) if pi_trained else 0.12
            cap_w = size_caps.get(self.seed_size, 0.85) if pi_trained else 0.34
            if not pi_trained and top_exp in ("pi81m-v2r11-liveweb-grounding", "pi81m-v2r11-workspace-refactor"):
                return 0.18
            if w_router < 0.25:
                return float(np.clip(floor_w + (base_w - floor_w) * (w_router / 0.25), floor_w, base_w))
            return float(np.clip(max(base_w, w_router), floor_w, cap_w))

        def _zero_states_for(self, stack: dict, sdt=None) -> list:
            k_s = stack["k"]
            din, nh, cdim, dconv, ds = _stack_dims(stack)
            st = [
                (
                    mx.zeros((k_s, cdim, dconv - 1), dtype=self.dt),
                    mx.zeros((k_s, nh, din // nh, ds), dtype=sdt or self.sdt),
                )
                for _ in range(stack["L"])
            ]
            mx.eval(st)
            return st

        def _prefill_arbitrary(self, stack: dict, head: dict, d_model: int, ids: Sequence[int], states: Optional[list] = None):
            """Run fast Metal scan prefill for any Mamba-2 `stack` and `head` (`d_model` = 1024, 1536, 2048, or 3584)."""
            k_s = stack["k"]
            layers, norm_f = E.layers_of(stack["flat"], stack["L"], stack["bits"], stack["n_lin"])
            if states is None:
                din, nh, cdim, dconv, ds = _stack_dims(stack)
                pst = [
                    [
                        mx.zeros((k_s, dconv - 1, cdim), dtype=self.dt),
                        mx.zeros((k_s, nh, din // nh, ds), dtype=E.F32),
                    ]
                    for _ in range(stack["L"])
                ]
            else:
                pst = [[mx.swapaxes(c, 1, 2), s.astype(E.F32)] for c, s in states]
            t0 = time.perf_counter()
            h = None
            for i in range(0, len(ids), self.prefill_tokens):
                part = mx.array(np.asarray(ids[i : i + self.prefill_tokens], dtype=np.int32))
                emb = _embed_with_head(head, d_model, part, self.dt)
                x = mx.broadcast_to(emb[None], (k_s, part.shape[0], d_model))
                h = E.body_forward(layers, norm_f, x, pst, last_only=True)
                mx.eval(h, pst)
            self.stats["prefill_tokens"] += len(ids) * k_s
            self.stats["prefill_seconds"] += time.perf_counter() - t0
            out_states = [(mx.swapaxes(c, 1, 2), s.astype(self.sdt)) for c, s in pst]
            mx.eval(out_states)
            return h, out_states

        def _prefill_big(self, ids: Sequence[int], states: Optional[list] = None, stack: Optional[dict] = None, head: Optional[dict] = None, d_model: Optional[int] = None, meta: Optional[dict] = None):
            bst = stack if stack is not None else self._big_stack
            bhd = head if head is not None else self._big_head
            bd = int(d_model if d_model is not None else self._big_d)
            m_use = meta if meta is not None else self._big_meta
            pi_tr = bool((m_use or {}).get("pi_post_trained", False))
            spec_tr = _has_trained_special_rows(m_use)
            big_ids = _filter_big_ids(ids, pi_trained=pi_tr, special_trained=spec_tr)
            if not big_ids:
                if states is None:
                    return None, self._zero_states_for(bst)
                return self._big_h, states
            return self._prefill_arbitrary(bst, bhd, bd, big_ids, states)

        def _is_inside_open_grep(self) -> bool:
            for t in reversed(self.tokens[-64:]):
                if t == 200029 or t == 200031:
                    return False
                if t == 200028:
                    return True
            return False

        def _is_after_tool_result(self) -> int:
            """0 = user turn start; 1 = after normal `<|tool_result|>`; 2 = after failing `<|tool_result|>` (exit code != 0 / FAILED / Error)."""
            im_starts = 0
            tr_end_idx = -1
            n_tok = len(self.tokens)
            for back in range(1, min(n_tok + 1, 256)):
                t = self.tokens[n_tok - back]
                if t == 200024:  # <|end_tool_result|>
                    tr_end_idx = n_tok - back
                    break
                if t == 200019:
                    im_starts += 1
                    if im_starts >= 2:
                        return 0
            if tr_end_idx < 0:
                return 0
            tr_start_idx = max(0, tr_end_idx - 180)
            for idx in range(tr_end_idx - 1, max(-1, tr_end_idx - 900), -1):
                if self.tokens[idx] == 200023:  # <|tool_result|>
                    tr_start_idx = idx + 1
                    break
            tail_ids = [x for x in self.tokens[max(tr_start_idx, tr_end_idx - 120) : tr_end_idx] if x < 199998]
            head_ids = [x for x in self.tokens[tr_start_idx : min(tr_end_idx, tr_start_idx + 80)] if x < 199998]
            if hasattr(self, "router") and hasattr(getattr(self, "router", None), "tok"):
                tk = self.router.tok
                snip = (tk.decode(head_ids) + "\n" + tk.decode(tail_ids)).lower()
                if any(k in snip for k in ("command exited with code", "failed", "assertionerror", "traceback", "error:")):
                    # Cap active failing-test tool retries at <= 4 tool-call blocks in the current episode so it never loops unboundedly
                    n_tc = sum(1 for x in self.tokens[-3000:] if x == 200021)
                    if n_tc < 9:
                        return 2
            return 1

        def _is_recipe_turn(self) -> bool:
            try:
                from soma_bptt.data.tokenizer import get_tokenizer
                import re as _re
                tok = get_tokenizer()
                u_hdr = tok.encode("user\n")
                tail = self.tokens[-1024:]
                for i in range(len(tail) - len(u_hdr) - 1, -1, -1):
                    if tail[i] == 200019 and tail[i + 1 : i + 1 + len(u_hdr)] == u_hdr:
                        ub = i + 1 + len(u_hdr)
                        ue = next((j for j in range(ub, len(tail)) if tail[j] == 200020), len(tail))
                        u_low = tok.decode([x for x in tail[ub:ue] if x < 199999]).lower()
                        return bool(_re.search(r"\b(?:recipe\s+for|that\s+recipe|guacamole|salad|pasta|curry|soup)\b", u_low))
            except Exception:
                pass
            return False

        def _has_nonempty_grep_in_current_turn(self) -> bool:
            """True when the current open assistant turn (`<|im_start|>assistant\\n ...` without `<|im_end|>`)
            contains a non-empty `<|grep_result|> ... <|end_grep_result|>` (`200030` .. `200031` with >=1 hit token)."""
            saw_end_res = False
            tokens_inside_res = 0
            for t in reversed(self.tokens[-512:]):
                if t == 200019 or t == 200020:
                    return False
                if t == 200031:
                    saw_end_res = True
                    tokens_inside_res = 0
                elif t == 200030:
                    if saw_end_res and tokens_inside_res > 0:
                        return True
                    saw_end_res = False
                elif saw_end_res:
                    tokens_inside_res += 1
            return False

        def _compute_exp_align_slots(self, exp_names: Sequence[str]) -> Optional[dict]:
            if not exp_names or not isinstance(self.combiner, HiddenCombinerMLX) or not self.combiner.has_align:
                return None
            full_ids = resolve_align_body_ids(["seed", *exp_names], self.body_id_map, self.combiner.n_bodies)
            full_slots = self.combiner.align_params_mx(full_ids)
            if full_slots is None:
                return None
            return {k: v[1:] for k, v in full_slots.items()}

        def set_seed_size(self, size: str, seed_weight: Optional[float] = None, _force: bool = False) -> dict:
            """Hot-swap `/seed_size 8m | 40m | 80m | 400m | 800m | 4b` live, catching up state on current window if mid-chat."""
            target = normalize_seed_size(size)
            if seed_weight is not None:
                self._big_seed_weight_override = float(np.clip(float(seed_weight), 0.01, 0.99))

            if (not _force) and target == self.seed_size and (target != "80m" or self.is_dual_width == self._80m_is_v10_dual()):
                return self.seed_status()

            t0 = time.perf_counter()
            ctx = list(self.tokens[self.win_start :])
            if target == "80m" and not self._80m_is_v10_dual():
                # Legacy 1-head 80m HiddenEngine (when 80m shares the exact 81M head wire rows)
                self._wire_80m_grpo_seed_body(self.get_body, eager=True)
                cur_members = list(self.members)
                cur_logw = np.array(self.logw, dtype=np.float32)
                self.seed_size = "80m"
                self._big_meta = None
                self._big_head = None
                self._big_body = None
                self._big_stack = None
                self._big_d = 0
                self._big_states = None
                self._big_h = None
                self._exp_stack = None
                self._exp_states = None
                self._exp_h = None
                self._exp_align_slots = None
                self._exp_logw = None
                self._dual_fns.clear()
                self._spec_fns.clear()
                self._draft_states = None
                self._draft_pos = 0
                self._draft_win_start = self.win_start
                self._draft_k4_stack = None
                self._draft_k4_members = ()
                super().set_members(cur_members, cur_logw, rebuild_all=True)
                return dict(self.seed_status(), switch_seconds=round(time.perf_counter() - t0, 3), caught_up_tokens=len(ctx))

            # Load dual-head T-shirt seed (`80m` v10, `400m`, `800m`, `4b`, or sub-80m `80k..40m`)
            was_1head = not self.is_dual_width
            old_80m_states = self.states if was_1head else None
            old_80m_h = self.h if was_1head else None
            old_members = list(self.members)
            old_logw = np.array(self.logw, dtype=np.float32)

            big_body, big_head, meta = self.tshirt_store.load_mlx(target, self.dt)
            big_stack = E.stack_bodies([big_body])
            big_d = int(meta["model"]["d_model"])

            if ctx:
                big_h, big_states = self._prefill_big(ctx, stack=big_stack, head=big_head, d_model=big_d, meta=meta)
            else:
                big_h = None
                big_states = self._zero_states_for(big_stack)

            exp_names = old_members[1:]
            if exp_names:
                exp_stack = E.stack_bodies([self.get_body(m) for m in exp_names])
                exp_align = self._compute_exp_align_slots(exp_names)
                exp_logw = mx.array(old_logw[1:], dtype=E.F32)
                if was_1head and old_80m_states is not None:
                    # Reuse live expert states directly from slots 1..k-1 without re-prefilling experts!
                    exp_states = [(c[1:], s[1:]) for c, s in old_80m_states]
                    exp_h = old_80m_h[1:] if old_80m_h is not None else None
                elif not was_1head and self._exp_states is not None:
                    exp_states = self._exp_states
                    exp_h = self._exp_h
                elif ctx:
                    exp_h, exp_states = self._prefill_arbitrary(exp_stack, self.head, self.d, ctx)
                else:
                    exp_h = None
                    exp_states = self._zero_states_for(exp_stack)
            else:
                exp_stack, exp_states, exp_h, exp_align, exp_logw = None, None, None, None, None

            self.seed_size = target
            self._big_meta = meta
            self._big_head = big_head
            self._big_body = big_body
            self._big_stack = big_stack
            self._big_d = big_d
            self._big_states = big_states
            self._big_h = big_h
            self._exp_stack = exp_stack
            self._exp_states = exp_states
            self._exp_h = exp_h
            self._exp_align_slots = exp_align
            self._exp_logw = exp_logw
            self._anchor_in_tool = False
            self._dual_fns.clear()
            self._spec_fns.clear()
            self._draft_states = None
            self._draft_pos = 0
            self._draft_win_start = self.win_start
            self._draft_k4_stack = None
            self._draft_k4_members = ()
            self.h = big_h  # keeps `assert self.h is not None` satisfied when prompt has been fed
            mx.eval(
                self._big_states,
                *([self._big_h] if self._big_h is not None else []),
                *([self._exp_states] if self._exp_states is not None else []),
                *([self._exp_h] if self._exp_h is not None else []),
            )
            mx.clear_cache()
            return dict(self.seed_status(), switch_seconds=round(time.perf_counter() - t0, 3), caught_up_tokens=len(ctx))

        def _use_dual_gate(self) -> bool:
            return (
                self.is_dual_width
                and self._dual_gate is not None
                and self.seed_size in GATE_TRAINED_SIZES
                and self._big_seed_weight_override is None
                and self.weights != "equal"
                and len(self.members) > 1
            )

        def _is_v10_clean_seed(self) -> bool:
            return bool((self._big_meta or {}).get("v10_post_trained", False))

        def _clean_gate_enabled(self) -> bool:
            env_cg = os.environ.get("MAMBANEST_CLEAN_V7_GATE", "").strip()
            if env_cg == "0":
                return False
            if env_cg == "1":
                return True
            return bool((self._big_meta or {}).get("v7_clean_gate", False)) or self._is_v10_clean_seed()

        @staticmethod
        def _clean_gate_eff_w(w_in, lp_s, in_struct, b21, b28):
            """Preserve DualWidthGateMLP64's 0.45 domain-expert floor on ordinary prose/code tokens while keeping
            confident GRPO seed `<|tool_call|>` (200021), `<|grep|>` (200028), and open structured spans >= 0.82."""
            seed_tc = (lp_s[200021] + b21) > mx.array(-0.693147, dtype=E.F32)
            seed_gr = (lp_s[200028] + b28) > mx.array(-1.203973, dtype=E.F32)
            return mx.where(in_struct | seed_tc | seed_gr, mx.maximum(w_in, mx.array(0.82, dtype=E.F32)), w_in)

        def _gate_floor_w(self, after_tool_res: Optional[int] = None, is_recipe: Optional[bool] = None) -> float:
            top_exp = self.members[1] if len(self.members) > 1 else ""
            if self.seed_size == "40m":
                if top_exp in ("pi81m-v2r11-liveweb-grounding", "pi81m-v2r11-workspace-refactor"):
                    return 0.06
                return 0.08
            if self._is_v10_clean_seed():
                env_v10_fl = os.environ.get("MAMBANEST_V10_SEED_FLOOR", "").strip()
                if env_v10_fl:
                    return float(env_v10_fl)
                if self.seed_size in V10_GATE_BOUNDS:
                    return float(V10_GATE_BOUNDS[self.seed_size][1])
                if self._manifest_seed_floor > 0.0:
                    return float(self._manifest_seed_floor)
                return 0.45
            atr = self._is_after_tool_result() if after_tool_res is None else int(after_tool_res)
            if atr == 0:
                if top_exp == "pi81m-v2r11-memgpt-persona-recall":
                    return 0.20
                rec_flag = self._is_recipe_turn() if is_recipe is None else bool(is_recipe)
                if top_exp == "pi81m-v2r11-human-chat-math" and rec_flag:
                    return 0.16
            if self.seed_size == "400m":
                return 0.62
            if self.seed_size == "800m":
                return 0.76
            if self.seed_size == "4b":
                return 0.80
            return 0.22

        def _gate_conf_floor_w(self, after_tool_res: Optional[int] = None, is_recipe: Optional[bool] = None) -> float:
            """Higher seed floor whenever `H_seed < H_exp` (the big seed is more confident than the 3 routed 81M experts)."""
            top_exp = self.members[1] if len(self.members) > 1 else ""
            if self.seed_size == "40m":
                return self._gate_floor_w(after_tool_res=after_tool_res, is_recipe=is_recipe)
            if self._is_v10_clean_seed() and self.seed_size in V10_GATE_BOUNDS:
                return float(max(self._gate_floor_w(after_tool_res=after_tool_res, is_recipe=is_recipe), V10_GATE_BOUNDS[self.seed_size][2]))
            if not self._is_v10_clean_seed():
                atr = self._is_after_tool_result() if after_tool_res is None else int(after_tool_res)
                if atr == 0:
                    if top_exp == "pi81m-v2r11-memgpt-persona-recall":
                        return 0.32
                    rec_flag = self._is_recipe_turn() if is_recipe is None else bool(is_recipe)
                    if top_exp == "pi81m-v2r11-human-chat-math" and rec_flag:
                        return 0.28
            if self.seed_size == "400m":
                return 0.75
            if self.seed_size == "800m":
                return 0.86
            if self.seed_size == "4b":
                return 0.90
            return self._gate_floor_w(after_tool_res=after_tool_res, is_recipe=is_recipe)

        def _gate_ceil_w(self) -> float:
            if self._is_v10_clean_seed() and self.seed_size in V10_GATE_BOUNDS:
                return float(V10_GATE_BOUNDS[self.seed_size][3])
            if self.seed_size == "40m":
                return 0.22
            if self.seed_size == "800m":
                return 0.95
            if self.seed_size == "4b":
                return 0.96
            return 0.92

        def _gate_logit_prior(self, after_tool_res: Optional[int] = None, is_recipe: Optional[bool] = None) -> float:
            top_exp = self.members[1] if len(self.members) > 1 else ""
            if self.seed_size == "40m":
                wp = float(np.clip(self.active_seed_weight(), 0.06, 0.20))
            elif self._is_v10_clean_seed() and self.seed_size in V10_GATE_BOUNDS:
                wp = float(np.clip(V10_GATE_BOUNDS[self.seed_size][0], 0.05, 0.98))
            elif not self._is_v10_clean_seed():
                atr = self._is_after_tool_result() if after_tool_res is None else int(after_tool_res)
                rec_flag = self._is_recipe_turn() if is_recipe is None else bool(is_recipe) if atr == 0 else False
                if atr == 0 and top_exp == "pi81m-v2r11-memgpt-persona-recall":
                    wp = 0.28
                elif atr == 0 and top_exp == "pi81m-v2r11-human-chat-math" and rec_flag:
                    wp = 0.26
                else:
                    wp = float(GATE_SEED_PRIORS.get(self.seed_size, self.active_seed_weight()))
                    wp = float(np.clip(wp, 0.05, 0.95))
            else:
                wp = float(GATE_SEED_PRIORS.get(self.seed_size, self.active_seed_weight()))
                wp = float(np.clip(wp, 0.05, 0.95))
            return math.log(wp / (1.0 - wp))

        def seed_status(self) -> dict:
            if not self.is_dual_width:
                m80 = self._meta_80m or {}
                return {
                    "seed_size": "80m",
                    "label": m80.get("label", "80m"),
                    "pi_post_trained": bool(m80.get("pi_post_trained", True)),
                    "grpo_post_trained": bool(m80.get("grpo_post_trained", False)),
                    "d_model": self.d,
                    "n_blocks": self.stack["L"],
                    "heads_evaluated": 1,
                    "seed_weight": round(self.active_seed_weight(), 3),
                    "dual_gate": "off",
                }
            m = (self._big_meta or {}).get("model", {})
            return {
                "seed_size": self.seed_size,
                "label": (self._big_meta or {}).get("label", self.seed_size),
                "pi_post_trained": bool((self._big_meta or {}).get("pi_post_trained", False)),
                "grpo_post_trained": bool((self._big_meta or {}).get("grpo_post_trained", False)),
                "d_model": int(m.get("d_model", self._big_d)),
                "n_blocks": int(m.get("n_blocks", self._big_stack["L"])),
                "heads_evaluated": 2 if len(self.members) > 1 else 1,
                "seed_weight": round(self.active_seed_weight(), 3),
                "dual_gate": "DualWidthGateMLP64" if self._use_dual_gate() else "static",
            }

        # ── Engine overrides (active ONLY when `self.is_dual_width`; `80m` runs `super()` untouched) ──
        def reset(self) -> None:
            if not self.is_dual_width:
                super().reset()
                return
            self.tokens = []
            self.members = ["seed"]
            self._logw_np = np.zeros((1,), dtype=np.float32)
            self.logw = mx.zeros((1,), dtype=E.F32)
            self._big_states = self._zero_states_for(self._big_stack)
            self._big_h = None
            self._exp_stack = None
            self._exp_states = None
            self._exp_h = None
            self._exp_align_slots = None
            self._exp_logw = None
            self._anchor_in_tool = False
            self.h = None
            self.win_start = 0
            self.routed_at, self.routed_on = -1, 0
            self.key = mx.random.key(self.sampler.new_seed())
            self.reset_recent()
            self.route_log = []
            self.scored = set()
            self._obs = []
            self._draft_states = None
            self._draft_pos = 0
            self._draft_win_start = 0

        def set_members(self, members: Sequence[str], logw, info: Optional[dict] = None, rebuild_all: bool = False) -> None:
            if not self.is_dual_width:
                super().set_members(members, logw, info=info, rebuild_all=rebuild_all)
                return
            t0 = time.perf_counter()
            members = list(members)
            assert members and members[0] == "seed", f"DualWidthSeedEngine requires slot 0 == 'seed', got {members}"
            logw_np = np.asarray(logw, dtype=np.float32)
            ctx = self.tokens[self.win_start :]

            # 1. Seed slot (`_big_stack`): keep state unless `rebuild_all`
            if rebuild_all:
                if ctx:
                    self._big_h, self._big_states = self._prefill_big(ctx)
                else:
                    self._big_h = None
                    self._big_states = self._zero_states_for(self._big_stack)

            # 2. Routed `81M` expert slots (`members[1:]`)
            old_exp = {m: i for i, m in enumerate(self.members[1:])}
            exp_names = members[1:]
            if not exp_names:
                self._exp_stack = None
                self._exp_states = None
                self._exp_h = None
                self._exp_align_slots = None
                self._exp_logw = None
            else:
                new_exp_stack = E.stack_bodies([self.get_body(m) for m in exp_names])
                fresh = [m for m in exp_names if m not in old_exp or rebuild_all]
                rows_h, rows_st = {}, {}
                if fresh and ctx:
                    sub = E.stack_bodies([self.get_body(m) for m in fresh]) if len(fresh) < len(exp_names) else new_exp_stack
                    fh, fst = self._prefill_arbitrary(sub, self.head, self.d, ctx)
                    for j, m in enumerate(fresh):
                        rows_h[m] = fh[j]
                        rows_st[m] = [(c[j], s[j]) for c, s in fst]
                zero_exp = None
                hs, sts = [], []
                for m in exp_names:
                    if m in rows_h:
                        hs.append(rows_h[m])
                        sts.append(rows_st[m])
                    elif m in old_exp and not rebuild_all and self._exp_states is not None:
                        i = old_exp[m]
                        hs.append(self._exp_h[i] if self._exp_h is not None else None)
                        sts.append([(c[i], s[i]) for c, s in self._exp_states])
                    else:
                        if zero_exp is None:
                            zero_exp = self._zero_states_for(E.stack_bodies([self.get_body(exp_names[0])]))
                        hs.append(None)
                        sts.append([(c[0], s[0]) for c, s in zero_exp])
                self._exp_stack = new_exp_stack
                self._exp_states = [(mx.stack([st[l][0] for st in sts]), mx.stack([st[l][1] for st in sts])) for l in range(new_exp_stack["L"])]
                self._exp_h = mx.stack(hs) if all(x is not None for x in hs) else None
                self._exp_align_slots = self._compute_exp_align_slots(exp_names)
                self._exp_logw = mx.array(logw_np[1:], dtype=E.F32)

            self.members = members
            self._logw_np = logw_np
            self.logw = mx.array(logw_np, dtype=E.F32)
            self._set_lw(logw_np)
            self.h = self._big_h
            self._draft_k4_stack = None
            self._draft_k4_members = ()
            mx.eval(
                self._big_states,
                self.logw,
                *([self._big_h] if self._big_h is not None else []),
                *([self._exp_states] if self._exp_states is not None else []),
                *([self._exp_h] if self._exp_h is not None else []),
            )
            dt = time.perf_counter() - t0
            self.stats["catchup_seconds"] += dt
            if info is not None:
                w_s = self.active_seed_weight()
                if exp_names:
                    ew = np.exp(logw_np[1:] - logw_np[1:].max())
                    ew = ew / ew.sum()
                    disp_w = [round(float(w_s), 3)] + [round(float((1.0 - w_s) * x), 3) for x in ew]
                else:
                    disp_w = [1.0]
                info = dict(
                    info,
                    weights=disp_w,
                    seed_size=self.seed_size,
                    new=[m for m in exp_names if m not in old_exp],
                    seconds=round(dt, 3),
                    caught_up_tokens=len(ctx) if (rebuild_all or any(m not in old_exp for m in exp_names)) else 0,
                )
                self.route_log.append(info)
                self.on_event(dict(info, event="route"))

        def _restart(self) -> None:
            if not self.is_dual_width:
                super()._restart()
                return
            t0 = time.perf_counter()
            self.win_start = self.window_start(self.pos)
            ctx = self.tokens[self.win_start :]
            self._big_h, self._big_states = self._prefill_big(ctx)
            if self._exp_stack is not None:
                self._exp_h, self._exp_states = self._prefill_arbitrary(self._exp_stack, self.head, self.d, ctx)
            self.h = self._big_h
            self.stats["restarts"] += 1
            dt = time.perf_counter() - t0
            self.stats["catchup_seconds"] += dt
            self.on_event({"event": "restart", "pos": self.pos, "window_start": self.win_start, "seconds": round(dt, 3)})

        def feed(self, ids: Sequence[int], scored: Optional[Sequence[bool]] = None) -> None:
            if not self.is_dual_width:
                super().feed(ids, scored=scored)
                return
            ids = [int(i) for i in ids]
            if not ids:
                return
            if scored is not None:
                self.scored.update(len(self.tokens) + i for i, s in enumerate(scored) if s)
            self.tokens.extend(ids)
            if self.window_start(self.pos) != self.win_start:
                self._at_boundary()
            elif (
                len(ids) == 1
                and self._big_states is not None
                and (self._exp_stack is None or self._exp_states is not None)
                and getattr(self, "fused", False)
            ):
                # Fast decode-layout 1-token advance (e.g. session.py's FLAG_EVERY=64 `[I.flag]` injection: ~8 ms vs 65 ms mamba2_prefill!)
                adv_out = self._dual_fn("advance")(mx.array(ids[0], dtype=mx.int32), *self._flat_dual_args())
                mx.eval(*adv_out)
                self._unpack_dual_advance(adv_out)
                if self._draft_stack is not None:
                    self._sync_drafter()
            else:
                self._big_h, self._big_states = self._prefill_big(ids, self._big_states)
                if self._exp_stack is not None:
                    self._exp_h, self._exp_states = self._prefill_arbitrary(
                        self._exp_stack, self.head, self.d, ids, self._exp_states
                    )
                self.h = self._big_h
                if self._draft_stack is not None:
                    self._sync_drafter()

        def _mix_dual(self, h_big: mx.array, h_exp: Optional[mx.array], exp_logw: Optional[mx.array], in_call: bool = False) -> mx.array:
            """2-Head Heterogeneous Mixing:
               1. `h_big` `(1, d_big)` -> `big_head` (`int8`) -> `lp_seed` `(V,)`
               2. If `k_exp > 0`: `h_exp` `(k_exp, 1024)` -> `fuse_experts_only_mx` -> `head_80m` (`int8`) -> `lp_exp` `(V,)`
               3. `lm = logaddexp(log(w_seed) + lp_seed, log(1 - w_seed) + lp_exp)`.
                  For post-trained `400m`/`800m`/`4b` seeds, `lm_mix` (with elevated `w_seed` floor inside tool calls and
                  veto protection when `lp_seed[<|tool_call|>] < -3.5`) governs `<|tool_call|>` and tool JSON arguments,
                  delegating only `<|grep|>` (`in_grep | trig_grep`) and `>= 200027` wire rows to `lp_exp`."""
            lg_seed = _logits_with_head(self._big_head, h_big.astype(self.dt))[0]
            if self.sparse_cache is not None:
                c_ids, c_delta, c_gamma = self.sparse_cache(self.tokens)
                lg_seed = apply_sparse_cache_mx(lg_seed, c_ids, c_delta, c_gamma)
            lp_seed = lg_seed - mx.logsumexp(lg_seed, axis=-1)
            if h_exp is None or self._exp_stack is None:
                return lp_seed
            h_exp_mix, _ = fuse_experts_only_mx(self.combiner, self.weights, h_exp, self._exp_align_slots, exp_logw)
            lg_exp = _logits_with_head(self.head, h_exp_mix[None].astype(self.dt))[0]
            if self.sparse_cache is not None:
                lg_exp = apply_sparse_cache_mx(lg_exp, c_ids, c_delta, c_gamma)
            lp_exp = lg_exp - mx.logsumexp(lg_exp, axis=-1)
            lg_top_exp = _logits_with_head(self.head, self._exp_h[0][None].astype(self.dt))[0]
            if self.sparse_cache is not None:
                lg_top_exp = apply_sparse_cache_mx(lg_top_exp, c_ids, c_delta, c_gamma)
            lp_top_exp = lg_top_exp - mx.logsumexp(lg_top_exp, axis=-1)
            in_grep_now = self._is_inside_open_grep()
            post_grep_hit = (not in_grep_now) and self._has_nonempty_grep_in_current_turn()
            pi_trained = bool((self._big_meta or {}).get("pi_post_trained", False))
            special_trained = _has_trained_special_rows(self._big_meta)
            legacy_seed = bool((self._big_meta or {}).get("remote_legacy", False))
            big_pi_seed = pi_trained and ((self.seed_size in ("400m", "800m", "4b")) or (self._is_v10_clean_seed() and self.seed_size == "80m"))
            big_special_seed = big_pi_seed and special_trained and not legacy_seed
            if in_grep_now and not big_special_seed:
                return lp_exp
            if in_call and not big_pi_seed:
                return lp_exp
            if post_grep_hit:
                w_pg = mx.array(0.18, dtype=E.F32)
                lm_pg = mx.logaddexp(mx.log(w_pg) + lp_seed, mx.log(1.0 - w_pg) + lp_top_exp)
                if big_pi_seed and not in_call:
                    is_tc_pg = mx.arange(lp_exp.shape[0]) == 200021
                    veto_pg = lp_seed[200021] < mx.array(-1.9 if big_special_seed else -3.5, dtype=E.F32)
                    lm_pg = mx.where(veto_pg & is_tc_pg, mx.array(-12.0, dtype=E.F32), lm_pg)
                wire_cut_pg = 200032 if big_special_seed else 200027
                return mx.where(mx.arange(lp_exp.shape[0]) >= wire_cut_pg, lp_top_exp, lm_pg)
            if self._use_dual_gate():
                w_dyn = self._dual_gate.predict_w_1d(
                    lp_seed,
                    lp_exp,
                    self._gate_logit_prior(),
                    floor_w=self._gate_floor_w(),
                    ceil_w=self._gate_ceil_w(),
                    conf_floor_w=self._gate_conf_floor_w(),
                )
            else:
                w_dyn = mx.array(self.active_seed_weight(), dtype=E.F32)
            if big_special_seed and self._clean_gate_enabled():
                wire_cut_clean = 200032
                w_eff_c = self._clean_gate_eff_w(
                    w_dyn,
                    lp_seed,
                    mx.array(bool(in_call or in_grep_now)),
                    self.ban[200021],
                    self.ban[200028],
                )
                lm_clean = mx.logaddexp(mx.log(w_eff_c) + lp_seed, mx.log(1.0 - w_eff_c) + lp_exp)
                if not (in_call or in_grep_now):
                    is_tc_c = mx.arange(lp_exp.shape[0]) == 200021
                    cons_c = (lp_seed[200021] >= mx.array(-2.6, dtype=E.F32)) & ((lp_exp[200021] + self.ban[200021]) > mx.array(-0.15, dtype=E.F32))
                    tc_c_val = mx.logaddexp(mx.log(mx.array(0.40, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.60, dtype=E.F32)) + lp_exp[200021])
                    lm_clean = mx.where(cons_c & is_tc_c, tc_c_val, lm_clean)
                    veto_c = (lp_seed[200021] < mx.array(-2.8, dtype=E.F32)) & (~((lp_exp[200021] + self.ban[200021]) > mx.array(-0.02, dtype=E.F32)))
                    lm_clean = mx.where(veto_c & is_tc_c, mx.array(-12.0, dtype=E.F32), lm_clean)
                return mx.concatenate([lm_clean[:wire_cut_clean], lp_exp[wire_cut_clean:]], axis=0)
            if big_pi_seed and (in_call or in_grep_now):
                top_is_lw = (self.members[1] if len(self.members) > 1 else "") == "pi81m-v2r11-liveweb-grounding"
                t_fl = (0.95 if top_is_lw else 0.85) if self.seed_size in ("800m", "4b") else 0.72
                w_dyn = mx.maximum(w_dyn, mx.array(t_fl, dtype=E.F32))
            elif big_special_seed:
                t_fl = 0.85 if self.seed_size in ("800m", "4b") else 0.72
                seed_grep = lp_seed[200028] > mx.array(-2.2, dtype=E.F32)
                w_dyn = mx.where(seed_grep, mx.maximum(w_dyn, mx.array(t_fl, dtype=E.F32)), w_dyn)
            lm_mix = mx.logaddexp(mx.log(w_dyn) + lp_seed, mx.log(1.0 - w_dyn) + lp_exp)
            top_exp_name = self.members[1] if len(self.members) > 1 else ""
            is_math_tool_anchor = (top_exp_name == "pi81m-v2r11-human-chat-math") and (not big_special_seed)
            if is_math_tool_anchor:
                anchor_trig_tc = (lp_seed[200021] <= mx.array(-2.5, dtype=E.F32)) & (
                    (lp_top_exp[200021] + self.ban[200021]) > mx.array(-0.02, dtype=E.F32)
                )
                if in_call and self._anchor_in_tool:
                    w_anc = mx.array(0.04, dtype=E.F32)
                    return mx.logaddexp(mx.log(w_anc) + lp_seed, mx.log(1.0 - w_anc) + lp_top_exp)
                if not (in_call or in_grep_now):
                    lm_mix = mx.where(anchor_trig_tc, lp_top_exp, lm_mix)
            if big_pi_seed and not (in_call or in_grep_now):
                is_tc = mx.arange(lp_exp.shape[0]) == 200021
                top_tool_grounded_m = mx.array(False)
                if big_special_seed:
                    is_grounded_top_m = (self._is_after_tool_result() == 0) and (
                        top_exp_name == "pi81m-v2r11-liveweb-grounding"
                    )
                    if is_grounded_top_m:
                        h_seed_m = -mx.sum(mx.exp(lp_seed) * lp_seed)
                        top_exp_lp_tc_m = lp_top_exp[200021] + self.ban[200021]
                        top_tool_grounded_m = (top_exp_lp_tc_m > mx.array(-0.80, dtype=E.F32)) & (
                            (lp_seed[200021] >= mx.array(-4.8, dtype=E.F32)) | (h_seed_m > mx.array(1.30, dtype=E.F32))
                        )
                    tool_consensus = (lp_seed[200021] >= mx.array(-3.0, dtype=E.F32)) & (
                        (lp_exp[200021] + self.ban[200021]) > mx.array(-0.15, dtype=E.F32)
                    )
                    w_tc = mx.array(0.40, dtype=E.F32)
                    lm_tc = mx.logaddexp(mx.log(w_tc) + lp_seed, mx.log(1.0 - w_tc) + lp_exp)
                    lm_tc_top = mx.logaddexp(mx.log(mx.array(0.18, dtype=E.F32)) + lp_seed, mx.log(mx.array(0.82, dtype=E.F32)) + lp_top_exp)
                    lm_mix = mx.where(tool_consensus & is_tc, lm_tc, lm_mix)
                    lm_mix = mx.where(top_tool_grounded_m & is_tc, lm_tc_top, lm_mix)
                veto_tc = (lp_seed[200021] < mx.array(-3.0 if big_special_seed else -3.5, dtype=E.F32)) & (~top_tool_grounded_m)
                if is_math_tool_anchor:
                    veto_tc = veto_tc & (~((lp_top_exp[200021] + self.ban[200021]) > mx.array(-0.02, dtype=E.F32)))
                lm_mix = mx.where(veto_tc & is_tc, mx.array(-12.0, dtype=E.F32), lm_mix)
            wire_cut = (200032 if big_special_seed else (200027 if big_pi_seed else (200021 if pi_trained else 200019)))
            wire_mask = mx.arange(lp_exp.shape[0]) >= wire_cut
            lm_mix = mx.where(wire_mask, lp_exp, lm_mix)
            trig_grep = ((lp_exp[200028] + self.ban[200028]) > mx.array(-0.798508, dtype=E.F32)) | (
                (lp_top_exp[200028] + self.ban[200028]) > mx.array(-0.510826, dtype=E.F32)
            )
            if big_pi_seed:
                return mx.where(trig_grep, mx.where(lp_top_exp[200028] > lp_exp[200028], lp_top_exp, lp_exp), lm_mix)
            trig_tool = (lp_exp[200021] + self.ban[200021]) > mx.array(-0.223144, dtype=E.F32)
            return mx.where(trig_tool | trig_grep, lp_exp, lm_mix)

        def _exp_align_tensors(self) -> tuple[mx.array, mx.array]:
            """Return `(scale, bias)` tensors for diagonal expert alignment so panel switches never recompile."""
            slots = self._exp_align_slots
            if slots is None:
                return self._align_ones, self._align_zeros
            return slots["scale"], slots["bias"]

        def _pack_sparse_cache_16(self, tokens_seq: Sequence[int]) -> tuple[mx.array, mx.array]:
            """Pad `self.sparse_cache(tokens_seq)` into fixed `(int32[16], float32[16])` arrays for compiled `first_dual`."""
            if self.sparse_cache is None:
                return self._sc_zero_ids, self._sc_zero_delta
            c_ids, c_delta, c_gamma = self.sparse_cache(tokens_seq)
            if c_ids is None or c_delta is None or float(c_gamma) == 0.0:
                return self._sc_zero_ids, self._sc_zero_delta
            ids_np = np.asarray(c_ids, dtype=np.int32).reshape(-1)
            if ids_np.size == 0:
                return self._sc_zero_ids, self._sc_zero_delta
            delta_np = np.asarray(c_delta, dtype=np.float32).reshape(-1) * np.float32(c_gamma)
            valid = (ids_np >= 0) & (ids_np < int(self.V))
            ids_np = ids_np[valid][:16]
            delta_np = delta_np[valid][:16]
            if ids_np.size == 0:
                return self._sc_zero_ids, self._sc_zero_delta
            out_ids = np.zeros(16, dtype=np.int32)
            out_delta = np.zeros(16, dtype=np.float32)
            out_ids[: ids_np.size] = ids_np
            out_delta[: delta_np.size] = delta_np
            return mx.array(out_ids, dtype=mx.int32), mx.array(out_delta, dtype=E.F32)

        def _panel_tensors(self, after_tool_res: int, is_recipe: bool) -> tuple[mx.array, mx.array]:
            """Pack all per-panel routing/gating scalars into `(panel_f: float32[19], panel_i: int32[2])`
            so expert switches never change the `mx.compile` signature."""
            w_s = float(np.clip(self.active_seed_weight(), 1e-6, 1.0 - 1e-6))
            use_gate = self._use_dual_gate()
            top_exp = self.members[1] if len(self.members) > 1 else ""
            if use_gate:
                gate_fl = self._gate_floor_w(after_tool_res=after_tool_res, is_recipe=is_recipe)
                gate_cfl = self._gate_conf_floor_w(after_tool_res=after_tool_res, is_recipe=is_recipe)
                gate_cl = self._gate_ceil_w()
                gate_lp = self._gate_logit_prior(after_tool_res=after_tool_res, is_recipe=is_recipe)
            else:
                gate_lp = gate_fl = gate_cfl = gate_cl = 0.0

            pi_trained = bool((self._big_meta or {}).get("pi_post_trained", False))
            special_trained = _has_trained_special_rows(self._big_meta)
            legacy_seed = bool((self._big_meta or {}).get("remote_legacy", False))
            big_pi_seed = pi_trained and ((self.seed_size in ("400m", "800m", "4b")) or (self._is_v10_clean_seed() and self.seed_size == "80m"))
            big_special_seed = big_pi_seed and special_trained and not legacy_seed

            exp_only = list(self.members[1:])
            math_slot = exp_only.index("pi81m-v2r11-human-chat-math") if "pi81m-v2r11-human-chat-math" in exp_only else -1
            recall_slot = exp_only.index("pi81m-v2r11-memgpt-persona-recall") if "pi81m-v2r11-memgpt-persona-recall" in exp_only else -1
            is_math_tool_anchor = (math_slot >= 0) and (not big_special_seed)
            is_grounded_top = (after_tool_res == 0) and bool(exp_only) and (exp_only[0] == "pi81m-v2r11-liveweb-grounding")
            grep_banned = self.grep_banned() if hasattr(self, "grep_banned") else False
            use_top_v2r11 = (after_tool_res == 0) and (not grep_banned) and bool(exp_only) and (
                exp_only[0] == "pi81m-v2r11-memgpt-persona-recall"
                or (exp_only[0] == "pi81m-v2r11-human-chat-math" and is_recipe)
            )
            use_math_poe = (math_slot >= 0) and bool(exp_only) and (exp_only[0] != "pi81m-v2r11-liveweb-grounding")
            tool_floor_c = (0.85 if self.seed_size in ("800m", "4b") else 0.72) if big_special_seed else (0.78 if self.seed_size in ("800m", "4b") else 0.65)
            eff_tool_fl = (0.95 if (is_grounded_top and self.seed_size in ("800m", "4b")) else tool_floor_c)
            high_seed_post_tool = (grep_banned and self.seed_size in ("400m", "800m", "4b")) or (after_tool_res == 1 and self.seed_size in ("800m", "4b"))
            rec_seed_thr = (-0.02 if recall_slot == 0 else -0.50) if big_special_seed else -0.08
            rec_exp_thr = -3.0 if recall_slot == 0 else -4.0
            rec_grep_thr = -1.80 if recall_slot == 0 else -0.85
            eff_veto = (-6.5 if after_tool_res == 2 else (-3.5 if after_tool_res == 1 else -2.6)) if big_special_seed else -1.8
            exp_cons_thr = -0.35 if after_tool_res == 2 else -0.15
            w_cons = 0.20 if after_tool_res == 2 else (0.35 if after_tool_res == 1 else 0.40)

            pf = np.array(
                [
                    gate_lp,
                    gate_fl,
                    gate_cfl,
                    gate_cl,
                    w_s,
                    math.log(w_s),
                    math.log(1.0 - w_s),
                    1.0 if is_grounded_top else 0.0,
                    1.0 if use_top_v2r11 else 0.0,
                    1.0 if use_math_poe else 0.0,
                    1.0 if recall_slot >= 0 else 0.0,
                    1.0 if recall_slot == 0 else 0.0,
                    1.0 if recall_slot > 0 else 0.0,
                    1.0 if is_math_tool_anchor else 0.0,
                    eff_tool_fl,
                    1.0 if high_seed_post_tool else 0.0,
                    rec_seed_thr,
                    rec_exp_thr,
                    rec_grep_thr,
                    eff_veto,
                    exp_cons_thr,
                    w_cons,
                ],
                dtype=np.float32,
            )
            math_idx = math_slot if math_slot > 0 else 0
            rec_idx = recall_slot if recall_slot > 0 else 0
            pi = np.array([math_idx, rec_idx], dtype=np.int32)
            return mx.array(pf, dtype=E.F32), mx.array(pi, dtype=mx.int32)

        def _dual_fn(
            self,
            name: str,
            in_grep: bool = False,
            post_grep_hit: bool = False,
            anchor_tool: bool = False,
            after_tool_res: int = 0,
            is_recipe: bool = False,
            with_sparse_cache: bool = False,
        ):
            """Compiled 2-head heterogeneous `advance`, `first`, and `step` functions.
            All per-panel values (alignment scale/bias, gate priors/bounds, expert slot indices, and padded sparse_cache
            tensors) are passed as explicit array arguments so expert switches never trigger `mx.compile` recompilations."""
            s = self.sampler
            bst = self._big_stack
            est = self._exp_stack
            k_exp = 0 if est is None else est["k"]
            use_gate = self._use_dual_gate()
            pi_trained = bool((self._big_meta or {}).get("pi_post_trained", False))
            special_trained = _has_trained_special_rows(self._big_meta)
            legacy_seed = bool((self._big_meta or {}).get("remote_legacy", False))
            big_pi_seed = pi_trained and ((self.seed_size in ("400m", "800m", "4b")) or (self._is_v10_clean_seed() and self.seed_size == "80m"))
            big_special_seed = big_pi_seed and special_trained and not legacy_seed
            clean_v7_gate = big_special_seed and self._clean_gate_enabled()
            has_nondiag_align = bool(
                self._exp_align_slots is not None
                and any(k in self._exp_align_slots for k in ("U", "V", "W"))
            )
            align_cache_key = id(self._exp_align_slots) if has_nondiag_align else None
            sig = (
                "dual_v2",
                name,
                in_grep,
                post_grep_hit,
                anchor_tool,
                clean_v7_gate,
                with_sparse_cache,
                use_gate,
                pi_trained,
                special_trained,
                big_pi_seed,
                big_special_seed,
                self.seed_size,
                bst["L"],
                bst["bits"],
                k_exp,
                0 if est is None else est["bits"],
                self.weights,
                s.temperature,
                s.min_p,
                s.top_k,
                s.repetition_penalty,
                getattr(s, "frequency_penalty", 0.0),
                getattr(s, "presence_penalty", 0.0),
                id(self.combiner),
                align_cache_key,
                id(self._big_head),
                id(self._dual_gate),
                getattr(self, "fused", False),
                getattr(s, "call_greedy", False),
            )
            if sig in self._dual_fns:
                return self._dual_fns[sig]

            Lb, bits_b, nlin_b = bst["L"], bst["bits"], bst["n_lin"]
            nwb = len(bst["flat"])
            nsb = 2 * Lb
            big_head = self._big_head
            big_d = self._big_d
            fn_step = E.body_step_fused if getattr(self, "fused", False) else E.body_step

            if k_exp == 0:
                def advance_only_big(tok, *a):
                    layers_b, norm_fb = E.layers_of(a[:nwb], Lb, bits_b, nlin_b)
                    sb = a[nwb : nwb + nsb]
                    if special_trained:
                        tok_b = mx.where(tok >= 200032, mx.array(198, dtype=mx.int32), tok)
                    elif pi_trained:
                        tok_b = mx.where(tok >= 200027, mx.array(198, dtype=mx.int32), tok)
                    else:
                        tok_b = mx.where((tok >= 200027) | ((tok >= 200019) & (tok <= 200024)), mx.array(198, dtype=mx.int32), tok)
                    xb = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]
                    hb, new_b = fn_step(layers_b, norm_fb, xb, [(sb[2 * i], sb[2 * i + 1]) for i in range(Lb)])
                    return (hb, *[t for pair in new_b for t in pair])

                def first_only_big(hb, c_ids_16, c_delta_16, ban_v, key, recent):
                    lg = _logits_with_head(big_head, hb.astype(self.dt))[0]
                    if with_sparse_cache:
                        lg = lg.at[c_ids_16].add(c_delta_16)
                    lm = lg - mx.logsumexp(lg, axis=-1)
                    return self._pick(lm, key, recent, ban_vec=ban_v)

                def step_only_big(tok, c_ids_16, c_delta_16, ban_v, key, recent, *a):
                    out = advance_only_big(tok, *a)
                    tok2, key2, recent2 = first_only_big(out[0], c_ids_16, c_delta_16, ban_v, key, recent)
                    return (tok2, key2, recent2, *out)

                fn = mx.compile({"advance": advance_only_big, "first": first_only_big, "step": step_only_big}[name])
                self._dual_fns[sig] = fn
                return fn

            Le, bits_e, nlin_e = est["L"], est["bits"], est["n_lin"]
            nwe = len(est["flat"])
            nse = 2 * Le
            nondiag_align_slots = self._exp_align_slots if has_nondiag_align else None
            dual_gate = self._dual_gate if use_gate else None

            call_greedy_on = bool(getattr(s, "call_greedy", False))
            wire_cut_c = 200032 if big_special_seed else (200027 if big_pi_seed else (200021 if pi_trained else 200019))
            tool_floor_c = (0.85 if self.seed_size in ("800m", "4b") else 0.72) if big_special_seed else (0.78 if self.seed_size in ("800m", "4b") else 0.65)

            def _set_tok_200021(vec, cond, new_val):
                delta_v = mx.where(cond, new_val - vec[200021], mx.array(0.0, dtype=E.F32))
                return vec.at[200021].add(delta_v)

            def advance_dual(tok, *a):
                bw = a[:nwb]
                bs = a[nwb : nwb + nsb]
                ew = a[nwb + nsb : nwb + nsb + nwe]
                es = a[nwb + nsb + nwe : nwb + nsb + nwe + nse]

                layers_b, norm_fb = E.layers_of(bw, Lb, bits_b, nlin_b)
                if special_trained:
                    tok_b = mx.where(tok >= 200032, mx.array(198, dtype=mx.int32), tok)
                elif pi_trained:
                    tok_b = mx.where(tok >= 200027, mx.array(198, dtype=mx.int32), tok)
                else:
                    tok_b = mx.where((tok >= 200027) | ((tok >= 200019) & (tok <= 200024)), mx.array(198, dtype=mx.int32), tok)
                xb = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]
                hb, new_b = fn_step(layers_b, norm_fb, xb, [(bs[2 * i], bs[2 * i + 1]) for i in range(Lb)])

                layers_e, norm_fe = E.layers_of(ew, Le, bits_e, nlin_e)
                xe = mx.broadcast_to(self.embed(tok)[None], (k_exp, self.d))
                he, new_e = fn_step(layers_e, norm_fe, xe, [(es[2 * i], es[2 * i + 1]) for i in range(Le)])
                return (
                    hb,
                    *[t for pair in new_b for t in pair],
                    he,
                    *[t for pair in new_e for t in pair],
                )

            def first_dual(hb, he, exp_logw, align_scale, align_bias, panel_f, panel_i, c_ids_16, c_delta_16, ban_v, key, recent):
                ban_200021 = ban_v[200021]
                ban_200028 = ban_v[200028]
                align_arg = nondiag_align_slots if has_nondiag_align else {"scale": align_scale, "bias": align_bias}
                h_exp_mix, _ = fuse_experts_only_mx(self.combiner, self.weights, he, align_arg, exp_logw)

                # Unpack panel scalars (constant-shape tensor args -> zero recompilation across expert switches!)
                gate_lp = panel_f[0]
                gate_fl = panel_f[1]
                gate_cfl = panel_f[2]
                gate_cl = panel_f[3]
                w_s_t = panel_f[4]
                lw_seed_t = panel_f[5]
                lw_exp_t = panel_f[6]
                is_grounded_top = panel_f[7] > 0.5
                use_top_v2r11 = panel_f[8] > 0.5
                use_math_poe = panel_f[9] > 0.5
                has_recall = panel_f[10] > 0.5
                recall_gt_zero = panel_f[12] > 0.5
                is_math_tool_anchor = panel_f[13] > 0.5
                eff_tool_fl = panel_f[14]
                high_seed_post_tool = panel_f[15] > 0.5
                rec_seed_thr = panel_f[16]
                rec_exp_thr = panel_f[17]
                rec_grep_thr = panel_f[18]
                eff_veto_t = panel_f[19]
                exp_cons_thr_t = panel_f[20]
                w_cons_t = panel_f[21]
                math_idx = panel_i[0]
                rec_idx = panel_i[1]

                # SINGLE batched 81M head matmul (reads the 218 MB matrix ONCE instead of 2-4x!)
                if clean_v7_gate and (not in_grep) and (not post_grep_hit) and (not with_sparse_cache):
                    lg_exp = self.logits(h_exp_mix[None].astype(self.dt))[0]
                    lp_exp = lg_exp - mx.logsumexp(lg_exp, axis=-1)
                    lp_top_exp = lp_exp
                    lp_math_exp = lp_exp
                    lp_rec_exp = lp_exp
                else:
                    if with_sparse_cache:
                        # Sparse cache path only needs [h_exp_mix, he[0]] (matches _mix_dual exactly)
                        h_batch = mx.stack([h_exp_mix, he[0]], axis=0).astype(self.dt)
                        lg_all = self.logits(h_batch)
                        lg_all = lg_all.at[:, c_ids_16].add(c_delta_16[None, :])
                        lp_all = lg_all - mx.logsumexp(lg_all, axis=-1, keepdims=True)
                        lp_exp = lp_all[0]
                        lp_top_exp = lp_all[1]
                        lp_math_exp = lp_top_exp
                        lp_rec_exp = lp_top_exp
                    elif big_special_seed:
                        # For 800m v7 GRPO seed (`big_special_seed=True`), `lp_math_exp` is unused (`is_math_tool_anchor=False`),
                        # saving an entire 200,064-element head row + logsumexp on every single token!
                        h_batch = mx.stack([h_exp_mix, he[0], he[rec_idx]], axis=0).astype(self.dt)
                        lg_all = self.logits(h_batch)
                        lp_all = lg_all - mx.logsumexp(lg_all, axis=-1, keepdims=True)
                        lp_exp = lp_all[0]
                        lp_top_exp = lp_all[1]
                        lp_math_exp = lp_top_exp
                        lp_rec_exp = lp_all[2]
                    else:
                        h_batch = mx.stack([h_exp_mix, he[0], he[math_idx], he[rec_idx]], axis=0).astype(self.dt)
                        lg_all = self.logits(h_batch)
                        lp_all = lg_all - mx.logsumexp(lg_all, axis=-1, keepdims=True)
                        lp_exp = lp_all[0]
                        lp_top_exp = lp_all[1]
                        lp_math_exp = lp_all[2]
                        lp_rec_exp = lp_all[3]

                if in_grep and (not with_sparse_cache or not big_special_seed):
                    return self._pick(lp_exp if with_sparse_cache else lp_top_exp, key, recent, ban_vec=ban_v)

                lg_seed = _logits_with_head(big_head, hb.astype(self.dt))[0]
                if with_sparse_cache:
                    lg_seed = lg_seed.at[c_ids_16].add(c_delta_16)
                lp_seed = lg_seed - mx.logsumexp(lg_seed, axis=-1)
                in_tool = (recent[0] > 0) if call_greedy_on else mx.array(False)
                in_structured = in_tool | (mx.array(True) if in_grep else mx.array(False))

                if post_grep_hit:
                    w_pg = mx.array(0.18, dtype=E.F32)
                    lm_pg = mx.logaddexp(mx.log(w_pg) + lp_seed, mx.log(1.0 - w_pg) + lp_top_exp)
                    if big_pi_seed:
                        veto_pg = (~in_structured) & (lp_seed[200021] < mx.array(-1.9 if big_special_seed else (-3.5 if with_sparse_cache else -1.8), dtype=E.F32))
                        if not with_sparse_cache:
                            veto_pg = veto_pg | (has_recall & (~in_structured) & (lp_rec_exp[200021] < mx.array(-4.0, dtype=E.F32)) & (lp_seed[200021] < mx.array(-0.5, dtype=E.F32)))
                        lm_pg = _set_tok_200021(lm_pg, veto_pg, mx.array(-12.0, dtype=E.F32))
                    lm_pg = mx.concatenate([lm_pg[:wire_cut_c], lp_top_exp[wire_cut_c:]], axis=0)
                    return self._pick(lm_pg, key, recent, ban_vec=ban_v)

                if with_sparse_cache:
                    # Compiled exact equivalent of _mix_dual (preserves 8-decimal float & enumeration copy-cache parity!)
                    if dual_gate is not None:
                        w_dyn, h_s, _h_e = dual_gate.predict_w_and_ent_1d(
                            lp_seed, lp_exp, gate_lp, floor_w=gate_fl, ceil_w=gate_cl, conf_floor_w=gate_cfl
                        )
                    else:
                        w_dyn = w_s_t
                        h_s = -mx.sum(mx.exp(lp_seed) * lp_seed)
                    if clean_v7_gate:
                        w_eff_sc = self._clean_gate_eff_w(w_dyn, lp_seed, in_structured, ban_200021, ban_200028)
                        lm_clean_sc = mx.logaddexp(mx.log(w_eff_sc) + lp_seed, mx.log(1.0 - w_eff_sc) + lp_exp)
                        cons_sc = (~in_structured) & (lp_seed[200021] >= mx.array(-2.6, dtype=E.F32)) & ((lp_exp[200021] + ban_200021) > mx.array(-0.15, dtype=E.F32))
                        tc_sc_val = mx.logaddexp(mx.log(mx.array(0.40, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.60, dtype=E.F32)) + lp_exp[200021])
                        lm_clean_sc = _set_tok_200021(lm_clean_sc, cons_sc, tc_sc_val)
                        veto_sc = (~in_structured) & (lp_seed[200021] < mx.array(-2.8, dtype=E.F32)) & (~((lp_exp[200021] + ban_200021) > mx.array(-0.02, dtype=E.F32)))
                        lm_clean_sc = _set_tok_200021(lm_clean_sc, veto_sc, mx.array(-12.0, dtype=E.F32))
                        lm_clean_sc = mx.concatenate([lm_clean_sc[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                        return self._pick(lm_clean_sc, key, recent, ban_vec=ban_v)
                    if big_pi_seed:
                        t_fl_sc = mx.where(is_grounded_top & (mx.array(self.seed_size in ("800m", "4b"))), mx.array(0.95, dtype=E.F32), mx.array(0.85 if self.seed_size in ("800m", "4b") else 0.72, dtype=E.F32))
                        w_dyn_in = mx.maximum(w_dyn, t_fl_sc)
                        if big_special_seed:
                            seed_grep_sc = lp_seed[200028] > mx.array(-2.2, dtype=E.F32)
                            w_dyn_out = mx.where(seed_grep_sc, mx.maximum(w_dyn, mx.array(0.85 if self.seed_size in ("800m", "4b") else 0.72, dtype=E.F32)), w_dyn)
                        else:
                            w_dyn_out = w_dyn
                        w_dyn = mx.where(in_structured, w_dyn_in, w_dyn_out)
                    lm_mix = mx.logaddexp(mx.log(w_dyn) + lp_seed, mx.log(1.0 - w_dyn) + lp_exp)
                    if big_pi_seed:
                        top_tool_grounded_m = is_grounded_top & (~in_structured) & ((lp_top_exp[200021] + ban_200021) > mx.array(-0.80, dtype=E.F32)) & (
                            (lp_seed[200021] >= mx.array(-4.8, dtype=E.F32)) | (h_s > mx.array(1.30, dtype=E.F32))
                        ) if big_special_seed else mx.array(False)
                        if big_special_seed:
                            tool_consensus_m = (~in_structured) & (lp_seed[200021] >= mx.array(-3.0, dtype=E.F32)) & (
                                (lp_exp[200021] + ban_200021) > mx.array(-0.15, dtype=E.F32)
                            )
                            tc_val = mx.logaddexp(mx.log(mx.array(0.40, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.60, dtype=E.F32)) + lp_exp[200021])
                            tc_top_val = mx.logaddexp(mx.log(mx.array(0.18, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.82, dtype=E.F32)) + lp_top_exp[200021])
                            lm_mix = _set_tok_200021(lm_mix, tool_consensus_m, tc_val)
                            lm_mix = _set_tok_200021(lm_mix, top_tool_grounded_m, tc_top_val)
                        veto_tc = (~in_structured) & (lp_seed[200021] < mx.array(-3.0 if big_special_seed else -3.5, dtype=E.F32)) & (~top_tool_grounded_m)
                        lm_mix = _set_tok_200021(lm_mix, veto_tc, mx.array(-12.0, dtype=E.F32))
                    lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                    trig_grep = ((lp_exp[200028] + ban_200028) > mx.array(-0.798508, dtype=E.F32)) | (
                        (lp_top_exp[200028] + ban_200028) > mx.array(-0.510826, dtype=E.F32)
                    )
                    if big_pi_seed:
                        lm = mx.where(trig_grep, mx.where(lp_top_exp[200028] > lp_exp[200028], lp_top_exp, lp_exp), lm_mix)
                        return self._pick(lm, key, recent, ban_vec=ban_v)
                    trig_tool = (lp_exp[200021] + ban_200021) > mx.array(-0.223144, dtype=E.F32)
                    lm = mx.where(in_tool | trig_tool | trig_grep, lp_exp, lm_mix)
                    return self._pick(lm, key, recent, ban_vec=ban_v)

                if big_pi_seed:
                    if dual_gate is not None:
                        w_base, h_s, h_e = dual_gate.predict_w_and_ent_1d(
                            lp_seed, lp_exp, gate_lp, floor_w=gate_fl, ceil_w=gate_cl, conf_floor_w=gate_cfl
                        )
                    else:
                        w_base = w_s_t
                        h_s = -mx.sum(mx.exp(lp_seed) * lp_seed)
                        h_e = -mx.sum(mx.exp(lp_exp) * lp_exp)
                    if clean_v7_gate:
                        w_eff_b = self._clean_gate_eff_w(w_base, lp_seed, in_structured, ban_200021, ban_200028)
                        lm_mix = mx.logaddexp(mx.log(w_eff_b) + lp_seed, mx.log(1.0 - w_eff_b) + lp_exp)
                        cons_b = (~in_structured) & (lp_seed[200021] >= mx.array(-2.6, dtype=E.F32)) & ((lp_exp[200021] + ban_200021) > mx.array(-0.15, dtype=E.F32))
                        tc_b_val = mx.logaddexp(mx.log(mx.array(0.40, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.60, dtype=E.F32)) + lp_exp[200021])
                        lm_mix = _set_tok_200021(lm_mix, cons_b, tc_b_val)
                        veto_b = (~in_structured) & (lp_seed[200021] < mx.array(-2.8, dtype=E.F32)) & (~((lp_exp[200021] + ban_200021) > mx.array(-0.02, dtype=E.F32)))
                        lm_mix = _set_tok_200021(lm_mix, veto_b, mx.array(-12.0, dtype=E.F32))
                        lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                        return self._pick(lm_mix, key, recent, ban_vec=ban_v)
                    if anchor_tool and not big_special_seed:
                        w_anc = mx.array(0.04, dtype=E.F32)
                        lm_anc = mx.logaddexp(mx.log(w_anc) + lp_seed, mx.log(1.0 - w_anc) + lp_math_exp)
                        w_eff = mx.where(in_structured, mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32)), w_base)
                        lm_reg = mx.logaddexp(mx.log(w_eff) + lp_seed, mx.log(1.0 - w_eff) + lp_exp)
                        lm_mix = mx.where(in_tool, lm_anc, lm_reg)
                    else:
                        if big_special_seed:
                            seed_grep = (~in_structured) & (lp_seed[200028] > mx.array(-2.2, dtype=E.F32))
                            tool_consensus = (~in_structured) & (lp_seed[200021] >= eff_veto_t) & (
                                (lp_exp[200021] + ban_200021) > exp_cons_thr_t
                            )
                            top_exp_lp_tc = lp_top_exp[200021] + ban_200021
                            top_tool_grounded = is_grounded_top & (~in_structured) & (top_exp_lp_tc > mx.array(-0.80, dtype=E.F32)) & (
                                (lp_seed[200021] >= mx.array(-4.8, dtype=E.F32)) | (h_s > mx.array(1.30, dtype=E.F32))
                            )
                            w_base_eff = mx.where(high_seed_post_tool, mx.maximum(w_base, mx.array(0.88, dtype=E.F32)), w_base)
                            w_eff_scalar = mx.where(in_structured | seed_grep, mx.maximum(w_base_eff, eff_tool_fl), w_base_eff)
                            lp_prose_exp = mx.where(use_top_v2r11, lp_top_exp, lp_exp)
                            lp_lin_exp = mx.where(in_structured, lp_exp, lp_prose_exp)
                            lm_lin = mx.logaddexp(mx.log(w_eff_scalar) + lp_seed, mx.log(1.0 - w_eff_scalar) + lp_lin_exp)
                            # Point updates on token 200021 (zero 200k-element boolean masks!)
                            tc_cons_val = mx.logaddexp(mx.log(w_cons_t) + lp_seed[200021], mx.log(1.0 - w_cons_t) + lp_lin_exp[200021])
                            lm_lin = _set_tok_200021(lm_lin, tool_consensus, tc_cons_val)
                            tc_top_val = mx.logaddexp(
                                mx.log(mx.array(0.12, dtype=E.F32)) + lp_seed[200021],
                                mx.log(mx.array(0.88, dtype=E.F32)) + lp_top_exp[200021],
                            )
                            lm_lin = _set_tok_200021(lm_lin, (~in_structured) & top_tool_grounded, tc_top_val)
                            # Math PoE (reuses h_s, h_e already computed in dual_gate!)
                            w_poe = mx.clip((h_e + mx.array(0.06, dtype=E.F32)) / (h_s + h_e + mx.array(0.12, dtype=E.F32)), 0.46, 0.56)
                            lg_poe = w_poe * lp_seed + (1.0 - w_poe) * lp_exp
                            lm_poe = lg_poe - mx.logsumexp(lg_poe, axis=-1)
                            lm_mix = mx.where(use_math_poe & in_tool, lm_poe, lm_lin)
                        else:
                            top_tool_grounded = mx.array(False)
                            w_eff_s = mx.where(in_structured, mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32)), w_base)
                            lm_lin = mx.logaddexp(mx.log(w_eff_s) + lp_seed, mx.log(1.0 - w_eff_s) + lp_exp)
                            w_eff_tc = mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32))
                            tc_lin_val = mx.logaddexp(mx.log(w_eff_tc) + lp_seed[200021], mx.log(1.0 - w_eff_tc) + lp_exp[200021])
                            lm_lin = _set_tok_200021(lm_lin, ~in_structured, tc_lin_val)
                            poe_fl = 0.58 if self.seed_size in ("800m", "4b") else 0.50
                            w_poe = mx.clip((h_e + mx.array(0.06, dtype=E.F32)) / (h_s + h_e + mx.array(0.10, dtype=E.F32)), poe_fl, 0.95)
                            lg_poe = w_poe * lp_seed + (1.0 - w_poe) * lp_exp
                            lm_poe = lg_poe - mx.logsumexp(lg_poe, axis=-1)
                            lm_mix = mx.where(in_tool, lm_poe, lm_lin)
                        veto_tool = (~in_structured) & (lp_seed[200021] < eff_veto_t) & (~top_tool_grounded)
                        rec_veto_cond = (
                            has_recall
                            & (~in_structured)
                            & (lp_rec_exp[200021] < rec_exp_thr)
                            & (lp_seed[200021] < rec_seed_thr)
                            & ((~recall_gt_zero) | (~top_tool_grounded))
                        )
                        veto_tool = veto_tool | rec_veto_cond
                        anchor_trig_tc = is_math_tool_anchor & (~in_structured) & (lp_seed[200021] <= mx.array(-2.5, dtype=E.F32)) & (
                            (lp_math_exp[200021] + ban_200021) > mx.array(-0.02, dtype=E.F32)
                        )
                        veto_tool = veto_tool & (~anchor_trig_tc)
                        lm_mix = _set_tok_200021(lm_mix, veto_tool, mx.array(-12.0, dtype=E.F32))
                        lm_mix = mx.where(anchor_trig_tc, lp_math_exp, lm_mix)
                    lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                    trig_grep = (
                        ((lp_exp[200028] + ban_200028) > mx.array(-1.05, dtype=E.F32))
                        | ((lp_top_exp[200028] + ban_200028) > mx.array(-0.75, dtype=E.F32))
                        | ((lp_rec_exp[200028] + ban_200028) > rec_grep_thr)
                    )
                    lp_best_grep = mx.where(lp_rec_exp[200028] > lp_top_exp[200028], lp_rec_exp, lp_top_exp)
                    lp_grep_src = mx.where(lp_best_grep[200028] > lp_exp[200028], lp_best_grep, lp_exp)
                    lm = mx.where(trig_grep, lp_grep_src, lm_mix)
                    return self._pick(lm, key, recent, ban_vec=ban_v)

                if dual_gate is not None:
                    w_dyn = dual_gate.predict_w_1d(lp_seed, lp_exp, gate_lp, floor_w=gate_fl, ceil_w=gate_cl, conf_floor_w=gate_cfl)
                    lm_mix = mx.logaddexp(mx.log(w_dyn) + lp_seed, mx.log(1.0 - w_dyn) + lp_exp)
                else:
                    lm_mix = mx.logaddexp(lw_seed_t + lp_seed, lw_exp_t + lp_exp)
                lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                trig_grep = (lp_exp[200028] + ban_200028) > mx.array(-0.798508, dtype=E.F32)
                trig_tool = (lp_exp[200021] + ban_200021) > mx.array(-0.223144, dtype=E.F32)
                lm = mx.where(in_tool | trig_tool | trig_grep, lp_exp, lm_mix)
                return self._pick(lm, key, recent, ban_vec=ban_v)

            def step_dual(tok, exp_logw, align_scale, align_bias, panel_f, panel_i, c_ids_16, c_delta_16, ban_v, key, recent, *a):
                out = advance_dual(tok, *a)
                hb2 = out[0]
                he2 = out[1 + nsb]
                tok2, key2, recent2 = first_dual(hb2, he2, exp_logw, align_scale, align_bias, panel_f, panel_i, c_ids_16, c_delta_16, ban_v, key, recent)
                return (tok2, key2, recent2, *out)

            fn = mx.compile({"advance": advance_dual, "first": first_dual, "step": step_dual}[name])
            self._dual_fns[sig] = fn
            return fn

        def _flat_dual_args(self) -> list:
            args = [*self._big_stack["flat"], *[t for pair in self._big_states for t in pair]]
            if self._exp_stack is not None and self._exp_states is not None:
                args.extend(self._exp_stack["flat"])
                args.extend(t for pair in self._exp_states for t in pair)
            return args

        # ── Phase 2: Lossless Speculative Decoding with exact decode-layout body_verify_m ─────────
        def _spec_enabled(self) -> bool:
            big_bits = int((self._big_stack or {}).get("bits", 6) or 6)
            return (
                self.is_dual_width
                and (self.seed_size == "4b" or (self.seed_size == "800m" and big_bits >= 6))
                and self._spec_drafter_mode not in ("", "off", "0", "none")
                and self._spec_gamma >= 2
                and bool(getattr(self, "fused", False))
            )

        def _ensure_spec_drafter(self) -> bool:
            """Lazy-load the speculative drafter (`80m`, `80m_k4`, `40m`, or `8m`).
            When `MAMBANEST_SPEC_DRAFT_INT4=1` (default) for standalone drafters (`80m`/`40m`/`8m`), quantizes ONLY the
            drafter's own body & head copy to `int4` (`+150 MB` RAM for `80m`, 1.58x faster drafting at ~546 tok/s!) while
            keeping the target `800m + 3x81M` verifier 100% untouched `int6`/`int8` (mathematically 100% lossless!)."""
            mode = self._spec_drafter_mode
            if mode in ("", "off", "0", "none"):
                return False
            if self._draft_loaded_mode == mode and self._draft_stack is not None:
                return True
            try:
                use_draft_int4 = (mode in ("80m", "40m", "8m")) and (os.environ.get("MAMBANEST_SPEC_DRAFT_INT4", "1") != "0")
                if mode in ("80m", "80m_k4"):
                    body_p, head_p, meta = self.tshirt_store.ensure_files("80m", quiet=True)
                    use_own_80m_head = bool((meta or {}).get("v10_post_trained", False)) and head_p.is_file()
                    if use_draft_int4:
                        prev_q = os.environ.get("MAMBANEST_QUANT")
                        os.environ["MAMBANEST_QUANT"] = "int4"
                        try:
                            d_body = E.load_body(body_p, self.dt)
                        finally:
                            if prev_q is None:
                                os.environ.pop("MAMBANEST_QUANT", None)
                            else:
                                os.environ["MAMBANEST_QUANT"] = prev_q
                        src_h = E.load_head(head_p, self.dt) if use_own_80m_head else self.head
                        arr = src_h["arrays"]
                        h_bits = src_h["bits"]
                        hf = (
                            mx.dequantize(arr[0], arr[1], arr[2], group_size=E.GROUP, bits=h_bits).astype(mx.float16)
                            if h_bits
                            else arr[0].astype(mx.float16)
                        )
                        d_head = {
                            "arrays": mx.quantize(hf, group_size=E.GROUP, bits=4),
                            "bits": 4,
                            "special_fp16": hf[200019:200032],
                        }
                        mx.eval(d_body, d_head)
                    else:
                        d_body = E.load_body(body_p, self.dt)
                        d_head = E.load_head(head_p, self.dt) if use_own_80m_head else self.head
                    d_dim = int(self.d)
                elif mode in ("40m", "8m"):
                    if use_draft_int4:
                        body_p, head_p, meta = self.tshirt_store.ensure_files(mode, quiet=True)
                        prev_q = os.environ.get("MAMBANEST_QUANT")
                        os.environ["MAMBANEST_QUANT"] = "int4"
                        try:
                            d_body = E.load_body(body_p, self.dt)
                        finally:
                            if prev_q is None:
                                os.environ.pop("MAMBANEST_QUANT", None)
                            else:
                                os.environ["MAMBANEST_QUANT"] = prev_q
                        raw_h = E.load_head(head_p, self.dt)
                        arr = raw_h["arrays"]
                        h_bits = raw_h["bits"]
                        hf = (
                            mx.dequantize(arr[0], arr[1], arr[2], group_size=E.GROUP, bits=h_bits).astype(mx.float16)
                            if h_bits
                            else arr[0].astype(mx.float16)
                        )
                        d_head = {
                            "arrays": mx.quantize(hf, group_size=E.GROUP, bits=4),
                            "bits": 4,
                            "special_fp16": hf[200019:200032],
                        }
                        mx.eval(d_body, d_head)
                    else:
                        d_body, d_head, meta = self.tshirt_store.load_mlx(mode, self.dt, quiet=True)
                    d_dim = int(meta["model"]["d_model"])
                else:
                    return False
                self._draft_body = d_body
                self._draft_head = d_head
                self._draft_meta = meta
                self._draft_stack = E.stack_bodies([d_body])
                self._draft_d = d_dim
                self._draft_loaded_mode = mode
                self._draft_states = None
                self._draft_pos = 0
                self._draft_win_start = self.win_start
                self._draft_k4_stack = None
                self._draft_k4_members = ()
                self._spec_fns.clear()
                return True
            except Exception:
                self._spec_drafter_mode = "off"
                return False

        def _sync_drafter(self) -> None:
            """Catch up the drafter's recurrent state to `self.tokens[self.win_start:]` (delta-only when possible)."""
            if self._draft_stack is None:
                return
            t0 = time.perf_counter()
            ws = int(self.win_start)
            cur_len = len(self.tokens)
            spec_tr = _has_trained_special_rows(self._draft_meta)
            pi_tr = bool((self._draft_meta or {}).get("pi_post_trained", True))
            need_full = (
                self._draft_states is None
                or self._draft_win_start != ws
                or self._draft_pos < ws
                or self._draft_pos > cur_len
            )
            if need_full:
                ctx = self.tokens[ws:cur_len]
                d_ids = _filter_big_ids(ctx, pi_trained=pi_tr, special_trained=spec_tr) if self._draft_loaded_mode in ("40m", "8m") else list(ctx)
                if d_ids:
                    _, self._draft_states = self._prefill_arbitrary(self._draft_stack, self._draft_head, self._draft_d, d_ids, None)
                else:
                    self._draft_states = self._zero_states_for(self._draft_stack)
            elif self._draft_pos < cur_len:
                delta = self.tokens[self._draft_pos : cur_len]
                d_ids = _filter_big_ids(delta, pi_trained=pi_tr, special_trained=spec_tr) if self._draft_loaded_mode in ("40m", "8m") else list(delta)
                if len(d_ids) == 1 and self._draft_states is not None:
                    Ld = self._draft_stack["L"]
                    adv1_out = self._spec_draft_adv1_fn()(
                        mx.array(int(d_ids[0]), dtype=mx.int32),
                        *self._draft_stack["flat"],
                        *[t for pair in self._draft_states for t in pair],
                    )
                    self._draft_states = [(adv1_out[2 * i], adv1_out[2 * i + 1]) for i in range(Ld)]
                elif 1 < len(d_ids) <= 32 and self._draft_states is not None:
                    # Fast ~1.1 ms decode-layout batched body_verify_m catch-up (replaces 45 ms mamba2_prefill scan!)
                    Ld = self._draft_stack["L"]
                    bucket = 8 if len(d_ids) <= 8 else (16 if len(d_ids) <= 16 else 32)
                    padded = list(d_ids) + [198] * (bucket - len(d_ids))
                    sync_out = self._spec_draft_sync_chunk_fn(bucket)(
                        mx.array(padded, dtype=mx.int32),
                        mx.array(len(d_ids) - 1, dtype=mx.int32),
                        *self._draft_stack["flat"],
                        *[t for pair in self._draft_states for t in pair],
                    )
                    self._draft_states = [(sync_out[2 * i], sync_out[2 * i + 1]) for i in range(Ld)]
                elif d_ids:
                    _, self._draft_states = self._prefill_arbitrary(self._draft_stack, self._draft_head, self._draft_d, d_ids, self._draft_states)
            self._draft_pos = cur_len
            self._draft_win_start = ws
            self._spec_stats["sync_s"] += time.perf_counter() - t0

        def _spec_draft_sync_chunk_fn(self, bucket: int):
            """Compiled decode-layout body-only drafter catch-up over `bucket` (8, 16, or 32) tokens (~1.1 ms vs 45 ms prefill!)."""
            dst = self._draft_stack
            assert dst is not None
            Ld, bits_d, nlin_d = dst["L"], dst["bits"], dst["n_lin"]
            nwd = len(dst["flat"])
            d_head = self._draft_head
            d_dim = self._draft_d
            sig = ("spec_draft_sync_chunk", self._draft_loaded_mode, bucket, Ld, bits_d, id(d_head))
            if sig in self._spec_fns:
                return self._spec_fns[sig]

            def sync_chunk(toks_b, idx_last, *a):
                layers_d, norm_fd = E.layers_of(a[:nwd], Ld, bits_d, nlin_d)
                cur_st = [(a[nwd + 2 * i], a[nwd + 2 * i + 1]) for i in range(Ld)]
                xd_seq = _embed_with_head(d_head, d_dim, toks_b, self.dt)[None]
                _hd_seq, st_by_m = E.body_verify_m(layers_d, norm_fd, xd_seq, cur_st)
                out_flat = []
                for l_i in range(Ld):
                    c_stk = mx.stack([st_by_m[m_i][l_i][0] for m_i in range(bucket)], axis=0)
                    s_stk = mx.stack([st_by_m[m_i][l_i][1] for m_i in range(bucket)], axis=0)
                    out_flat.append(c_stk[idx_last])
                    out_flat.append(s_stk[idx_last])
                return tuple(out_flat)

            fn = mx.compile(sync_chunk)
            self._spec_fns[sig] = fn
            return fn

        def _ensure_draft_k4_stack(self) -> Optional[dict]:
            """Build stacked `[80m_seed, exp_1, ..., exp_{k-1}]` for `80m_k4` shared-expert drafting."""
            if self._exp_stack is None or self._draft_body is None:
                return None
            cur_exp = tuple(self.members[1:])
            if self._draft_k4_stack is not None and self._draft_k4_members == cur_exp:
                return self._draft_k4_stack
            self._draft_k4_stack = E.stack_bodies([self._draft_body, *[self.get_body(m) for m in cur_exp]])
            self._draft_k4_members = cur_exp
            return self._draft_k4_stack

        def _draft_pick(self, lg_d: mx.array, key_d: mx.array, recent: mx.array, ban_v=None, with_alt: bool = False):
            """Deterministic greedy drafter picker (0 200k Gumbel RNGs, 0 `p_draft` DRAM buffers).
            Uses `logsumexp`-normalized log-probs so multiplicative `repetition_penalty` matches target `_pick` calibration."""
            s = self.sampler
            b_use = self.ban if ban_v is None else ban_v
            lm = (lg_d - mx.logsumexp(lg_d, axis=-1)) + b_use
            flag = None
            if s.call_greedy:
                flag, recent_body = recent[0], recent[1:]
            else:
                recent_body = recent
            if s.repetition_penalty != 1.0:
                lm[recent_body] = lm[recent_body] * s.repetition_penalty
            fp_pen = float(getattr(s, "frequency_penalty", 0.0) or 0.0)
            pp_pen = float(getattr(s, "presence_penalty", 0.0) or 0.0)
            if fp_pen > 0.0 or pp_pen > 0.0:
                valid_rec = (recent_body != self.pad_id).astype(E.F32)
                counts = mx.zeros_like(lm).at[recent_body].add(valid_rec)
                lm = lm - fp_pen * counts - pp_pen * (counts > 0).astype(E.F32)
            pad_mx = mx.array(self.pad_id, dtype=mx.int32)
            r1, r2, r3, r4, r5 = recent_body[-1], recent_body[-2], recent_body[-3], recent_body[-4], recent_body[-5]
            r6, r7, r8 = recent_body[-6], recent_body[-7], recent_body[-8]
            rep1_hi = mx.where(r3 == r4, mx.array(1e9, dtype=E.F32), mx.array(64.0, dtype=E.F32))
            rep1_pen = mx.where((r1 != pad_mx) & (r1 == r2), mx.where(r2 == r3, rep1_hi, mx.array(6.5, dtype=E.F32)), mx.array(0.0, dtype=E.F32))
            lm = lm.at[r1].add(-rep1_pen)
            rep2_pen = mx.where((r2 != pad_mx) & (r1 != pad_mx) & (r3 == r1) & (r2 != r1), mx.where(r4 == r2, mx.array(64.0, dtype=E.F32), mx.array(5.5, dtype=E.F32)), mx.array(0.0, dtype=E.F32))
            lm = lm.at[r2].add(-rep2_pen)
            rep3_pen = mx.where((r3 != pad_mx) & (r4 == r1) & (r5 == r2) & (r3 != r1) & (r6 == r3) & (r7 == r4) & (r8 == r5), mx.array(12.0, dtype=E.F32), mx.array(0.0, dtype=E.F32))
            lm = lm.at[r3].add(-rep3_pen)
            greedy_tok = mx.argmax(lm).astype(mx.int32)
            rec_next = self._update_recent(greedy_tok, flag, recent_body)
            if with_alt:
                alt_tok = mx.argmax(lm.at[greedy_tok].add(mx.array(-1e9, dtype=E.F32))).astype(mx.int32)
                return greedy_tok, None, key_d, rec_next, alt_tok
            return greedy_tok, None, key_d, rec_next

        def _spec_draft_fn(self, gamma: int, shared_k4: bool = False):
            """Compiled deterministic greedy multi-step drafter (`gamma` steps in ONE graph, zero mid-draft host sync)."""
            s = self.sampler
            stoch = False
            if shared_k4:
                k4st = self._ensure_draft_k4_stack()
                assert k4st is not None
                Ld, bits_d, nlin_d, kd = k4st["L"], k4st["bits"], k4st["n_lin"], k4st["k"]
                nwd = len(k4st["flat"])
                nsd = 2 * Ld
                sig = (
                    "spec_draft_k4_v4", gamma, kd, Ld, bits_d,
                    s.repetition_penalty, getattr(s, "frequency_penalty", 0.0), getattr(s, "presence_penalty", 0.0),
                    s.call_greedy, id(self.head),
                )
                if sig in self._spec_fns:
                    return self._spec_fns[sig]

                def draft_k4(t0, key_d, recent, ban_v, *a):
                    layers_d, norm_fd = E.layers_of(a[:nwd], Ld, bits_d, nlin_d)
                    cur_st = [(a[nwd + 2 * i], a[nwd + 2 * i + 1]) for i in range(Ld)]
                    cur_tok = t0
                    cur_key = key_d
                    cur_rec = recent
                    toks_out = []
                    probs_out = []
                    he_list = []
                    d80_states_by_m = []
                    exp_states_by_m = []
                    for _j in range(gamma):
                        x = mx.broadcast_to(self.embed(cur_tok)[None], (kd, self.d))
                        h4, cur_st = E.body_step_fused(layers_d, norm_fd, x, cur_st)
                        he_list.append(h4[1:])
                        d80_states_by_m.append([(c[:1], st[:1]) for c, st in cur_st])
                        exp_states_by_m.append([(c[1:], st[1:]) for c, st in cur_st])
                        lg_d = self.logits(h4[:1].astype(self.dt))[0]
                        cur_tok, p_d, cur_key, cur_rec = self._draft_pick(lg_d, cur_key, cur_rec, ban_v=ban_v)
                        toks_out.append(cur_tok)
                        if stoch:
                            probs_out.append(p_d)
                    x_last = mx.broadcast_to(self.embed(cur_tok)[None], (kd, self.d))
                    h4_last, cur_st = E.body_step_fused(layers_d, norm_fd, x_last, cur_st)
                    he_list.append(h4_last[1:])
                    d80_states_by_m.append([(c[:1], st[:1]) for c, st in cur_st])
                    exp_states_by_m.append([(c[1:], st[1:]) for c, st in cur_st])
                    he_seq = mx.stack(he_list, axis=1)
                    d_probs = mx.stack(probs_out, axis=0) if stoch else mx.zeros((1,), dtype=E.F32)
                    return (
                        mx.stack(toks_out),
                        d_probs,
                        cur_key,
                        he_seq,
                        *[t for st_m in d80_states_by_m for pair in st_m for t in pair],
                        *[t for st_m in exp_states_by_m for pair in st_m for t in pair],
                    )

                fn = mx.compile(draft_k4)
                self._spec_fns[sig] = fn
                return fn

            dst = self._draft_stack
            assert dst is not None
            Ld, bits_d, nlin_d = dst["L"], dst["bits"], dst["n_lin"]
            nwd = len(dst["flat"])
            d_head = self._draft_head
            d_dim = self._draft_d
            spec_tr_d = _has_trained_special_rows(self._draft_meta)
            pi_tr_d = bool((self._draft_meta or {}).get("pi_post_trained", True))
            filter_d = self._draft_loaded_mode in ("40m", "8m")
            sig = (
                "spec_draft_k1_v4", self._draft_loaded_mode, gamma, Ld, bits_d,
                s.repetition_penalty, getattr(s, "frequency_penalty", 0.0), getattr(s, "presence_penalty", 0.0),
                s.call_greedy, id(d_head),
            )
            if sig in self._spec_fns:
                return self._spec_fns[sig]

            def draft_k1(t0, key_d, recent, ban_v, *a):
                layers_d, norm_fd = E.layers_of(a[:nwd], Ld, bits_d, nlin_d)
                cur_st = [(a[nwd + 2 * i], a[nwd + 2 * i + 1]) for i in range(Ld)]
                cur_tok = t0
                cur_key = key_d
                cur_rec = recent
                toks_out = []
                probs_out = []
                states_by_m = []
                for _j in range(gamma):
                    if filter_d:
                        if spec_tr_d:
                            tk = mx.where(cur_tok >= 200032, mx.array(198, dtype=mx.int32), cur_tok)
                        elif pi_tr_d:
                            tk = mx.where(cur_tok >= 200027, mx.array(198, dtype=mx.int32), cur_tok)
                        else:
                            tk = mx.where((cur_tok >= 200027) | ((cur_tok >= 200019) & (cur_tok <= 200024)), mx.array(198, dtype=mx.int32), cur_tok)
                    else:
                        tk = cur_tok
                    xd = _embed_with_head(d_head, d_dim, tk, self.dt)[None]
                    hd, cur_st = E.body_step_fused(layers_d, norm_fd, xd, cur_st)
                    states_by_m.append(cur_st)
                    lg_d = _logits_with_head(d_head, hd.astype(self.dt))[0]
                    cur_tok, p_d, cur_key, cur_rec = self._draft_pick(lg_d, cur_key, cur_rec, ban_v=ban_v)
                    toks_out.append(cur_tok)
                    if stoch:
                        probs_out.append(p_d)
                d_probs = mx.stack(probs_out, axis=0) if stoch else mx.zeros((1,), dtype=E.F32)
                return (
                    mx.stack(toks_out),
                    d_probs,
                    cur_key,
                    *[t for st_m in states_by_m for pair in st_m for t in pair],
                )

            fn = mx.compile(draft_k1)
            self._spec_fns[sig] = fn
            return fn

        def _spec_draft_adv1_fn(self):
            """Compiled 1-step body-only advance for standalone drafter when all `gamma` tokens are accepted (no head QMM!)."""
            dst = self._draft_stack
            assert dst is not None
            Ld, bits_d, nlin_d = dst["L"], dst["bits"], dst["n_lin"]
            nwd = len(dst["flat"])
            d_head = self._draft_head
            d_dim = self._draft_d
            spec_tr_d = _has_trained_special_rows(self._draft_meta)
            pi_tr_d = bool((self._draft_meta or {}).get("pi_post_trained", True))
            filter_d = self._draft_loaded_mode in ("40m", "8m")
            sig = ("spec_draft_adv1", self._draft_loaded_mode, Ld, bits_d, id(d_head))
            if sig in self._spec_fns:
                return self._spec_fns[sig]

            def draft_adv1(tok, *a):
                layers_d, norm_fd = E.layers_of(a[:nwd], Ld, bits_d, nlin_d)
                cur_st = [(a[nwd + 2 * i], a[nwd + 2 * i + 1]) for i in range(Ld)]
                if filter_d:
                    if spec_tr_d:
                        tk = mx.where(tok >= 200032, mx.array(198, dtype=mx.int32), tok)
                    elif pi_tr_d:
                        tk = mx.where(tok >= 200027, mx.array(198, dtype=mx.int32), tok)
                    else:
                        tk = mx.where((tok >= 200027) | ((tok >= 200019) & (tok <= 200024)), mx.array(198, dtype=mx.int32), tok)
                else:
                    tk = tok
                xd = _embed_with_head(d_head, d_dim, tk, self.dt)[None]
                _hd, new_st = E.body_step_fused(layers_d, norm_fd, xd, cur_st)
                return tuple(t for pair in new_st for t in pair)

            fn = mx.compile(draft_adv1)
            self._spec_fns[sig] = fn
            return fn

        def _spec_verify_fn(self, gamma: int, after_tool_res: int = 0, anchor_tool: bool = False, skip_exp_body: bool = False):
            """Compiled exact target verifier over `M = gamma + 1` tokens using `body_verify_m` (exact decode layout).
            Supports both `k_exp == 0` (`800m k=1`) and `k_exp > 0` (`800m + 3x81M`), plus `skip_exp_body=True` for `80m_k4`."""
            s = self.sampler
            bst = self._big_stack
            est = self._exp_stack
            k_exp = 0 if est is None else est["k"]
            use_gate = self._use_dual_gate()
            pi_trained = bool((self._big_meta or {}).get("pi_post_trained", False))
            special_trained = _has_trained_special_rows(self._big_meta)
            legacy_seed = bool((self._big_meta or {}).get("remote_legacy", False))
            big_pi_seed = pi_trained and ((self.seed_size in ("400m", "800m", "4b")) or (self._is_v10_clean_seed() and self.seed_size == "80m"))
            big_special_seed = big_pi_seed and special_trained and not legacy_seed
            clean_v7_gate = big_special_seed and self._clean_gate_enabled()
            has_nondiag_align = bool(
                self._exp_align_slots is not None
                and any(k in self._exp_align_slots for k in ("U", "V", "W"))
            )
            align_cache_key = id(self._exp_align_slots) if has_nondiag_align else None
            sig = (
                "spec_verify_v1",
                gamma,
                anchor_tool,
                skip_exp_body,
                clean_v7_gate,
                use_gate,
                pi_trained,
                special_trained,
                big_pi_seed,
                big_special_seed,
                self.seed_size,
                bst["L"],
                bst["bits"],
                k_exp,
                0 if est is None else est["bits"],
                self.weights,
                s.temperature,
                s.min_p,
                s.top_k,
                s.repetition_penalty,
                getattr(s, "frequency_penalty", 0.0),
                getattr(s, "presence_penalty", 0.0),
                id(self.combiner),
                align_cache_key,
                id(self._big_head),
                id(self._dual_gate),
                getattr(s, "call_greedy", False),
                id(self.ban),
            )
            if sig in self._spec_fns:
                return self._spec_fns[sig]

            M = gamma + 1
            Lb, bits_b, nlin_b = bst["L"], bst["bits"], bst["n_lin"]
            nwb = len(bst["flat"])
            nsb = 2 * Lb
            big_head = self._big_head
            big_d = self._big_d

            if k_exp == 0:
                stoch_v = s.temperature > 0
                def verify_only_big(toks_m, draft_probs, key, recent, *a):
                    layers_b, norm_fb = E.layers_of(a[:nwb], Lb, bits_b, nlin_b)
                    sb = a[nwb : nwb + nsb]
                    if special_trained:
                        tok_b = mx.where(toks_m >= 200032, mx.array(198, dtype=mx.int32), toks_m)
                    elif pi_trained:
                        tok_b = mx.where(toks_m >= 200027, mx.array(198, dtype=mx.int32), toks_m)
                    else:
                        tok_b = mx.where((toks_m >= 200027) | ((toks_m >= 200019) & (toks_m <= 200024)), mx.array(198, dtype=mx.int32), toks_m)
                    xb_seq = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]  # (1, M, d_big)
                    hb_seq, big_st_by_m = E.body_verify_m(layers_b, norm_fb, xb_seq, [(sb[2 * i], sb[2 * i + 1]) for i in range(Lb)])
                    lg_seq = _logits_with_head(big_head, hb_seq[0].astype(self.dt))  # (M, V)
                    lp_seq = lg_seq - mx.logsumexp(lg_seq, axis=-1, keepdims=True)

                    alive = mx.array(True)
                    n_acc = mx.array(0, dtype=mx.int32)
                    cur_key, cur_rec = key, recent
                    tok_next = mx.array(0, dtype=mx.int32)
                    key_out, rec_out = key, recent
                    keys_by_m = [cur_key]
                    recs_by_m = [cur_rec]
                    for j in range(gamma):
                        pd_j = draft_probs[j] if stoch_v else None
                        acc_j, rej_j, k_acc, r_acc, k_rej, r_rej = self._verify_pick(lp_seq[j], toks_m[j + 1], cur_key, cur_rec, p_draft=pd_j)
                        was_alive = alive
                        n_acc = n_acc + (was_alive & acc_j).astype(mx.int32)
                        tok_next = mx.where(was_alive & (~acc_j), rej_j, tok_next)
                        key_out = mx.where(was_alive & (~acc_j), k_rej, key_out)
                        rec_out = mx.where(was_alive & (~acc_j), r_rej, rec_out)
                        alive = was_alive & acc_j
                        cur_key, cur_rec = k_acc, r_acc
                        keys_by_m.append(cur_key)
                        recs_by_m.append(cur_rec)
                    bonus_tok, bonus_key, bonus_rec = self._pick(lp_seq[gamma], cur_key, cur_rec)
                    tok_next = mx.where(alive, bonus_tok, tok_next)
                    key_out = mx.where(alive, bonus_key, key_out)
                    rec_out = mx.where(alive, bonus_rec, rec_out)
                    return (
                        n_acc,
                        tok_next,
                        key_out,
                        rec_out,
                        hb_seq,
                        mx.stack(keys_by_m),
                        mx.stack(recs_by_m),
                        *[t for st_m in big_st_by_m for pair in st_m for t in pair],
                    )

                fn = mx.compile(verify_only_big)
                self._spec_fns[sig] = fn
                return fn

            Le, bits_e, nlin_e = est["L"], est["bits"], est["n_lin"]
            nwe = len(est["flat"])
            nse = 2 * Le
            nondiag_align_slots = self._exp_align_slots if has_nondiag_align else None
            dual_gate = self._dual_gate if use_gate else None
            call_greedy_on = bool(getattr(s, "call_greedy", False))
            wire_cut_c = 200032 if big_special_seed else (200027 if big_pi_seed else (200021 if pi_trained else 200019))
            tool_floor_c = (0.85 if self.seed_size in ("800m", "4b") else 0.72) if big_special_seed else (0.78 if self.seed_size in ("800m", "4b") else 0.65)
            ban_200021 = self.ban[200021]
            ban_200028 = self.ban[200028]

            def _set_tok_200021(vec, cond, new_val):
                delta_v = mx.where(cond, new_val - vec[200021], mx.array(0.0, dtype=E.F32))
                return vec.at[200021].add(delta_v)

            def _mix_one(lp_seed, lp_exp, lp_top_exp, lp_math_exp, lp_rec_exp, in_tool, panel_f):
                gate_lp, gate_fl, gate_cfl, gate_cl, w_s_t = panel_f[0], panel_f[1], panel_f[2], panel_f[3], panel_f[4]
                lw_seed_t, lw_exp_t = panel_f[5], panel_f[6]
                is_grounded_top = panel_f[7] > 0.5
                use_top_v2r11 = panel_f[8] > 0.5
                use_math_poe = panel_f[9] > 0.5
                has_recall = panel_f[10] > 0.5
                recall_gt_zero = panel_f[12] > 0.5
                is_math_tool_anchor = panel_f[13] > 0.5
                eff_tool_fl = panel_f[14]
                high_seed_post_tool = panel_f[15] > 0.5
                rec_seed_thr, rec_exp_thr, rec_grep_thr = panel_f[16], panel_f[17], panel_f[18]
                eff_veto_t, exp_cons_thr_t, w_cons_t = panel_f[19], panel_f[20], panel_f[21]
                in_structured = in_tool

                if big_pi_seed:
                    if dual_gate is not None:
                        w_base, h_s, h_e = dual_gate.predict_w_and_ent_1d(
                            lp_seed, lp_exp, gate_lp, floor_w=gate_fl, ceil_w=gate_cl, conf_floor_w=gate_cfl
                        )
                    else:
                        w_base = w_s_t
                        h_s = -mx.sum(mx.exp(lp_seed) * lp_seed)
                        h_e = -mx.sum(mx.exp(lp_exp) * lp_exp)
                    if clean_v7_gate:
                        w_eff_sv = self._clean_gate_eff_w(w_base, lp_seed, in_structured, ban_200021, ban_200028)
                        lm_mix = mx.logaddexp(mx.log(w_eff_sv) + lp_seed, mx.log(1.0 - w_eff_sv) + lp_exp)
                        cons_sv = (~in_structured) & (lp_seed[200021] >= mx.array(-2.6, dtype=E.F32)) & ((lp_exp[200021] + ban_200021) > mx.array(-0.15, dtype=E.F32))
                        tc_sv_val = mx.logaddexp(mx.log(mx.array(0.40, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.60, dtype=E.F32)) + lp_exp[200021])
                        lm_mix = _set_tok_200021(lm_mix, cons_sv, tc_sv_val)
                        veto_sv = (~in_structured) & (lp_seed[200021] < mx.array(-2.8, dtype=E.F32)) & (~((lp_exp[200021] + ban_200021) > mx.array(-0.02, dtype=E.F32)))
                        lm_mix = _set_tok_200021(lm_mix, veto_sv, mx.array(-12.0, dtype=E.F32))
                        return mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                    if anchor_tool and not big_special_seed:
                        w_anc = mx.array(0.04, dtype=E.F32)
                        lm_anc = mx.logaddexp(mx.log(w_anc) + lp_seed, mx.log(1.0 - w_anc) + lp_math_exp)
                        w_eff = mx.where(in_structured, mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32)), w_base)
                        lm_reg = mx.logaddexp(mx.log(w_eff) + lp_seed, mx.log(1.0 - w_eff) + lp_exp)
                        lm_mix = mx.where(in_tool, lm_anc, lm_reg)
                    else:
                        if big_special_seed:
                            seed_grep = (~in_structured) & (lp_seed[200028] > mx.array(-2.2, dtype=E.F32))
                            tool_consensus = (~in_structured) & (lp_seed[200021] >= eff_veto_t) & (
                                (lp_exp[200021] + ban_200021) > exp_cons_thr_t
                            )
                            top_exp_lp_tc = lp_top_exp[200021] + ban_200021
                            top_tool_grounded = is_grounded_top & (~in_structured) & (top_exp_lp_tc > mx.array(-0.80, dtype=E.F32)) & (
                                (lp_seed[200021] >= mx.array(-4.8, dtype=E.F32)) | (h_s > mx.array(1.30, dtype=E.F32))
                            )
                            w_base_eff = mx.where(high_seed_post_tool, mx.maximum(w_base, mx.array(0.88, dtype=E.F32)), w_base)
                            w_eff_scalar = mx.where(in_structured | seed_grep, mx.maximum(w_base_eff, eff_tool_fl), w_base_eff)
                            lp_prose_exp = mx.where(use_top_v2r11, lp_top_exp, lp_exp)
                            lp_lin_exp = mx.where(in_structured, lp_exp, lp_prose_exp)
                            lm_lin = mx.logaddexp(mx.log(w_eff_scalar) + lp_seed, mx.log(1.0 - w_eff_scalar) + lp_lin_exp)
                            tc_cons_val = mx.logaddexp(mx.log(w_cons_t) + lp_seed[200021], mx.log(1.0 - w_cons_t) + lp_lin_exp[200021])
                            lm_lin = _set_tok_200021(lm_lin, tool_consensus, tc_cons_val)
                            tc_top_val = mx.logaddexp(
                                mx.log(mx.array(0.12, dtype=E.F32)) + lp_seed[200021],
                                mx.log(mx.array(0.88, dtype=E.F32)) + lp_top_exp[200021],
                            )
                            lm_lin = _set_tok_200021(lm_lin, (~in_structured) & top_tool_grounded, tc_top_val)
                            w_poe = mx.clip((h_e + mx.array(0.06, dtype=E.F32)) / (h_s + h_e + mx.array(0.12, dtype=E.F32)), 0.46, 0.56)
                            lg_poe = w_poe * lp_seed + (1.0 - w_poe) * lp_exp
                            lm_poe = lg_poe - mx.logsumexp(lg_poe, axis=-1)
                            lm_mix = mx.where(use_math_poe & in_tool, lm_poe, lm_lin)
                        else:
                            top_tool_grounded = mx.array(False)
                            w_eff_s = mx.where(in_structured, mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32)), w_base)
                            lm_lin = mx.logaddexp(mx.log(w_eff_s) + lp_seed, mx.log(1.0 - w_eff_s) + lp_exp)
                            w_eff_tc = mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32))
                            tc_lin_val = mx.logaddexp(mx.log(w_eff_tc) + lp_seed[200021], mx.log(1.0 - w_eff_tc) + lp_exp[200021])
                            lm_lin = _set_tok_200021(lm_lin, ~in_structured, tc_lin_val)
                            poe_fl = 0.58 if self.seed_size in ("800m", "4b") else 0.50
                            w_poe = mx.clip((h_e + mx.array(0.06, dtype=E.F32)) / (h_s + h_e + mx.array(0.10, dtype=E.F32)), poe_fl, 0.95)
                            lg_poe = w_poe * lp_seed + (1.0 - w_poe) * lp_exp
                            lm_poe = lg_poe - mx.logsumexp(lg_poe, axis=-1)
                            lm_mix = mx.where(in_tool, lm_poe, lm_lin)
                        veto_tool = (~in_structured) & (lp_seed[200021] < eff_veto_t) & (~top_tool_grounded)
                        rec_veto_cond = (
                            has_recall
                            & (~in_structured)
                            & (lp_rec_exp[200021] < rec_exp_thr)
                            & (lp_seed[200021] < rec_seed_thr)
                            & ((~recall_gt_zero) | (~top_tool_grounded))
                        )
                        veto_tool = veto_tool | rec_veto_cond
                        anchor_trig_tc = is_math_tool_anchor & (~in_structured) & (lp_seed[200021] <= mx.array(-2.5, dtype=E.F32)) & (
                            (lp_math_exp[200021] + ban_200021) > mx.array(-0.02, dtype=E.F32)
                        )
                        veto_tool = veto_tool & (~anchor_trig_tc)
                        lm_mix = _set_tok_200021(lm_mix, veto_tool, mx.array(-12.0, dtype=E.F32))
                        lm_mix = mx.where(anchor_trig_tc, lp_math_exp, lm_mix)
                    lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                    trig_grep = (
                        ((lp_exp[200028] + ban_200028) > mx.array(-1.05, dtype=E.F32))
                        | ((lp_top_exp[200028] + ban_200028) > mx.array(-0.75, dtype=E.F32))
                        | ((lp_rec_exp[200028] + ban_200028) > rec_grep_thr)
                    )
                    lp_best_grep = mx.where(lp_rec_exp[200028] > lp_top_exp[200028], lp_rec_exp, lp_top_exp)
                    lp_grep_src = mx.where(lp_best_grep[200028] > lp_exp[200028], lp_best_grep, lp_exp)
                    return mx.where(trig_grep, lp_grep_src, lm_mix)

                if dual_gate is not None:
                    w_dyn = dual_gate.predict_w_1d(lp_seed, lp_exp, gate_lp, floor_w=gate_fl, ceil_w=gate_cl, conf_floor_w=gate_cfl)
                    lm_mix = mx.logaddexp(mx.log(w_dyn) + lp_seed, mx.log(1.0 - w_dyn) + lp_exp)
                else:
                    lm_mix = mx.logaddexp(lw_seed_t + lp_seed, lw_exp_t + lp_exp)
                lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                trig_grep = (lp_exp[200028] + ban_200028) > mx.array(-0.798508, dtype=E.F32)
                exp_top_is_tool = mx.argmax(lp_exp + self.ban) == mx.array(200021, dtype=mx.int32)
                trig_tool = exp_top_is_tool | ((lp_exp[200021] + ban_200021) > mx.array(-0.693147, dtype=E.F32))
                return mx.where(in_tool | trig_tool | trig_grep, lp_exp, lm_mix)

            stoch_v = s.temperature > 0
            def _verify_core(toks_m, draft_probs, hb_seq, he_seq, exp_logw, align_scale, align_bias, panel_f, panel_i, key, recent):
                align_arg = nondiag_align_slots if has_nondiag_align else {"scale": align_scale, "bias": align_bias}
                math_idx, rec_idx = panel_i[0], panel_i[1]
                # Fuse all M expert hidden panels
                h_mix_list = [fuse_experts_only_mx(self.combiner, self.weights, he_seq[:, m, :], align_arg, exp_logw)[0] for m in range(M)]
                h_exp_mix_seq = mx.stack(h_mix_list, axis=0)  # (M, 1024)
                # ONE batched 800m head QMM: (M, 2048) -> (M, V)
                lg_seed_seq = _logits_with_head(big_head, hb_seq[0].astype(self.dt))
                lp_seed_seq = lg_seed_seq - mx.logsumexp(lg_seed_seq, axis=-1, keepdims=True)
                # ONE batched 81m head QMM: (4*M, 1024) -> (4, M, V)
                if clean_v7_gate:
                    lg_e = self.logits(h_exp_mix_seq.astype(self.dt))
                    lp_e = lg_e - mx.logsumexp(lg_e, axis=-1, keepdims=True)
                    lp_exp_seq = lp_top_seq = lp_math_seq = lp_rec_seq = lp_e
                else:
                    h_e_batch = mx.concatenate([h_exp_mix_seq, he_seq[0], he_seq[math_idx], he_seq[rec_idx]], axis=0).astype(self.dt)
                    lg_e_all = self.logits(h_e_batch).reshape(4, M, -1)
                    lp_e_all = lg_e_all - mx.logsumexp(lg_e_all, axis=-1, keepdims=True)
                    lp_exp_seq, lp_top_seq, lp_math_seq, lp_rec_seq = lp_e_all[0], lp_e_all[1], lp_e_all[2], lp_e_all[3]

                alive = mx.array(True)
                n_acc = mx.array(0, dtype=mx.int32)
                cur_key, cur_rec = key, recent
                tok_next = mx.array(0, dtype=mx.int32)
                key_out, rec_out = key, recent
                keys_by_m = [cur_key]
                recs_by_m = [cur_rec]
                for j in range(gamma):
                    in_tool_j = (cur_rec[0] > 0) if call_greedy_on else mx.array(False)
                    lm_j = _mix_one(lp_seed_seq[j], lp_exp_seq[j], lp_top_seq[j], lp_math_seq[j], lp_rec_seq[j], in_tool_j, panel_f)
                    pd_j = draft_probs[j] if stoch_v else None
                    acc_j, rej_j, k_acc, r_acc, k_rej, r_rej = self._verify_pick(lm_j, toks_m[j + 1], cur_key, cur_rec, p_draft=pd_j)
                    was_alive = alive
                    n_acc = n_acc + (was_alive & acc_j).astype(mx.int32)
                    tok_next = mx.where(was_alive & (~acc_j), rej_j, tok_next)
                    key_out = mx.where(was_alive & (~acc_j), k_rej, key_out)
                    rec_out = mx.where(was_alive & (~acc_j), r_rej, rec_out)
                    alive = was_alive & acc_j
                    cur_key, cur_rec = k_acc, r_acc
                    keys_by_m.append(cur_key)
                    recs_by_m.append(cur_rec)
                in_tool_b = (cur_rec[0] > 0) if call_greedy_on else mx.array(False)
                lm_b = _mix_one(lp_seed_seq[gamma], lp_exp_seq[gamma], lp_top_seq[gamma], lp_math_seq[gamma], lp_rec_seq[gamma], in_tool_b, panel_f)
                bonus_tok, bonus_key, bonus_rec = self._pick(lm_b, cur_key, cur_rec)
                tok_next = mx.where(alive, bonus_tok, tok_next)
                key_out = mx.where(alive, bonus_key, key_out)
                rec_out = mx.where(alive, bonus_rec, rec_out)
                return n_acc, tok_next, key_out, rec_out, mx.stack(keys_by_m), mx.stack(recs_by_m)

            if skip_exp_body:
                def verify_big_only(toks_m, draft_probs, he_seq, exp_logw, align_scale, align_bias, panel_f, panel_i, key, recent, *a):
                    layers_b, norm_fb = E.layers_of(a[:nwb], Lb, bits_b, nlin_b)
                    sb = a[nwb : nwb + nsb]
                    if special_trained:
                        tok_b = mx.where(toks_m >= 200032, mx.array(198, dtype=mx.int32), toks_m)
                    elif pi_trained:
                        tok_b = mx.where(toks_m >= 200027, mx.array(198, dtype=mx.int32), toks_m)
                    else:
                        tok_b = mx.where((toks_m >= 200027) | ((toks_m >= 200019) & (toks_m <= 200024)), mx.array(198, dtype=mx.int32), toks_m)
                    xb_seq = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]
                    hb_seq, big_st_by_m = E.body_verify_m(layers_b, norm_fb, xb_seq, [(sb[2 * i], sb[2 * i + 1]) for i in range(Lb)])
                    n_acc, tok_next, key_out, rec_out, keys_by_m, recs_by_m = _verify_core(
                        toks_m, draft_probs, hb_seq, he_seq, exp_logw, align_scale, align_bias, panel_f, panel_i, key, recent
                    )
                    return (
                        n_acc,
                        tok_next,
                        key_out,
                        rec_out,
                        hb_seq,
                        keys_by_m,
                        recs_by_m,
                        *[t for st_m in big_st_by_m for pair in st_m for t in pair],
                    )

                fn = mx.compile(verify_big_only)
                self._spec_fns[sig] = fn
                return fn

            def verify_full(toks_m, draft_probs, exp_logw, align_scale, align_bias, panel_f, panel_i, key, recent, *a):
                bw, bs = a[:nwb], a[nwb : nwb + nsb]
                ew, es = a[nwb + nsb : nwb + nsb + nwe], a[nwb + nsb + nwe : nwb + nsb + nwe + nse]
                layers_b, norm_fb = E.layers_of(bw, Lb, bits_b, nlin_b)
                if special_trained:
                    tok_b = mx.where(toks_m >= 200032, mx.array(198, dtype=mx.int32), toks_m)
                elif pi_trained:
                    tok_b = mx.where(toks_m >= 200027, mx.array(198, dtype=mx.int32), toks_m)
                else:
                    tok_b = mx.where((toks_m >= 200027) | ((toks_m >= 200019) & (toks_m <= 200024)), mx.array(198, dtype=mx.int32), toks_m)
                xb_seq = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]
                hb_seq, big_st_by_m = E.body_verify_m(layers_b, norm_fb, xb_seq, [(bs[2 * i], bs[2 * i + 1]) for i in range(Lb)])

                layers_e, norm_fe = E.layers_of(ew, Le, bits_e, nlin_e)
                xe_seq = mx.broadcast_to(self.embed(toks_m)[None], (k_exp, M, self.d))
                he_seq, exp_st_by_m = E.body_verify_m(layers_e, norm_fe, xe_seq, [(es[2 * i], es[2 * i + 1]) for i in range(Le)])

                n_acc, tok_next, key_out, rec_out, keys_by_m, recs_by_m = _verify_core(
                    toks_m, draft_probs, hb_seq, he_seq, exp_logw, align_scale, align_bias, panel_f, panel_i, key, recent
                )
                return (
                    n_acc,
                    tok_next,
                    key_out,
                    rec_out,
                    hb_seq,
                    he_seq,
                    keys_by_m,
                    recs_by_m,
                    *[t for st_m in big_st_by_m for pair in st_m for t in pair],
                    *[t for st_m in exp_st_by_m for pair in st_m for t in pair],
                )

            fn = mx.compile(verify_full)
            self._spec_fns[sig] = fn
            return fn

        def _spec_round_fn(self, gamma: int, anchor_tool: bool = False, exp_head_mode: int = 0, post_grep_hit: bool = False):
            """Fused single-graph speculative round:
            - When `gamma == 4` (default): runs 2-branch **Tree-5** (`[t0, d1_a, d2_a, d3_a, d1_b]`, `M = 5` on M5's flat bandwidth
              knee with ONLY `3` draft head steps = `5.49 ms`!), verifying drafter's #2 candidate `d1_b` in parallel for +12% higher
              step-0 acceptance on prose/poems while saving -1.8 ms/round vs linear `g=4`.
            - Also natively supports `post_grep_hit=True` and passes `ban_v` as a tensor (zero recompiles on `_ban_tools_temporarily`)."""
            s = self.sampler
            bst = self._big_stack
            est = self._exp_stack
            dst = self._draft_stack
            assert dst is not None
            k_exp = 0 if est is None else est["k"]
            use_tree5 = (gamma == 4) and (os.environ.get("MAMBANEST_SPEC_TREE", "0") == "1")
            n_main = 3 if use_tree5 else gamma
            M = 5 if use_tree5 else (gamma + 1)
            use_gate = self._use_dual_gate()
            pi_trained = bool((self._big_meta or {}).get("pi_post_trained", False))
            special_trained = _has_trained_special_rows(self._big_meta)
            legacy_seed = bool((self._big_meta or {}).get("remote_legacy", False))
            big_pi_seed = pi_trained and ((self.seed_size in ("400m", "800m", "4b")) or (self._is_v10_clean_seed() and self.seed_size == "80m"))
            big_special_seed = big_pi_seed and special_trained and not legacy_seed
            clean_v7_gate = big_special_seed and (not post_grep_hit) and self._clean_gate_enabled()
            has_nondiag_align = bool(
                self._exp_align_slots is not None
                and any(k in self._exp_align_slots for k in ("U", "V", "W"))
            )
            align_cache_key = id(self._exp_align_slots) if has_nondiag_align else None
            eff_eh_mode = 0 if (k_exp == 0 or clean_v7_gate) else int(exp_head_mode)
            sig = (
                "spec_round_fused_v2",
                self._draft_loaded_mode,
                gamma,
                use_tree5,
                post_grep_hit,
                anchor_tool,
                eff_eh_mode,
                clean_v7_gate,
                use_gate,
                pi_trained,
                special_trained,
                big_pi_seed,
                big_special_seed,
                self.seed_size,
                bst["L"],
                bst["bits"],
                k_exp,
                0 if est is None else est["bits"],
                dst["L"],
                dst["bits"],
                self.weights,
                s.temperature,
                s.min_p,
                s.top_k,
                s.repetition_penalty,
                getattr(s, "frequency_penalty", 0.0),
                getattr(s, "presence_penalty", 0.0),
                id(self.combiner),
                align_cache_key,
                id(self._big_head),
                id(self._draft_head),
                id(self._dual_gate),
                getattr(s, "call_greedy", False),
            )
            if sig in self._spec_fns:
                return self._spec_fns[sig]

            Lb, bits_b, nlin_b = bst["L"], bst["bits"], bst["n_lin"]
            nwb = len(bst["flat"])
            nsb = 2 * Lb
            big_head = self._big_head
            big_d = self._big_d

            Ld, bits_d, nlin_d = dst["L"], dst["bits"], dst["n_lin"]
            nwd = len(dst["flat"])
            nsd = 2 * Ld
            d_head = self._draft_head
            d_dim = self._draft_d
            spec_tr_d = _has_trained_special_rows(self._draft_meta)
            pi_tr_d = bool((self._draft_meta or {}).get("pi_post_trained", True))
            filter_d = self._draft_loaded_mode in ("40m", "8m")
            stoch_v = False
            fn_verify_body = E.body_verify_tree5 if use_tree5 else E.body_verify_m

            def _filter_draft_tok(tk_in):
                if not filter_d:
                    return tk_in
                if spec_tr_d:
                    return mx.where(tk_in >= 200032, mx.array(198, dtype=mx.int32), tk_in)
                if pi_tr_d:
                    return mx.where(tk_in >= 200027, mx.array(198, dtype=mx.int32), tk_in)
                return mx.where((tk_in >= 200027) | ((tk_in >= 200019) & (tk_in <= 200024)), mx.array(198, dtype=mx.int32), tk_in)

            def _select_states(st_by_m, off_idx, n_layers):
                out_flat = []
                for l_i in range(n_layers):
                    c_win = st_by_m[0][l_i][0]
                    s_win = st_by_m[0][l_i][1]
                    for m_i in range(1, len(st_by_m)):
                        cond = off_idx == m_i
                        c_win = mx.where(cond, st_by_m[m_i][l_i][0], c_win)
                        s_win = mx.where(cond, st_by_m[m_i][l_i][1], s_win)
                    out_flat.append(c_win)
                    out_flat.append(s_win)
                return out_flat

            def _run_draft(t0, key_d, recent, ban_v, dw, ds_flat):
                layers_d, norm_fd = E.layers_of(dw, Ld, bits_d, nlin_d)
                cur_st = [(ds_flat[2 * i], ds_flat[2 * i + 1]) for i in range(Ld)]
                if use_tree5:
                    # Step 0 on t0: extract BOTH primary d1_a AND runner-up d1_b from 1 head call!
                    xd0 = _embed_with_head(d_head, d_dim, _filter_draft_tok(t0), self.dt)[None]
                    hd0, st0 = E.body_step_fused(layers_d, norm_fd, xd0, cur_st)
                    lg0 = _logits_with_head(d_head, hd0.astype(self.dt))[0]
                    d1_a, p0, k1, rec1, d1_b = self._draft_pick(lg0, key_d, recent, ban_v=ban_v, with_alt=True)
                    # Step 1 on d1_a
                    xd1 = _embed_with_head(d_head, d_dim, _filter_draft_tok(d1_a), self.dt)[None]
                    hd1, st1 = E.body_step_fused(layers_d, norm_fd, xd1, st0)
                    lg1 = _logits_with_head(d_head, hd1.astype(self.dt))[0]
                    d2_a, p1, k2, rec2 = self._draft_pick(lg1, k1, rec1, ban_v=ban_v)
                    # Step 2 on d2_a
                    xd2 = _embed_with_head(d_head, d_dim, _filter_draft_tok(d2_a), self.dt)[None]
                    hd2, st2 = E.body_step_fused(layers_d, norm_fd, xd2, st1)
                    lg2 = _logits_with_head(d_head, hd2.astype(self.dt))[0]
                    d3_a, p2, k3, _rec3 = self._draft_pick(lg2, k2, rec2, ban_v=ban_v)
                    # Body-only leaf states st3 (after d3_a from st2) and st4 (after d1_b from st0) — 0 head QMMs!
                    xd3 = _embed_with_head(d_head, d_dim, _filter_draft_tok(d3_a), self.dt)[None]
                    _hd3, st3 = E.body_step_fused(layers_d, norm_fd, xd3, st2)
                    xd4 = _embed_with_head(d_head, d_dim, _filter_draft_tok(d1_b), self.dt)[None]
                    _hd4, st4 = E.body_step_fused(layers_d, norm_fd, xd4, st0)
                    probs_out = [p0, p1, p2] if stoch_v else []
                    return mx.stack([d1_a, d2_a, d3_a]), d1_b, probs_out, k3, [st0, st1, st2, st3, st4]

                cur_tok = t0
                cur_key = key_d
                cur_rec = recent
                toks_out = []
                probs_out = []
                st_by_m = []
                for _j in range(gamma):
                    xd = _embed_with_head(d_head, d_dim, _filter_draft_tok(cur_tok), self.dt)[None]
                    hd, cur_st = E.body_step_fused(layers_d, norm_fd, xd, cur_st)
                    st_by_m.append(cur_st)
                    lg_d = _logits_with_head(d_head, hd.astype(self.dt))[0]
                    cur_tok, p_d, cur_key, cur_rec = self._draft_pick(lg_d, cur_key, cur_rec, ban_v=ban_v)
                    toks_out.append(cur_tok)
                    if stoch_v:
                        probs_out.append(p_d)
                xd_last = _embed_with_head(d_head, d_dim, _filter_draft_tok(cur_tok), self.dt)[None]
                _hd_last, cur_st_last = E.body_step_fused(layers_d, norm_fd, xd_last, cur_st)
                st_by_m.append(cur_st_last)
                return mx.stack(toks_out), mx.array(-1, dtype=mx.int32), probs_out, cur_key, st_by_m

            def _compute_trunc(draft_toks, n_acc, stop_arr, keys_by_m, recs_by_m, key_out, rec_out):
                stop_hit = mx.array(0, dtype=mx.int32)
                spec_hit = mx.array(0, dtype=mx.int32)
                for k_i in range(1, n_main + 1):
                    dt_k = draft_toks[k_i - 1]
                    in_acc = k_i <= n_acc
                    not_hit = (stop_hit == 0) & (spec_hit == 0)
                    is_stop = mx.any(dt_k == stop_arr)
                    is_spec = (dt_k == 200022) | (dt_k == 200028) | (dt_k == 200029)
                    stop_hit = mx.where(in_acc & not_hit & is_stop, mx.array(k_i, dtype=mx.int32), stop_hit)
                    spec_hit = mx.where(in_acc & not_hit & (~is_stop) & is_spec, mx.array(k_i, dtype=mx.int32), spec_hit)
                commit_off = mx.where(stop_hit > 0, stop_hit - 1, mx.where(spec_hit > 0, spec_hit, n_acc))
                k_stk = mx.stack(keys_by_m)
                r_stk = mx.stack(recs_by_m)
                key_win = mx.where(stop_hit > 0, k_stk[mx.maximum(stop_hit - 1, 0)], mx.where(spec_hit > 0, k_stk[spec_hit], key_out))
                rec_win = mx.where(stop_hit > 0, r_stk[mx.maximum(stop_hit - 1, 0)], mx.where(spec_hit > 0, r_stk[spec_hit], rec_out))
                return stop_hit, spec_hit, commit_off, key_win, rec_win

            if k_exp == 0:
                def fused_round_big(t0, draft_key, ban_v, key, recent, stop_arr, *a):
                    bw, bs = a[:nwb], a[nwb : nwb + nsb]
                    dw, ds = a[nwb + nsb : nwb + nsb + nwd], a[nwb + nsb + nwd : nwb + nsb + nwd + nsd]
                    draft_toks, d1_b, probs_out, dk_out, d_st_by_m = _run_draft(t0, draft_key, recent, ban_v, dw, ds)
                    toks_m = mx.concatenate([t0[None], draft_toks, d1_b[None]], axis=0) if use_tree5 else mx.concatenate([t0[None], draft_toks], axis=0)
                    layers_b, norm_fb = E.layers_of(bw, Lb, bits_b, nlin_b)
                    if special_trained:
                        tok_b = mx.where(toks_m >= 200032, mx.array(198, dtype=mx.int32), toks_m)
                    elif pi_trained:
                        tok_b = mx.where(toks_m >= 200027, mx.array(198, dtype=mx.int32), toks_m)
                    else:
                        tok_b = mx.where((toks_m >= 200027) | ((toks_m >= 200019) & (toks_m <= 200024)), mx.array(198, dtype=mx.int32), toks_m)
                    xb_seq = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]
                    hb_seq, big_st_by_m = fn_verify_body(layers_b, norm_fb, xb_seq, [(bs[2 * i], bs[2 * i + 1]) for i in range(Lb)])
                    lg_seq = _logits_with_head(big_head, hb_seq[0].astype(self.dt))
                    lp_seq = lg_seq - mx.logsumexp(lg_seq, axis=-1, keepdims=True)

                    alive = mx.array(True)
                    n_acc = mx.array(0, dtype=mx.int32)
                    cur_key, cur_rec = key, recent
                    tok_next = mx.array(0, dtype=mx.int32)
                    key_out, rec_out = key, recent
                    keys_by_m = [cur_key]
                    recs_by_m = [cur_rec]
                    rej_0, k_rej_0, r_rej_0 = mx.array(-2, dtype=mx.int32), key, recent
                    for j in range(n_main):
                        pd_j = probs_out[j] if stoch_v else None
                        acc_j, rej_j, k_acc, r_acc, k_rej, r_rej = self._verify_pick(lp_seq[j], toks_m[j + 1], cur_key, cur_rec, p_draft=pd_j, ban_vec=ban_v)
                        if j == 0:
                            rej_0, k_rej_0, r_rej_0 = rej_j, k_rej, r_rej
                        was_alive = alive
                        n_acc = n_acc + (was_alive & acc_j).astype(mx.int32)
                        tok_next = mx.where(was_alive & (~acc_j), rej_j, tok_next)
                        key_out = mx.where(was_alive & (~acc_j), k_rej, key_out)
                        rec_out = mx.where(was_alive & (~acc_j), r_rej, rec_out)
                        alive = was_alive & acc_j
                        cur_key, cur_rec = k_acc, r_acc
                        keys_by_m.append(cur_key)
                        recs_by_m.append(cur_rec)
                    bonus_tok, bonus_key, bonus_rec = self._pick(lp_seq[n_main], cur_key, cur_rec, ban_vec=ban_v)
                    tok_next = mx.where(alive, bonus_tok, tok_next)
                    key_out = mx.where(alive, bonus_key, key_out)
                    rec_out = mx.where(alive, bonus_rec, rec_out)

                    stop_hit, spec_hit, commit_off, key_win, rec_win = _compute_trunc(draft_toks, n_acc, stop_arr, keys_by_m, recs_by_m, key_out, rec_out)
                    alt_tok_emitted = mx.array(-1, dtype=mx.int32)
                    if use_tree5:
                        alt_ok = (n_acc == 0) & (rej_0 == d1_b) & (~mx.any(d1_b == stop_arr)) & (d1_b != 200022) & (d1_b != 200028) & (d1_b != 200029)
                        alt_btok, alt_bkey, alt_brec = self._pick(lp_seq[4], k_rej_0, r_rej_0, ban_vec=ban_v)
                        commit_off = mx.where(alt_ok, mx.array(4, dtype=mx.int32), commit_off)
                        tok_next = mx.where(alt_ok, alt_btok, tok_next)
                        key_win = mx.where(alt_ok, alt_bkey, key_win)
                        rec_win = mx.where(alt_ok, alt_brec, rec_win)
                        alt_tok_emitted = mx.where(alt_ok, d1_b, alt_tok_emitted)
                    hb_win = hb_seq[:, commit_off, :]
                    b_win_flat = _select_states(big_st_by_m, commit_off, Lb)
                    d_win_flat = _select_states(d_st_by_m, commit_off, Ld)
                    return (n_acc, stop_hit, spec_hit, alt_tok_emitted, draft_toks, tok_next, dk_out, key_win, rec_win, hb_win, *b_win_flat, *d_win_flat)

                fn = mx.compile(fused_round_big)
                self._spec_fns[sig] = fn
                return fn

            Le, bits_e, nlin_e = est["L"], est["bits"], est["n_lin"]
            nwe = len(est["flat"])
            nse = 2 * Le
            nondiag_align_slots = self._exp_align_slots if has_nondiag_align else None
            dual_gate = self._dual_gate if use_gate else None
            call_greedy_on = bool(getattr(s, "call_greedy", False))
            wire_cut_c = 200032 if big_special_seed else (200027 if big_pi_seed else (200021 if pi_trained else 200019))
            tool_floor_c = (0.85 if self.seed_size in ("800m", "4b") else 0.72) if big_special_seed else (0.78 if self.seed_size in ("800m", "4b") else 0.65)

            def _set_tok_200021(vec, cond, new_val):
                delta_v = mx.where(cond, new_val - vec[200021], mx.array(0.0, dtype=E.F32))
                return vec.at[200021].add(delta_v)

            def _mix_one_pre(lp_seed, lp_exp, lp_top_exp, lp_math_exp, lp_rec_exp, w_pre, h_s, h_e, in_tool, panel_f, ban_v):
                ban_200021 = ban_v[200021]
                ban_200028 = ban_v[200028]
                w_s_t = panel_f[4]
                lw_seed_t, lw_exp_t = panel_f[5], panel_f[6]
                is_grounded_top = panel_f[7] > 0.5
                use_top_v2r11 = panel_f[8] > 0.5
                use_math_poe = panel_f[9] > 0.5
                has_recall = panel_f[10] > 0.5
                recall_gt_zero = panel_f[12] > 0.5
                is_math_tool_anchor = panel_f[13] > 0.5
                eff_tool_fl = panel_f[14]
                high_seed_post_tool = panel_f[15] > 0.5
                rec_seed_thr, rec_exp_thr, rec_grep_thr = panel_f[16], panel_f[17], panel_f[18]
                eff_veto_t, exp_cons_thr_t, w_cons_t = panel_f[19], panel_f[20], panel_f[21]
                in_structured = in_tool

                if post_grep_hit:
                    w_pg = mx.array(0.18, dtype=E.F32)
                    lm_pg = mx.logaddexp(mx.log(w_pg) + lp_seed, mx.log(1.0 - w_pg) + lp_top_exp)
                    if big_pi_seed:
                        veto_pg = (~in_structured) & (lp_seed[200021] < mx.array(-1.9 if big_special_seed else -1.8, dtype=E.F32))
                        veto_pg = veto_pg | (has_recall & (~in_structured) & (lp_rec_exp[200021] < mx.array(-4.0, dtype=E.F32)) & (lp_seed[200021] < mx.array(-0.5, dtype=E.F32)))
                        lm_pg = _set_tok_200021(lm_pg, veto_pg, mx.array(-12.0, dtype=E.F32))
                    return mx.concatenate([lm_pg[:wire_cut_c], lp_top_exp[wire_cut_c:]], axis=0)

                if big_pi_seed:
                    w_base = w_pre if dual_gate is not None else w_s_t
                    if clean_v7_gate:
                        w_eff_sv = self._clean_gate_eff_w(w_base, lp_seed, in_structured, ban_200021, ban_200028)
                        lm_mix = mx.logaddexp(mx.log(w_eff_sv) + lp_seed, mx.log(1.0 - w_eff_sv) + lp_exp)
                        cons_sv = (~in_structured) & (lp_seed[200021] >= mx.array(-2.6, dtype=E.F32)) & ((lp_exp[200021] + ban_200021) > mx.array(-0.15, dtype=E.F32))
                        tc_sv_val = mx.logaddexp(mx.log(mx.array(0.40, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.60, dtype=E.F32)) + lp_exp[200021])
                        lm_mix = _set_tok_200021(lm_mix, cons_sv, tc_sv_val)
                        veto_sv = (~in_structured) & (lp_seed[200021] < mx.array(-2.8, dtype=E.F32)) & (~((lp_exp[200021] + ban_200021) > mx.array(-0.02, dtype=E.F32)))
                        lm_mix = _set_tok_200021(lm_mix, veto_sv, mx.array(-12.0, dtype=E.F32))
                        return mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                    if anchor_tool and not big_special_seed:
                        w_anc = mx.array(0.04, dtype=E.F32)
                        lm_anc = mx.logaddexp(mx.log(w_anc) + lp_seed, mx.log(1.0 - w_anc) + lp_math_exp)
                        w_eff = mx.where(in_structured, mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32)), w_base)
                        lm_reg = mx.logaddexp(mx.log(w_eff) + lp_seed, mx.log(1.0 - w_eff) + lp_exp)
                        lm_mix = mx.where(in_tool, lm_anc, lm_reg)
                    else:
                        if big_special_seed:
                            seed_grep = (~in_structured) & (lp_seed[200028] > mx.array(-2.2, dtype=E.F32))
                            tool_consensus = (~in_structured) & (lp_seed[200021] >= eff_veto_t) & (
                                (lp_exp[200021] + ban_200021) > exp_cons_thr_t
                            )
                            top_exp_lp_tc = lp_top_exp[200021] + ban_200021
                            top_tool_grounded = is_grounded_top & (~in_structured) & (top_exp_lp_tc > mx.array(-0.80, dtype=E.F32)) & (
                                (lp_seed[200021] >= mx.array(-4.8, dtype=E.F32)) | (h_s > mx.array(1.30, dtype=E.F32))
                            )
                            w_base_eff = mx.where(high_seed_post_tool, mx.maximum(w_base, mx.array(0.88, dtype=E.F32)), w_base)
                            w_eff_scalar = mx.where(in_structured | seed_grep, mx.maximum(w_base_eff, eff_tool_fl), w_base_eff)
                            lp_prose_exp = mx.where(use_top_v2r11, lp_top_exp, lp_exp)
                            lp_lin_exp = mx.where(in_structured, lp_exp, lp_prose_exp)
                            lm_lin = mx.logaddexp(mx.log(w_eff_scalar) + lp_seed, mx.log(1.0 - w_eff_scalar) + lp_lin_exp)
                            tc_cons_val = mx.logaddexp(mx.log(w_cons_t) + lp_seed[200021], mx.log(1.0 - w_cons_t) + lp_lin_exp[200021])
                            lm_lin = _set_tok_200021(lm_lin, tool_consensus, tc_cons_val)
                            tc_top_val = mx.logaddexp(
                                mx.log(mx.array(0.12, dtype=E.F32)) + lp_seed[200021],
                                mx.log(mx.array(0.88, dtype=E.F32)) + lp_top_exp[200021],
                            )
                            lm_lin = _set_tok_200021(lm_lin, (~in_structured) & top_tool_grounded, tc_top_val)
                            w_poe = mx.clip((h_e + mx.array(0.06, dtype=E.F32)) / (h_s + h_e + mx.array(0.12, dtype=E.F32)), 0.46, 0.56)
                            lg_poe = w_poe * lp_seed + (1.0 - w_poe) * lp_exp
                            lm_poe = lg_poe - mx.logsumexp(lg_poe, axis=-1)
                            lm_mix = mx.where(use_math_poe & in_tool, lm_poe, lm_lin)
                        else:
                            top_tool_grounded = mx.array(False)
                            w_eff_s = mx.where(in_structured, mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32)), w_base)
                            lm_lin = mx.logaddexp(mx.log(w_eff_s) + lp_seed, mx.log(1.0 - w_eff_s) + lp_exp)
                            w_eff_tc = mx.maximum(w_base, mx.array(tool_floor_c, dtype=E.F32))
                            tc_lin_val = mx.logaddexp(mx.log(w_eff_tc) + lp_seed[200021], mx.log(1.0 - w_eff_tc) + lp_exp[200021])
                            lm_lin = _set_tok_200021(lm_lin, ~in_structured, tc_lin_val)
                            poe_fl = 0.58 if self.seed_size in ("800m", "4b") else 0.50
                            w_poe = mx.clip((h_e + mx.array(0.06, dtype=E.F32)) / (h_s + h_e + mx.array(0.10, dtype=E.F32)), poe_fl, 0.95)
                            lg_poe = w_poe * lp_seed + (1.0 - w_poe) * lp_exp
                            lm_poe = lg_poe - mx.logsumexp(lg_poe, axis=-1)
                            lm_mix = mx.where(in_tool, lm_poe, lm_lin)
                        veto_tool = (~in_structured) & (lp_seed[200021] < eff_veto_t) & (~top_tool_grounded)
                        rec_veto_cond = (
                            has_recall
                            & (~in_structured)
                            & (lp_rec_exp[200021] < rec_exp_thr)
                            & (lp_seed[200021] < rec_seed_thr)
                            & ((~recall_gt_zero) | (~top_tool_grounded))
                        )
                        veto_tool = veto_tool | rec_veto_cond
                        anchor_trig_tc = is_math_tool_anchor & (~in_structured) & (lp_seed[200021] <= mx.array(-2.5, dtype=E.F32)) & (
                            (lp_math_exp[200021] + ban_200021) > mx.array(-0.02, dtype=E.F32)
                        )
                        veto_tool = veto_tool & (~anchor_trig_tc)
                        lm_mix = _set_tok_200021(lm_mix, veto_tool, mx.array(-12.0, dtype=E.F32))
                        lm_mix = mx.where(anchor_trig_tc, lp_math_exp, lm_mix)
                    lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                    trig_grep = (
                        ((lp_exp[200028] + ban_200028) > mx.array(-1.05, dtype=E.F32))
                        | ((lp_top_exp[200028] + ban_200028) > mx.array(-0.75, dtype=E.F32))
                        | ((lp_rec_exp[200028] + ban_200028) > rec_grep_thr)
                    )
                    lp_best_grep = mx.where(lp_rec_exp[200028] > lp_top_exp[200028], lp_rec_exp, lp_top_exp)
                    lp_grep_src = mx.where(lp_best_grep[200028] > lp_exp[200028], lp_best_grep, lp_exp)
                    return mx.where(trig_grep, lp_grep_src, lm_mix)

                if dual_gate is not None:
                    lm_mix = mx.logaddexp(mx.log(w_pre) + lp_seed, mx.log(1.0 - w_pre) + lp_exp)
                else:
                    lm_mix = mx.logaddexp(lw_seed_t + lp_seed, lw_exp_t + lp_exp)
                lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                trig_grep = (lp_exp[200028] + ban_200028) > mx.array(-0.798508, dtype=E.F32)
                exp_top_is_tool = mx.argmax(lp_exp + ban_v) == mx.array(200021, dtype=mx.int32)
                trig_tool = exp_top_is_tool | ((lp_exp[200021] + ban_200021) > mx.array(-0.693147, dtype=E.F32))
                return mx.where(in_tool | trig_tool | trig_grep, lp_exp, lm_mix)

            def fused_round_dual(t0, draft_key, exp_logw, align_scale, align_bias, panel_f, panel_i, ban_v, key, recent, stop_arr, *a):
                bw, bs = a[:nwb], a[nwb : nwb + nsb]
                off_e = nwb + nsb
                ew, es = a[off_e : off_e + nwe], a[off_e + nwe : off_e + nwe + nse]
                off_d = off_e + nwe + nse
                dw, ds = a[off_d : off_d + nwd], a[off_d + nwd : off_d + nwd + nsd]

                draft_toks, d1_b, probs_out, dk_out, d_st_by_m = _run_draft(t0, draft_key, recent, ban_v, dw, ds)
                toks_m = mx.concatenate([t0[None], draft_toks, d1_b[None]], axis=0) if use_tree5 else mx.concatenate([t0[None], draft_toks], axis=0)

                layers_b, norm_fb = E.layers_of(bw, Lb, bits_b, nlin_b)
                if special_trained:
                    tok_b = mx.where(toks_m >= 200032, mx.array(198, dtype=mx.int32), toks_m)
                elif pi_trained:
                    tok_b = mx.where(toks_m >= 200027, mx.array(198, dtype=mx.int32), toks_m)
                else:
                    tok_b = mx.where((toks_m >= 200027) | ((toks_m >= 200019) & (toks_m <= 200024)), mx.array(198, dtype=mx.int32), toks_m)
                xb_seq = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]
                hb_seq, big_st_by_m = fn_verify_body(layers_b, norm_fb, xb_seq, [(bs[2 * i], bs[2 * i + 1]) for i in range(Lb)])

                layers_e, norm_fe = E.layers_of(ew, Le, bits_e, nlin_e)
                xe_seq = mx.broadcast_to(self.embed(toks_m)[None], (k_exp, M, self.d))
                he_seq, exp_st_by_m = fn_verify_body(layers_e, norm_fe, xe_seq, [(es[2 * i], es[2 * i + 1]) for i in range(Le)])

                align_arg = nondiag_align_slots if has_nondiag_align else {"scale": align_scale, "bias": align_bias}
                math_idx, rec_idx = panel_i[0], panel_i[1]
                h_mix_list = [fuse_experts_only_mx(self.combiner, self.weights, he_seq[:, m, :], align_arg, exp_logw)[0] for m in range(M)]
                h_exp_mix_seq = mx.stack(h_mix_list, axis=0)
                lg_seed_seq = _logits_with_head(big_head, hb_seq[0].astype(self.dt))
                lp_seed_seq = lg_seed_seq - mx.logsumexp(lg_seed_seq, axis=-1, keepdims=True)

                if clean_v7_gate:
                    lg_e = self.logits(h_exp_mix_seq.astype(self.dt))
                    lp_e = lg_e - mx.logsumexp(lg_e, axis=-1, keepdims=True)
                    lp_exp_seq = lp_top_seq = lp_math_seq = lp_rec_seq = lp_e
                elif eff_eh_mode == 0:
                    h_e_batch = mx.concatenate([h_exp_mix_seq, he_seq[0]], axis=0).astype(self.dt)
                    lg_e_all = self.logits(h_e_batch).reshape(2, M, -1)
                    lp_e_all = lg_e_all - mx.logsumexp(lg_e_all, axis=-1, keepdims=True)
                    lp_exp_seq, lp_top_seq = lp_e_all[0], lp_e_all[1]
                    lp_math_seq = lp_rec_seq = lp_top_seq
                elif eff_eh_mode == 1 and not big_special_seed:
                    h_e_batch = mx.concatenate([h_exp_mix_seq, he_seq[0], he_seq[math_idx]], axis=0).astype(self.dt)
                    lg_e_all = self.logits(h_e_batch).reshape(3, M, -1)
                    lp_e_all = lg_e_all - mx.logsumexp(lg_e_all, axis=-1, keepdims=True)
                    lp_exp_seq, lp_top_seq, lp_math_seq = lp_e_all[0], lp_e_all[1], lp_e_all[2]
                    lp_rec_seq = mx.where(rec_idx == math_idx, lp_math_seq, lp_top_seq)
                elif eff_eh_mode == 1 and big_special_seed:
                    # For 800m v7 (`big_special_seed=True`), `lp_math_seq` is unused (`is_math_tool_anchor=False`) — saves M x 200,064 logits!
                    h_e_batch = mx.concatenate([h_exp_mix_seq, he_seq[0]], axis=0).astype(self.dt)
                    lg_e_all = self.logits(h_e_batch).reshape(2, M, -1)
                    lp_e_all = lg_e_all - mx.logsumexp(lg_e_all, axis=-1, keepdims=True)
                    lp_exp_seq, lp_top_seq = lp_e_all[0], lp_e_all[1]
                    lp_math_seq = lp_rec_seq = lp_top_seq
                elif eff_eh_mode == 2 or (eff_eh_mode == 3 and big_special_seed):
                    h_e_batch = mx.concatenate([h_exp_mix_seq, he_seq[0], he_seq[rec_idx]], axis=0).astype(self.dt)
                    lg_e_all = self.logits(h_e_batch).reshape(3, M, -1)
                    lp_e_all = lg_e_all - mx.logsumexp(lg_e_all, axis=-1, keepdims=True)
                    lp_exp_seq, lp_top_seq, lp_rec_seq = lp_e_all[0], lp_e_all[1], lp_e_all[2]
                    lp_math_seq = lp_top_seq
                else:
                    h_e_batch = mx.concatenate([h_exp_mix_seq, he_seq[0], he_seq[math_idx], he_seq[rec_idx]], axis=0).astype(self.dt)
                    lg_e_all = self.logits(h_e_batch).reshape(4, M, -1)
                    lp_e_all = lg_e_all - mx.logsumexp(lg_e_all, axis=-1, keepdims=True)
                    lp_exp_seq, lp_top_seq, lp_math_seq, lp_rec_seq = lp_e_all[0], lp_e_all[1], lp_e_all[2], lp_e_all[3]

                if dual_gate is not None:
                    w_seq, hs_seq, he_ent_seq = dual_gate.predict_w_and_ent_batch(
                        lp_seed_seq, lp_exp_seq, panel_f[0], floor_w=panel_f[1], ceil_w=panel_f[3], conf_floor_w=panel_f[2]
                    )
                else:
                    w_seq = mx.broadcast_to(panel_f[4], (M,))
                    hs_seq = -mx.sum(mx.exp(lp_seed_seq) * lp_seed_seq, axis=-1)
                    he_ent_seq = -mx.sum(mx.exp(lp_exp_seq) * lp_exp_seq, axis=-1)

                alive = mx.array(True)
                n_acc = mx.array(0, dtype=mx.int32)
                cur_key, cur_rec = key, recent
                tok_next = mx.array(0, dtype=mx.int32)
                key_out, rec_out = key, recent
                keys_by_m = [cur_key]
                recs_by_m = [cur_rec]
                rej_0, k_rej_0, r_rej_0 = mx.array(-2, dtype=mx.int32), key, recent
                for j in range(n_main):
                    in_tool_j = (cur_rec[0] > 0) if call_greedy_on else mx.array(False)
                    lm_j = _mix_one_pre(lp_seed_seq[j], lp_exp_seq[j], lp_top_seq[j], lp_math_seq[j], lp_rec_seq[j], w_seq[j], hs_seq[j], he_ent_seq[j], in_tool_j, panel_f, ban_v)
                    pd_j = probs_out[j] if stoch_v else None
                    acc_j, rej_j, k_acc, r_acc, k_rej, r_rej = self._verify_pick(lm_j, toks_m[j + 1], cur_key, cur_rec, p_draft=pd_j, ban_vec=ban_v)
                    if j == 0:
                        rej_0, k_rej_0, r_rej_0 = rej_j, k_rej, r_rej
                    was_alive = alive
                    n_acc = n_acc + (was_alive & acc_j).astype(mx.int32)
                    tok_next = mx.where(was_alive & (~acc_j), rej_j, tok_next)
                    key_out = mx.where(was_alive & (~acc_j), k_rej, key_out)
                    rec_out = mx.where(was_alive & (~acc_j), r_rej, rec_out)
                    alive = was_alive & acc_j
                    cur_key, cur_rec = k_acc, r_acc
                    keys_by_m.append(cur_key)
                    recs_by_m.append(cur_rec)
                in_tool_b = (cur_rec[0] > 0) if call_greedy_on else mx.array(False)
                lm_b = _mix_one_pre(lp_seed_seq[n_main], lp_exp_seq[n_main], lp_top_seq[n_main], lp_math_seq[n_main], lp_rec_seq[n_main], w_seq[n_main], hs_seq[n_main], he_ent_seq[n_main], in_tool_b, panel_f, ban_v)
                bonus_tok, bonus_key, bonus_rec = self._pick(lm_b, cur_key, cur_rec, ban_vec=ban_v)
                tok_next = mx.where(alive, bonus_tok, tok_next)
                key_out = mx.where(alive, bonus_key, key_out)
                rec_out = mx.where(alive, bonus_rec, rec_out)

                stop_hit, spec_hit, commit_off, key_win, rec_win = _compute_trunc(draft_toks, n_acc, stop_arr, keys_by_m, recs_by_m, key_out, rec_out)
                alt_tok_emitted = mx.array(-1, dtype=mx.int32)
                if use_tree5:
                    alt_ok = (n_acc == 0) & (rej_0 == d1_b) & (~mx.any(d1_b == stop_arr)) & (d1_b != 200022) & (d1_b != 200028) & (d1_b != 200029)
                    in_tool_4 = (r_rej_0[0] > 0) if call_greedy_on else mx.array(False)
                    lm_4 = _mix_one_pre(lp_seed_seq[4], lp_exp_seq[4], lp_top_seq[4], lp_math_seq[4], lp_rec_seq[4], w_seq[4], hs_seq[4], he_ent_seq[4], in_tool_4, panel_f, ban_v)
                    alt_btok, alt_bkey, alt_brec = self._pick(lm_4, k_rej_0, r_rej_0, ban_vec=ban_v)
                    commit_off = mx.where(alt_ok, mx.array(4, dtype=mx.int32), commit_off)
                    tok_next = mx.where(alt_ok, alt_btok, tok_next)
                    key_win = mx.where(alt_ok, alt_bkey, key_win)
                    rec_win = mx.where(alt_ok, alt_brec, rec_win)
                    alt_tok_emitted = mx.where(alt_ok, d1_b, alt_tok_emitted)
                hb_win = hb_seq[:, commit_off, :]
                he_win = he_seq[:, commit_off, :]
                b_win_flat = _select_states(big_st_by_m, commit_off, Lb)
                e_win_flat = _select_states(exp_st_by_m, commit_off, Le)
                d_win_flat = _select_states(d_st_by_m, commit_off, Ld)
                return (n_acc, stop_hit, spec_hit, alt_tok_emitted, draft_toks, tok_next, dk_out, key_win, rec_win, hb_win, he_win, *b_win_flat, *e_win_flat, *d_win_flat)

            fn = mx.compile(fused_round_dual)
            self._spec_fns[sig] = fn
            return fn

        def _spec_sc_verify_fn(self, gamma: int = 3, post_grep_hit: bool = False):
            """Compiled exact speculative verifier when `self.sparse_cache` is active (`c_ids_m: int32[M, 16]`, `c_delta_m: float32[M, 16]`).
            100% bit-identical to single-token `with_sparse_cache=True` (`0.83365461` exact) while unlocking 105-145+ tok/s on post-tool turns!"""
            s = self.sampler
            bst = self._big_stack
            est = self._exp_stack
            k_exp = 0 if est is None else est["k"]
            use_gate = self._use_dual_gate()
            pi_trained = bool((self._big_meta or {}).get("pi_post_trained", False))
            special_trained = _has_trained_special_rows(self._big_meta)
            legacy_seed = bool((self._big_meta or {}).get("remote_legacy", False))
            big_pi_seed = pi_trained and ((self.seed_size in ("400m", "800m", "4b")) or (self._is_v10_clean_seed() and self.seed_size == "80m"))
            big_special_seed = big_pi_seed and special_trained and not legacy_seed
            clean_v7_gate = big_special_seed and self._clean_gate_enabled()
            has_nondiag_align = bool(
                self._exp_align_slots is not None
                and any(k in self._exp_align_slots for k in ("U", "V", "W"))
            )
            align_cache_key = id(self._exp_align_slots) if has_nondiag_align else None
            sig = (
                "spec_sc_verify_v1",
                gamma,
                post_grep_hit,
                clean_v7_gate,
                use_gate,
                pi_trained,
                special_trained,
                big_pi_seed,
                big_special_seed,
                self.seed_size,
                bst["L"],
                bst["bits"],
                k_exp,
                0 if est is None else est["bits"],
                self.weights,
                s.temperature,
                s.min_p,
                s.top_k,
                s.repetition_penalty,
                getattr(s, "frequency_penalty", 0.0),
                getattr(s, "presence_penalty", 0.0),
                id(self.combiner),
                align_cache_key,
                id(self._big_head),
                id(self._dual_gate),
                getattr(s, "call_greedy", False),
            )
            if sig in self._spec_fns:
                return self._spec_fns[sig]

            M = gamma + 1
            Lb, bits_b, nlin_b = bst["L"], bst["bits"], bst["n_lin"]
            nwb = len(bst["flat"])
            nsb = 2 * Lb
            big_head = self._big_head
            big_d = self._big_d
            stoch_v = False
            call_greedy_on = bool(getattr(s, "call_greedy", False))
            wire_cut_c = 200032 if big_special_seed else (200027 if big_pi_seed else (200021 if pi_trained else 200019))

            def _select_states(st_by_m, off_idx, n_layers):
                out_flat = []
                for l_i in range(n_layers):
                    c_win = st_by_m[0][l_i][0]
                    s_win = st_by_m[0][l_i][1]
                    for m_i in range(1, len(st_by_m)):
                        cond = off_idx == m_i
                        c_win = mx.where(cond, st_by_m[m_i][l_i][0], c_win)
                        s_win = mx.where(cond, st_by_m[m_i][l_i][1], s_win)
                    out_flat.append(c_win)
                    out_flat.append(s_win)
                return out_flat

            def _compute_trunc(draft_toks, n_acc, stop_arr, keys_by_m, recs_by_m, key_out, rec_out):
                stop_hit = mx.array(0, dtype=mx.int32)
                spec_hit = mx.array(0, dtype=mx.int32)
                for k_i in range(1, gamma + 1):
                    dt_k = draft_toks[k_i - 1]
                    in_acc = k_i <= n_acc
                    not_hit = (stop_hit == 0) & (spec_hit == 0)
                    is_stop = mx.any(dt_k == stop_arr)
                    is_spec = (dt_k == 200022) | (dt_k == 200028) | (dt_k == 200029)
                    stop_hit = mx.where(in_acc & not_hit & is_stop, mx.array(k_i, dtype=mx.int32), stop_hit)
                    spec_hit = mx.where(in_acc & not_hit & (~is_stop) & is_spec, mx.array(k_i, dtype=mx.int32), spec_hit)
                commit_off = mx.where(stop_hit > 0, stop_hit - 1, mx.where(spec_hit > 0, spec_hit, n_acc))
                k_stk = mx.stack(keys_by_m)
                r_stk = mx.stack(recs_by_m)
                key_win = mx.where(stop_hit > 0, k_stk[mx.maximum(stop_hit - 1, 0)], mx.where(spec_hit > 0, k_stk[spec_hit], key_out))
                rec_win = mx.where(stop_hit > 0, r_stk[mx.maximum(stop_hit - 1, 0)], mx.where(spec_hit > 0, r_stk[spec_hit], rec_out))
                return stop_hit, spec_hit, commit_off, key_win, rec_win

            if k_exp == 0:
                def verify_sc_big(toks_m, draft_probs, c_ids_m, c_delta_m, ban_v, key, recent, stop_arr, *a):
                    bw, bs = a[:nwb], a[nwb : nwb + nsb]
                    layers_b, norm_fb = E.layers_of(bw, Lb, bits_b, nlin_b)
                    if special_trained:
                        tok_b = mx.where(toks_m >= 200032, mx.array(198, dtype=mx.int32), toks_m)
                    elif pi_trained:
                        tok_b = mx.where(toks_m >= 200027, mx.array(198, dtype=mx.int32), toks_m)
                    else:
                        tok_b = mx.where((toks_m >= 200027) | ((toks_m >= 200019) & (toks_m <= 200024)), mx.array(198, dtype=mx.int32), toks_m)
                    xb_seq = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]
                    hb_seq, big_st_by_m = E.body_verify_m(layers_b, norm_fb, xb_seq, [(bs[2 * i], bs[2 * i + 1]) for i in range(Lb)])
                    lg_raw = _logits_with_head(big_head, hb_seq[0].astype(self.dt))
                    lp_list = []
                    for m_i in range(M):
                        lg_m = lg_raw[m_i].at[c_ids_m[m_i]].add(c_delta_m[m_i])
                        lp_list.append(lg_m - mx.logsumexp(lg_m, axis=-1))
                    alive = mx.array(True)
                    n_acc = mx.array(0, dtype=mx.int32)
                    cur_key, cur_rec = key, recent
                    tok_next = mx.array(0, dtype=mx.int32)
                    key_out, rec_out = key, recent
                    keys_by_m, recs_by_m = [cur_key], [cur_rec]
                    for j in range(gamma):
                        pd_j = draft_probs[j] if stoch_v else None
                        acc_j, rej_j, k_acc, r_acc, k_rej, r_rej = self._verify_pick(lp_list[j], toks_m[j + 1], cur_key, cur_rec, p_draft=pd_j, ban_vec=ban_v)
                        was_alive = alive
                        n_acc = n_acc + (was_alive & acc_j).astype(mx.int32)
                        tok_next = mx.where(was_alive & (~acc_j), rej_j, tok_next)
                        key_out = mx.where(was_alive & (~acc_j), k_rej, key_out)
                        rec_out = mx.where(was_alive & (~acc_j), r_rej, rec_out)
                        alive = was_alive & acc_j
                        cur_key, cur_rec = k_acc, r_acc
                        keys_by_m.append(cur_key); recs_by_m.append(cur_rec)
                    btok, bkey, brec = self._pick(lp_list[gamma], cur_key, cur_rec, ban_vec=ban_v)
                    tok_next = mx.where(alive, btok, tok_next)
                    key_out = mx.where(alive, bkey, key_out)
                    rec_out = mx.where(alive, brec, rec_out)
                    stop_hit, spec_hit, commit_off, key_win, rec_win = _compute_trunc(toks_m[1:], n_acc, stop_arr, keys_by_m, recs_by_m, key_out, rec_out)
                    hb_win = hb_seq[:, commit_off, :]
                    b_win_flat = _select_states(big_st_by_m, commit_off, Lb)
                    return (n_acc, stop_hit, spec_hit, commit_off, tok_next, key_win, rec_win, hb_win, *b_win_flat)

                fn = mx.compile(verify_sc_big)
                self._spec_fns[sig] = fn
                return fn

            Le, bits_e, nlin_e = est["L"], est["bits"], est["n_lin"]
            nwe = len(est["flat"])
            nse = 2 * Le
            nondiag_align_slots = self._exp_align_slots if has_nondiag_align else None
            dual_gate = self._dual_gate if use_gate else None

            def _set_tok_200021(vec, cond, new_val):
                delta_v = mx.where(cond, new_val - vec[200021], mx.array(0.0, dtype=E.F32))
                return vec.at[200021].add(delta_v)

            def _mix_sc_one(lp_seed, lp_exp, lp_top_exp, in_tool, panel_f, ban_v):
                ban_200021, ban_200028 = ban_v[200021], ban_v[200028]
                gate_lp, gate_fl, gate_cfl, gate_cl, w_s_t = panel_f[0], panel_f[1], panel_f[2], panel_f[3], panel_f[4]
                is_grounded_top = panel_f[7] > 0.5
                in_structured = in_tool
                if post_grep_hit:
                    w_pg = mx.array(0.18, dtype=E.F32)
                    lm_pg = mx.logaddexp(mx.log(w_pg) + lp_seed, mx.log(1.0 - w_pg) + lp_top_exp)
                    if big_pi_seed:
                        veto_pg = (~in_structured) & (lp_seed[200021] < mx.array(-1.9 if big_special_seed else -3.5, dtype=E.F32))
                        lm_pg = _set_tok_200021(lm_pg, veto_pg, mx.array(-12.0, dtype=E.F32))
                    return mx.concatenate([lm_pg[:wire_cut_c], lp_top_exp[wire_cut_c:]], axis=0)
                if dual_gate is not None:
                    w_dyn, h_s, _h_e = dual_gate.predict_w_and_ent_1d(lp_seed, lp_exp, gate_lp, floor_w=gate_fl, ceil_w=gate_cl, conf_floor_w=gate_cfl)
                else:
                    w_dyn = w_s_t
                    h_s = -mx.sum(mx.exp(lp_seed) * lp_seed)
                if clean_v7_gate:
                    w_eff_scv = self._clean_gate_eff_w(w_dyn, lp_seed, in_structured, ban_200021, ban_200028)
                    lm_clean_v = mx.logaddexp(mx.log(w_eff_scv) + lp_seed, mx.log(1.0 - w_eff_scv) + lp_exp)
                    return mx.concatenate([lm_clean_v[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                if big_pi_seed:
                    t_fl_sc = mx.where(is_grounded_top & (mx.array(self.seed_size in ("800m", "4b"))), mx.array(0.95, dtype=E.F32), mx.array(0.85 if self.seed_size in ("800m", "4b") else 0.72, dtype=E.F32))
                    w_dyn_in = mx.maximum(w_dyn, t_fl_sc)
                    if big_special_seed:
                        seed_grep_sc = lp_seed[200028] > mx.array(-2.2, dtype=E.F32)
                        w_dyn_out = mx.where(seed_grep_sc, mx.maximum(w_dyn, mx.array(0.85 if self.seed_size in ("800m", "4b") else 0.72, dtype=E.F32)), w_dyn)
                    else:
                        w_dyn_out = w_dyn
                    w_dyn = mx.where(in_structured, w_dyn_in, w_dyn_out)
                lm_mix = mx.logaddexp(mx.log(w_dyn) + lp_seed, mx.log(1.0 - w_dyn) + lp_exp)
                if big_pi_seed:
                    top_tool_grounded_m = is_grounded_top & (~in_structured) & ((lp_top_exp[200021] + ban_200021) > mx.array(-0.80, dtype=E.F32)) & (
                        (lp_seed[200021] >= mx.array(-4.8, dtype=E.F32)) | (h_s > mx.array(1.30, dtype=E.F32))
                    ) if big_special_seed else mx.array(False)
                    if big_special_seed:
                        tool_consensus_m = (~in_structured) & (lp_seed[200021] >= mx.array(-3.0, dtype=E.F32)) & (
                            (lp_exp[200021] + ban_200021) > mx.array(-0.15, dtype=E.F32)
                        )
                        tc_val = mx.logaddexp(mx.log(mx.array(0.40, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.60, dtype=E.F32)) + lp_exp[200021])
                        tc_top_val = mx.logaddexp(mx.log(mx.array(0.18, dtype=E.F32)) + lp_seed[200021], mx.log(mx.array(0.82, dtype=E.F32)) + lp_top_exp[200021])
                        lm_mix = _set_tok_200021(lm_mix, tool_consensus_m, tc_val)
                        lm_mix = _set_tok_200021(lm_mix, top_tool_grounded_m, tc_top_val)
                    veto_tc = (~in_structured) & (lp_seed[200021] < mx.array(-3.0 if big_special_seed else -3.5, dtype=E.F32)) & (~top_tool_grounded_m)
                    lm_mix = _set_tok_200021(lm_mix, veto_tc, mx.array(-12.0, dtype=E.F32))
                lm_mix = mx.concatenate([lm_mix[:wire_cut_c], lp_exp[wire_cut_c:]], axis=0)
                trig_grep = ((lp_exp[200028] + ban_200028) > mx.array(-0.798508, dtype=E.F32)) | (
                    (lp_top_exp[200028] + ban_200028) > mx.array(-0.510826, dtype=E.F32)
                )
                if big_pi_seed:
                    return mx.where(trig_grep, mx.where(lp_top_exp[200028] > lp_exp[200028], lp_top_exp, lp_exp), lm_mix)
                exp_top_is_tool = mx.argmax(lp_exp + ban_v) == mx.array(200021, dtype=mx.int32)
                trig_tool = exp_top_is_tool | ((lp_exp[200021] + ban_200021) > mx.array(-0.693147, dtype=E.F32))
                return mx.where(in_tool | trig_tool | trig_grep, lp_exp, lm_mix)

            def verify_sc_dual(toks_m, draft_probs, c_ids_m, c_delta_m, exp_logw, align_scale, align_bias, panel_f, ban_v, key, recent, stop_arr, *a):
                bw, bs = a[:nwb], a[nwb : nwb + nsb]
                off_e = nwb + nsb
                ew, es = a[off_e : off_e + nwe], a[off_e + nwe : off_e + nwe + nse]
                layers_b, norm_fb = E.layers_of(bw, Lb, bits_b, nlin_b)
                if special_trained:
                    tok_b = mx.where(toks_m >= 200032, mx.array(198, dtype=mx.int32), toks_m)
                elif pi_trained:
                    tok_b = mx.where(toks_m >= 200027, mx.array(198, dtype=mx.int32), toks_m)
                else:
                    tok_b = mx.where((toks_m >= 200027) | ((toks_m >= 200019) & (toks_m <= 200024)), mx.array(198, dtype=mx.int32), toks_m)
                xb_seq = _embed_with_head(big_head, big_d, tok_b, self.dt)[None]
                hb_seq, big_st_by_m = E.body_verify_m(layers_b, norm_fb, xb_seq, [(bs[2 * i], bs[2 * i + 1]) for i in range(Lb)])

                layers_e, norm_fe = E.layers_of(ew, Le, bits_e, nlin_e)
                xe_seq = mx.broadcast_to(self.embed(toks_m)[None], (k_exp, M, self.d))
                he_seq, exp_st_by_m = E.body_verify_m(layers_e, norm_fe, xe_seq, [(es[2 * i], es[2 * i + 1]) for i in range(Le)])

                align_arg = nondiag_align_slots if has_nondiag_align else {"scale": align_scale, "bias": align_bias}
                h_mix_list = [fuse_experts_only_mx(self.combiner, self.weights, he_seq[:, m, :], align_arg, exp_logw)[0] for m in range(M)]
                h_exp_mix_seq = mx.stack(h_mix_list, axis=0)
                lg_seed_raw = _logits_with_head(big_head, hb_seq[0].astype(self.dt))
                h_e_batch = mx.concatenate([h_exp_mix_seq, he_seq[0]], axis=0).astype(self.dt)
                lg_e_raw = self.logits(h_e_batch).reshape(2, M, -1)

                lp_seed_list, lp_exp_list, lp_top_list = [], [], []
                for m_i in range(M):
                    lgs_m = lg_seed_raw[m_i].at[c_ids_m[m_i]].add(c_delta_m[m_i])
                    lge_m = lg_e_raw[:, m_i, :].at[:, c_ids_m[m_i]].add(c_delta_m[m_i][None, :])
                    lp_seed_list.append(lgs_m - mx.logsumexp(lgs_m, axis=-1))
                    lpe_m = lge_m - mx.logsumexp(lge_m, axis=-1, keepdims=True)
                    lp_exp_list.append(lpe_m[0])
                    lp_top_list.append(lpe_m[1])

                alive = mx.array(True)
                n_acc = mx.array(0, dtype=mx.int32)
                cur_key, cur_rec = key, recent
                tok_next = mx.array(0, dtype=mx.int32)
                key_out, rec_out = key, recent
                keys_by_m, recs_by_m = [cur_key], [cur_rec]
                for j in range(gamma):
                    in_tool_j = (cur_rec[0] > 0) if call_greedy_on else mx.array(False)
                    lm_j = _mix_sc_one(lp_seed_list[j], lp_exp_list[j], lp_top_list[j], in_tool_j, panel_f, ban_v)
                    pd_j = draft_probs[j] if stoch_v else None
                    acc_j, rej_j, k_acc, r_acc, k_rej, r_rej = self._verify_pick(lm_j, toks_m[j + 1], cur_key, cur_rec, p_draft=pd_j, ban_vec=ban_v)
                    was_alive = alive
                    n_acc = n_acc + (was_alive & acc_j).astype(mx.int32)
                    tok_next = mx.where(was_alive & (~acc_j), rej_j, tok_next)
                    key_out = mx.where(was_alive & (~acc_j), k_rej, key_out)
                    rec_out = mx.where(was_alive & (~acc_j), r_rej, rec_out)
                    alive = was_alive & acc_j
                    cur_key, cur_rec = k_acc, r_acc
                    keys_by_m.append(cur_key); recs_by_m.append(cur_rec)
                in_tool_b = (cur_rec[0] > 0) if call_greedy_on else mx.array(False)
                lm_b = _mix_sc_one(lp_seed_list[gamma], lp_exp_list[gamma], lp_top_list[gamma], in_tool_b, panel_f, ban_v)
                btok, bkey, brec = self._pick(lm_b, cur_key, cur_rec, ban_vec=ban_v)
                tok_next = mx.where(alive, btok, tok_next)
                key_out = mx.where(alive, bkey, key_out)
                rec_out = mx.where(alive, brec, rec_out)

                stop_hit, spec_hit, commit_off, key_win, rec_win = _compute_trunc(toks_m[1:], n_acc, stop_arr, keys_by_m, recs_by_m, key_out, rec_out)
                hb_win = hb_seq[:, commit_off, :]
                he_win = he_seq[:, commit_off, :]
                b_win_flat = _select_states(big_st_by_m, commit_off, Lb)
                e_win_flat = _select_states(exp_st_by_m, commit_off, Le)
                return (n_acc, stop_hit, spec_hit, commit_off, tok_next, key_win, rec_win, hb_win, he_win, *b_win_flat, *e_win_flat)

            fn = mx.compile(verify_sc_dual)
            self._spec_fns[sig] = fn
            return fn

        def _unpack_dual_advance(self, out_tail) -> None:
            Lb = self._big_stack["L"]
            nsb = 2 * Lb
            self._big_h = out_tail[0]
            self.h = self._big_h
            b_flat = out_tail[1 : 1 + nsb]
            self._big_states = [(b_flat[2 * i], b_flat[2 * i + 1]) for i in range(Lb)]
            if self._exp_stack is not None:
                Le = self._exp_stack["L"]
                self._exp_h = out_tail[1 + nsb]
                e_flat = out_tail[2 + nsb : 2 + nsb + 2 * Le]
                self._exp_states = [(e_flat[2 * i], e_flat[2 * i + 1]) for i in range(Le)]

        def _draw_first(self):
            if not self.is_dual_width:
                return super()._draw_first()
            if self.sampler.call_greedy:
                inside, (a, b) = 0, self.sampler.call_tokens
                for t in reversed(self.tokens[-4096:]):
                    if t == b:
                        break
                    if t == a:
                        inside = 1
                        break
                self.recent = mx.concatenate([mx.array([inside], dtype=mx.int32), self.recent[1:]])
            in_call_now = bool(self.sampler.call_greedy and int(self.recent[0].item()) > 0)
            if not in_call_now:
                self._anchor_in_tool = False
            in_grep_now = self._is_inside_open_grep()
            post_grep_now = (not in_grep_now) and self._has_nonempty_grep_in_current_turn()
            after_tr_now = self._is_after_tool_result()
            is_recipe_now = self._is_recipe_turn()
            has_sc = self.sparse_cache is not None
            c_ids_16, c_delta_16 = self._pack_sparse_cache_16(self.tokens) if has_sc else (self._sc_zero_ids, self._sc_zero_delta)
            if self._exp_stack is None:
                tok, self.key, self.recent = self._dual_fn("first", with_sparse_cache=has_sc)(
                    self._big_h, c_ids_16, c_delta_16, self.ban, self.key, self.recent
                )
            else:
                a_scale, a_bias = self._exp_align_tensors()
                panel_f, panel_i = self._panel_tensors(after_tr_now, is_recipe_now)
                tok, self.key, self.recent = self._dual_fn(
                    "first",
                    in_grep=in_grep_now,
                    post_grep_hit=post_grep_now,
                    anchor_tool=self._anchor_in_tool,
                    after_tool_res=after_tr_now,
                    is_recipe=is_recipe_now,
                    with_sparse_cache=has_sc,
                )(self._big_h, self._exp_h, self._exp_logw, a_scale, a_bias, panel_f, panel_i, c_ids_16, c_delta_16, self.ban, self.key, self.recent)
            mx.async_eval(tok, self.key, self.recent)
            return tok

        def _consume(self, t: int) -> None:
            if not self.is_dual_width:
                super()._consume(t)
                return
            self.tokens.append(t)
            self.scored.add(len(self.tokens) - 1)
            if self.window_start(self.pos) != self.win_start:
                self._at_boundary()
            else:
                out = self._dual_fn("advance")(mx.array(t, dtype=mx.int32), *self._flat_dual_args())
                self._unpack_dual_advance(out)
                mx.eval(
                    self._big_h,
                    self._big_states,
                    *([self._exp_h, self._exp_states] if self._exp_stack is not None else []),
                )
                self.reroute()

        def generate(self, max_new: int = 512, stop: Sequence[int] = (), turn_start: bool = True) -> Iterator[int]:
            if not self.is_dual_width:
                yield from super().generate(max_new=max_new, stop=stop, turn_start=turn_start)
                return
            assert self._big_h is not None, "feed a prompt first"
            stop_set = set(int(s) for s in stop)
            if self.route_due(self.pos, turn_start):
                self.reroute(turn_start)
            in_grep_gen = self._is_inside_open_grep()
            post_grep_gen = (not in_grep_gen) and self._has_nonempty_grep_in_current_turn()
            after_tr_gen = self._is_after_tool_result()
            is_recipe_gen = self._is_recipe_turn()
            tok = self._draw_first()
            mx.eval(tok)

            def _resolve_loop_state():
                has_sc = self.sparse_cache is not None
                if self._exp_stack is None:
                    adv_f = self._dual_fn("advance")
                    first_f = self._dual_fn("first", with_sparse_cache=has_sc)
                    step_f = self._dual_fn("step", with_sparse_cache=False)
                    return has_sc, adv_f, first_f, step_f, None, None, None, None
                a_sc, a_bi = self._exp_align_tensors()
                pf, pi = self._panel_tensors(after_tr_gen, is_recipe_gen)
                adv_f = self._dual_fn("advance")
                first_f = self._dual_fn(
                    "first",
                    in_grep=in_grep_gen,
                    post_grep_hit=post_grep_gen,
                    anchor_tool=self._anchor_in_tool,
                    after_tool_res=after_tr_gen,
                    is_recipe=is_recipe_gen,
                    with_sparse_cache=has_sc,
                )
                step_f = self._dual_fn(
                    "step",
                    in_grep=in_grep_gen,
                    post_grep_hit=post_grep_gen,
                    anchor_tool=self._anchor_in_tool,
                    after_tool_res=after_tr_gen,
                    is_recipe=is_recipe_gen,
                    with_sparse_cache=False,
                )
                return has_sc, adv_f, first_f, step_f, a_sc, a_bi, pf, pi

            has_sc, adv_fn, first_sc_fn, step_fn, a_scale, a_bias, panel_f, panel_i = _resolve_loop_state()
            Lb = self._big_stack["L"]
            nsb = 2 * Lb
            Le = self._exp_stack["L"] if self._exp_stack is not None else 0
            nse = 2 * Le

            # Phase 2 speculative decoding setup (now ALSO active on `sparse_cache` post-tool turns AND `post_grep_hit` tape turns!)
            spec_ready = self._spec_enabled() and (not in_grep_gen) and self._ensure_spec_drafter()
            spec_base_gamma = max(2, min(8, int(self._spec_gamma)))
            use_tree5_cfg = os.environ.get("MAMBANEST_SPEC_TREE", "0") == "1"
            if turn_start or not hasattr(self, "_spec_ewma_acc"):
                self._spec_ewma_acc = 0.78
                self._spec_cooldown_rem = 0
                self._spec_backoff = 24
            cur_gamma = spec_base_gamma if (not self._spec_adaptive or self._spec_ewma_acc >= 0.58) else 2
            spec_cooldown = 0 if turn_start else int(getattr(self, "_spec_cooldown_rem", 0))
            draft_key = mx.random.split(self.key)[0] if spec_ready else self.key
            stop_pad = (list(stop_set)[:4] + [-1, -1, -1, -1])[:4]
            stop_arr = mx.array(stop_pad, dtype=mx.int32)
            def _cur_eh_mode():
                if self._exp_stack is None:
                    return 0
                ms = 0
                rs = 0
                for sl_i in range(1, len(self.members)):
                    if self.members[sl_i] == "pi81m-v2r11-human-chat-math":
                        ms = sl_i - 1
                    if self.members[sl_i] == "pi81m-v2r11-memgpt-persona-recall":
                        rs = sl_i - 1
                if ms == 0 and rs == 0:
                    return 0
                if ms > 0 and (rs == 0 or rs == ms):
                    return 1
                if rs > 0 and ms == 0:
                    return 2
                return 3
            n = 0
            t_last = time.perf_counter()
            while n < max_new:
                if self._boundary(self.pos + 1):
                    t = int(tok.item())
                    n += 1
                    self._count(t_last)
                    t_last = time.perf_counter()
                    yield t
                    if t in stop_set or n >= max_new:
                        if t not in stop_set:
                            self._consume(t)
                        return
                    self._consume(t)
                    in_grep_gen = self._is_inside_open_grep()
                    post_grep_gen = (not in_grep_gen) and self._has_nonempty_grep_in_current_turn()
                    after_tr_gen = self._is_after_tool_result()
                    is_recipe_gen = self._is_recipe_turn()
                    tok = self._draw_first()
                    mx.eval(tok)
                    t_last = time.perf_counter()
                    has_sc, adv_fn, first_sc_fn, step_fn, a_scale, a_bias, panel_f, panel_i = _resolve_loop_state()
                    continue

                eff_step_span = 3 if (has_sc or (cur_gamma == 4 and use_tree5_cfg)) else cur_gamma
                can_spec = False
                if spec_ready and spec_cooldown <= 0 and (not in_grep_gen) and ((max_new - n) > eff_step_span):
                    bnd_clear = True
                    p0 = self.pos
                    for step_chk in range(1, eff_step_span + 2):
                        if self._boundary(p0 + step_chk):
                            bnd_clear = False
                            break
                    can_spec = bnd_clear
                elif spec_cooldown > 0:
                    spec_cooldown -= 1
                    self._spec_cooldown_rem = spec_cooldown

                if can_spec:
                    if self._draft_states is None or self._draft_pos != len(self.tokens) or self._draft_win_start != self.win_start:
                        self._sync_drafter()
                        t_last = time.perf_counter()
                    t0_val = int(tok.item())
                    if t0_val in stop_set:
                        n += 1
                        self._count(t_last)
                        yield t0_val
                        return
                    if t0_val not in (200022, 200028, 200029):
                        use_k4_draft = (self._spec_drafter_mode == "80m_k4") and (self._exp_stack is not None) and (not has_sc) and (not post_grep_gen)
                        Ld = self._draft_stack["L"]
                        nsd = 2 * Ld
                        if has_sc and not use_k4_draft:
                            # Exact speculative decoding WITH sparse_cache (unlocks 105-145+ tok/s on post-tool replies!)
                            g_sc = 3
                            t_r0 = time.perf_counter()
                            d_args = [*self._draft_stack["flat"], *[t for p in self._draft_states for t in p]]
                            d_out = self._spec_draft_fn(g_sc, shared_k4=False)(tok, draft_key, self.recent, self.ban, *d_args)
                            draft_toks, draft_probs, draft_key = d_out[0], d_out[1], d_out[2]
                            d_flat = d_out[3 : 3 + g_sc * nsd]
                            mx.eval(draft_toks)
                            d_list = [int(x) for x in draft_toks.tolist()]
                            # Evaluate CPU sparse_cache across all 4 candidate prefixes (~0.1 ms total!)
                            pref = list(self.tokens) + [t0_val]
                            c_ids_rows, c_del_rows = [], []
                            for m_i in range(g_sc + 1):
                                cid_16, cdl_16 = self._pack_sparse_cache_16(pref)
                                c_ids_rows.append(cid_16)
                                c_del_rows.append(cdl_16)
                                if m_i < g_sc:
                                    pref.append(d_list[m_i])
                            c_ids_m = mx.stack(c_ids_rows, axis=0)
                            c_delta_m = mx.stack(c_del_rows, axis=0)
                            toks_m = mx.concatenate([tok[None], draft_toks], axis=0)
                            sc_vfn = self._spec_sc_verify_fn(g_sc, post_grep_hit=post_grep_gen)
                            if self._exp_stack is None:
                                big_args = [*self._big_stack["flat"], *[t for p in self._big_states for t in p]]
                                v_out = sc_vfn(toks_m, draft_probs, c_ids_m, c_delta_m, self.ban, self.key, self.recent, stop_arr, *big_args)
                                n_acc_mx, stop_hit_mx, spec_hit_mx, commit_off_mx, tok_next, key_win, rec_win, hb_win = v_out[:8]
                                b_win = v_out[8 : 8 + nsb]
                                he_win, e_win = None, None
                            else:
                                v_out = sc_vfn(
                                    toks_m, draft_probs, c_ids_m, c_delta_m, self._exp_logw, a_scale, a_bias, panel_f,
                                    self.ban, self.key, self.recent, stop_arr, *self._flat_dual_args(),
                                )
                                n_acc_mx, stop_hit_mx, spec_hit_mx, commit_off_mx, tok_next, key_win, rec_win, hb_win, he_win = v_out[:9]
                                b_win = v_out[9 : 9 + nsb]
                                e_win = v_out[9 + nsb : 9 + nsb + nse]
                            mx.eval(n_acc_mx, stop_hit_mx, spec_hit_mx, commit_off_mx)
                            t_r1 = time.perf_counter()
                            a = int(n_acc_mx.item())
                            stop_hit_idx = int(stop_hit_mx.item())
                            special_hit_idx = int(spec_hit_mx.item())
                            c_off = int(commit_off_mx.item())
                            self._spec_stats["rounds"] += 1
                            self._spec_stats["drafted"] += g_sc
                            self._spec_stats["accepted"] += a
                            self._spec_stats["verify_s"] += t_r1 - t_r0

                            self._big_states = [(b_win[2 * i], b_win[2 * i + 1]) for i in range(Lb)]
                            self._big_h = hb_win
                            self.h = hb_win
                            if self._exp_stack is not None and e_win is not None and he_win is not None:
                                self._exp_states = [(e_win[2 * i], e_win[2 * i + 1]) for i in range(Le)]
                                self._exp_h = he_win
                            if c_off < g_sc:
                                d_sl = d_flat[c_off * nsd : (c_off + 1) * nsd]
                                self._draft_states = [(d_sl[2 * i], d_sl[2 * i + 1]) for i in range(Ld)]
                            else:
                                d_prev_sl = d_flat[(g_sc - 1) * nsd : g_sc * nsd]
                                adv1_out = self._spec_draft_adv1_fn()(
                                    mx.array(d_list[c_off - 1], dtype=mx.int32),
                                    *self._draft_stack["flat"],
                                    *d_prev_sl,
                                )
                                self._draft_states = [(adv1_out[2 * i], adv1_out[2 * i + 1]) for i in range(Ld)]
                            self.key, self.recent = key_win, rec_win

                            if stop_hit_idx >= 1:
                                consumed = [t0_val] + d_list[: stop_hit_idx - 1]
                                for tk_c in consumed:
                                    self.tokens.append(tk_c)
                                    self.scored.add(len(self.tokens) - 1)
                                self._draft_pos = len(self.tokens)
                                emitted_all = consumed + [d_list[stop_hit_idx - 1]]
                                n += len(emitted_all)
                                self.stats["decode_tokens"] += len(emitted_all)
                                self.stats["decode_seconds"] += time.perf_counter() - t_last
                                for tk_y in emitted_all:
                                    yield tk_y
                                return

                            if special_hit_idx >= 1:
                                consumed = [t0_val] + d_list[:special_hit_idx]
                                for tk_c in consumed:
                                    self.tokens.append(tk_c)
                                    self.scored.add(len(self.tokens) - 1)
                                self._draft_pos = len(self.tokens)
                                if d_list[special_hit_idx - 1] == 200022:
                                    self._anchor_in_tool = False
                                in_grep_gen = self._is_inside_open_grep()
                                post_grep_gen = (not in_grep_gen) and self._has_nonempty_grep_in_current_turn()
                                n += len(consumed)
                                self.stats["decode_tokens"] += len(consumed)
                                self.stats["decode_seconds"] += time.perf_counter() - t_last
                                t_last = time.perf_counter()
                                has_sc, adv_fn, first_sc_fn, step_fn, a_scale, a_bias, panel_f, panel_i = _resolve_loop_state()
                                if n < max_new:
                                    tok = self._draw_first()
                                for tk_y in consumed:
                                    yield tk_y
                                continue

                            emitted = [t0_val] + d_list[:a]
                            for tk_c in emitted:
                                self.tokens.append(tk_c)
                                self.scored.add(len(self.tokens) - 1)
                            self._draft_pos = len(self.tokens)
                            tok = tok_next
                            round_dt = time.perf_counter() - t_last
                            if self._spec_adaptive:
                                self._spec_ewma_acc = 0.65 * self._spec_ewma_acc + 0.35 * (float(a) / float(g_sc))
                                if self._spec_ewma_acc < 0.34:
                                    spec_cooldown = 12
                                    self._spec_cooldown_rem = 12
                                    self._spec_ewma_acc = 0.45
                            n += len(emitted)
                            self.stats["decode_tokens"] += len(emitted)
                            self.stats["decode_seconds"] += round_dt
                            t_last = time.perf_counter()
                            for tk_y in emitted:
                                yield tk_y
                            continue

                        g = cur_gamma
                        M = g + 1
                        if not use_k4_draft:
                            # Fast fused single-graph Tree-5 (when g==4) or linear round!
                            t_r0 = time.perf_counter()
                            d_args = [*self._draft_stack["flat"], *[t for p in self._draft_states for t in p]]
                            r_fn = self._spec_round_fn(g, anchor_tool=self._anchor_in_tool, exp_head_mode=_cur_eh_mode(), post_grep_hit=post_grep_gen)
                            if self._exp_stack is None:
                                big_args = [*self._big_stack["flat"], *[t for p in self._big_states for t in p]]
                                r_out = r_fn(tok, draft_key, self.ban, self.key, self.recent, stop_arr, *big_args, *d_args)
                                n_acc_mx, stop_hit_mx, spec_hit_mx, alt_tok_mx, draft_toks, tok_next, draft_key, key_win, rec_win, hb_win = r_out[:10]
                                b_win = r_out[10 : 10 + nsb]
                                d_win = r_out[10 + nsb : 10 + nsb + nsd]
                                he_win, e_win = None, None
                            else:
                                r_out = r_fn(
                                    tok, draft_key, self._exp_logw, a_scale, a_bias, panel_f, panel_i, self.ban, self.key, self.recent, stop_arr,
                                    *self._flat_dual_args(), *d_args,
                                )
                                n_acc_mx, stop_hit_mx, spec_hit_mx, alt_tok_mx, draft_toks, tok_next, draft_key, key_win, rec_win, hb_win, he_win = r_out[:11]
                                b_win = r_out[11 : 11 + nsb]
                                e_win = r_out[11 + nsb : 11 + nsb + nse]
                                d_win = r_out[11 + nsb + nse : 11 + nsb + nse + nsd]
                            mx.eval(n_acc_mx, stop_hit_mx, spec_hit_mx, alt_tok_mx, draft_toks)
                            t_r1 = time.perf_counter()
                            a = int(n_acc_mx.item())
                            stop_hit_idx = int(stop_hit_mx.item())
                            special_hit_idx = int(spec_hit_mx.item())
                            alt_tok_val = int(alt_tok_mx.item())
                            d_list = [int(x) for x in draft_toks.tolist()]
                            n_drafted_r = 3 if (g == 4 and use_tree5_cfg) else g
                            n_acc_eff = 1 if alt_tok_val >= 0 else a
                            self._spec_stats["rounds"] += 1
                            self._spec_stats["drafted"] += n_drafted_r
                            self._spec_stats["accepted"] += n_acc_eff
                            self._spec_stats["verify_s"] += t_r1 - t_r0

                            self._big_states = [(b_win[2 * i], b_win[2 * i + 1]) for i in range(Lb)]
                            self._big_h = hb_win
                            self.h = hb_win
                            if self._exp_stack is not None and e_win is not None and he_win is not None:
                                self._exp_states = [(e_win[2 * i], e_win[2 * i + 1]) for i in range(Le)]
                                self._exp_h = he_win
                            self._draft_states = [(d_win[2 * i], d_win[2 * i + 1]) for i in range(Ld)]
                            self.key, self.recent = key_win, rec_win

                            if stop_hit_idx >= 1:
                                consumed = [t0_val] + d_list[: stop_hit_idx - 1]
                                for tk_c in consumed:
                                    self.tokens.append(tk_c)
                                    self.scored.add(len(self.tokens) - 1)
                                self._draft_pos = len(self.tokens)
                                emitted_all = consumed + [d_list[stop_hit_idx - 1]]
                                n += len(emitted_all)
                                self.stats["decode_tokens"] += len(emitted_all)
                                self.stats["decode_seconds"] += time.perf_counter() - t_last
                                for tk_y in emitted_all:
                                    yield tk_y
                                return

                            if special_hit_idx >= 1:
                                consumed = [t0_val] + d_list[:special_hit_idx]
                                for tk_c in consumed:
                                    self.tokens.append(tk_c)
                                    self.scored.add(len(self.tokens) - 1)
                                self._draft_pos = len(self.tokens)
                                if d_list[special_hit_idx - 1] == 200022:
                                    self._anchor_in_tool = False
                                in_grep_gen = self._is_inside_open_grep()
                                post_grep_gen = (not in_grep_gen) and self._has_nonempty_grep_in_current_turn()
                                n += len(consumed)
                                self.stats["decode_tokens"] += len(consumed)
                                self.stats["decode_seconds"] += time.perf_counter() - t_last
                                t_last = time.perf_counter()
                                has_sc, adv_fn, first_sc_fn, step_fn, a_scale, a_bias, panel_f, panel_i = _resolve_loop_state()
                                if n < max_new:
                                    tok = self._draw_first()
                                for tk_y in consumed:
                                    yield tk_y
                                continue

                            emitted = [t0_val, alt_tok_val] if alt_tok_val >= 0 else ([t0_val] + d_list[:a])
                            for tk_c in emitted:
                                self.tokens.append(tk_c)
                                self.scored.add(len(self.tokens) - 1)
                            self._draft_pos = len(self.tokens)
                            tok = tok_next
                            round_dt = time.perf_counter() - t_last
                            if self._spec_adaptive:
                                r_acc = float(n_acc_eff) / float(n_drafted_r)
                                self._spec_ewma_acc = 0.65 * self._spec_ewma_acc + 0.35 * r_acc
                                if r_acc >= 0.75:
                                    self._spec_backoff = 24
                                if self._spec_ewma_acc >= 0.58:
                                    cur_gamma = spec_base_gamma
                                elif self._spec_ewma_acc >= 0.42:
                                    cur_gamma = 2
                                else:
                                    cd_len = int(getattr(self, "_spec_backoff", 24))
                                    spec_cooldown = cd_len
                                    self._spec_cooldown_rem = cd_len
                                    self._spec_backoff = min(48, cd_len * 2)
                                    self._spec_ewma_acc = 0.46
                                    cur_gamma = 2
                            n += len(emitted)
                            self.stats["decode_tokens"] += len(emitted)
                            self.stats["decode_seconds"] += round_dt
                            t_last = time.perf_counter()
                            for tk_y in emitted:
                                yield tk_y
                            continue

                        t_d0 = time.perf_counter()
                        if use_k4_draft:
                            k4st = self._ensure_draft_k4_stack()
                            k4_states = [
                                (mx.concatenate([dc, ec], axis=0), mx.concatenate([ds, es], axis=0))
                                for (dc, ds), (ec, es) in zip(self._draft_states, self._exp_states)
                            ]
                            d_out = self._spec_draft_fn(g, shared_k4=True)(
                                tok, draft_key, self.recent, self.ban, *k4st["flat"], *[t for p in k4_states for t in p]
                            )
                            draft_toks, draft_probs, draft_key, he_seq = d_out[0], d_out[1], d_out[2], d_out[3]
                            d80_flat = d_out[4 : 4 + M * nsd]
                            exp_flat = d_out[4 + M * nsd : 4 + M * nsd + M * nse]
                            toks_m = mx.concatenate([tok[None], draft_toks], axis=0)
                            big_args = [*self._big_stack["flat"], *[t for p in self._big_states for t in p]]
                            t_v0 = time.perf_counter()
                            v_out = self._spec_verify_fn(g, after_tool_res=after_tr_gen, anchor_tool=self._anchor_in_tool, skip_exp_body=True)(
                                toks_m, draft_probs, he_seq, self._exp_logw, a_scale, a_bias, panel_f, panel_i, self.key, self.recent, *big_args
                            )
                            n_acc_mx, tok_next, key_out, rec_out, hb_seq, keys_by_m, recs_by_m = v_out[:7]
                            big_flat = v_out[7 : 7 + M * nsb]
                            mx.eval(n_acc_mx, tok_next, key_out, rec_out, draft_toks)
                        else:
                            d_args = [*self._draft_stack["flat"], *[t for p in self._draft_states for t in p]]
                            d_out = self._spec_draft_fn(g, shared_k4=False)(tok, draft_key, self.recent, self.ban, *d_args)
                            draft_toks, draft_probs, draft_key = d_out[0], d_out[1], d_out[2]
                            d_flat = d_out[3 : 3 + g * nsd]
                            toks_m = mx.concatenate([tok[None], draft_toks], axis=0)
                            t_v0 = time.perf_counter()
                            if self._exp_stack is None:
                                big_args = [*self._big_stack["flat"], *[t for p in self._big_states for t in p]]
                                v_out = self._spec_verify_fn(g, after_tool_res=after_tr_gen, anchor_tool=self._anchor_in_tool, skip_exp_body=False)(
                                    toks_m, draft_probs, self.key, self.recent, *big_args
                                )
                                n_acc_mx, tok_next, key_out, rec_out, hb_seq, keys_by_m, recs_by_m = v_out[:7]
                                big_flat = v_out[7 : 7 + M * nsb]
                                he_seq, exp_flat = None, None
                            else:
                                v_out = self._spec_verify_fn(g, after_tool_res=after_tr_gen, anchor_tool=self._anchor_in_tool, skip_exp_body=False)(
                                    toks_m, draft_probs, self._exp_logw, a_scale, a_bias, panel_f, panel_i, self.key, self.recent, *self._flat_dual_args()
                                )
                                n_acc_mx, tok_next, key_out, rec_out, hb_seq, he_seq, keys_by_m, recs_by_m = v_out[:8]
                                big_flat = v_out[8 : 8 + M * nsb]
                                exp_flat = v_out[8 + M * nsb : 8 + M * nsb + M * nse]
                            mx.eval(n_acc_mx, tok_next, key_out, rec_out, draft_toks)
                        t_v1 = time.perf_counter()
                        a = int(n_acc_mx.item())
                        d_list = [int(x) for x in draft_toks.tolist()]
                        self._spec_stats["rounds"] += 1
                        self._spec_stats["drafted"] += g
                        self._spec_stats["accepted"] += a
                        self._spec_stats["draft_s"] += t_v0 - t_d0
                        self._spec_stats["verify_s"] += t_v1 - t_v0

                        def _commit_offset(off: int, advance_draft_extra: Optional[mx.array] = None):
                            b_sl = big_flat[off * nsb : (off + 1) * nsb]
                            self._big_states = [(b_sl[2 * i], b_sl[2 * i + 1]) for i in range(Lb)]
                            self._big_h = hb_seq[:, off, :]
                            self.h = self._big_h
                            if self._exp_stack is not None and exp_flat is not None and he_seq is not None:
                                e_sl = exp_flat[off * nse : (off + 1) * nse]
                                self._exp_states = [(e_sl[2 * i], e_sl[2 * i + 1]) for i in range(Le)]
                                self._exp_h = he_seq[:, off, :]
                            if use_k4_draft:
                                d_sl = d80_flat[off * nsd : (off + 1) * nsd]
                                self._draft_states = [(d_sl[2 * i], d_sl[2 * i + 1]) for i in range(Ld)]
                            elif off < g:
                                d_sl = d_flat[off * nsd : (off + 1) * nsd]
                                self._draft_states = [(d_sl[2 * i], d_sl[2 * i + 1]) for i in range(Ld)]
                            else:
                                # All g draft tokens accepted: advance standalone drafter 1 body-only step on d_gamma (~0.85 ms)
                                d_prev_sl = d_flat[(g - 1) * nsd : g * nsd]
                                adv1_out = self._spec_draft_adv1_fn()(
                                    advance_draft_extra if advance_draft_extra is not None else draft_toks[g - 1],
                                    *self._draft_stack["flat"],
                                    *d_prev_sl,
                                )
                                self._draft_states = [(adv1_out[2 * i], adv1_out[2 * i + 1]) for i in range(Ld)]

                        # Scan accepted draft tokens d_1..d_a for stop_set or special state-changing tokens
                        stop_hit_idx = -1
                        special_hit_idx = -1
                        for k_i in range(1, a + 1):
                            dt_k = d_list[k_i - 1]
                            if dt_k in stop_set:
                                stop_hit_idx = k_i
                                break
                            if dt_k in (200022, 200028, 200029):
                                special_hit_idx = k_i
                                break

                        if stop_hit_idx >= 1:
                            # Yield t0 + d_1..d_{stop_hit_idx}; stop token itself is NOT consumed into state!
                            consumed = [t0_val] + d_list[: stop_hit_idx - 1]
                            for tk_c in consumed:
                                self.tokens.append(tk_c)
                                self.scored.add(len(self.tokens) - 1)
                            _commit_offset(stop_hit_idx - 1)
                            self._draft_pos = len(self.tokens)
                            self.key = keys_by_m[stop_hit_idx - 1]
                            self.recent = recs_by_m[stop_hit_idx - 1]
                            emitted_all = consumed + [d_list[stop_hit_idx - 1]]
                            n += len(emitted_all)
                            self.stats["decode_tokens"] += len(emitted_all)
                            self.stats["decode_seconds"] += time.perf_counter() - t_last
                            for tk_y in emitted_all:
                                yield tk_y
                            return

                        if special_hit_idx >= 1:
                            consumed = [t0_val] + d_list[:special_hit_idx]
                            for tk_c in consumed:
                                self.tokens.append(tk_c)
                                self.scored.add(len(self.tokens) - 1)
                            _commit_offset(special_hit_idx, advance_draft_extra=draft_toks[special_hit_idx - 1] if special_hit_idx == g else None)
                            self._draft_pos = len(self.tokens)
                            self.key = keys_by_m[special_hit_idx]
                            self.recent = recs_by_m[special_hit_idx]
                            if d_list[special_hit_idx - 1] == 200022:
                                self._anchor_in_tool = False
                            in_grep_gen = self._is_inside_open_grep()
                            post_grep_gen = (not in_grep_gen) and self._has_nonempty_grep_in_current_turn()
                            n += len(consumed)
                            self.stats["decode_tokens"] += len(consumed)
                            self.stats["decode_seconds"] += time.perf_counter() - t_last
                            t_last = time.perf_counter()
                            has_sc, adv_fn, first_sc_fn, step_fn, a_scale, a_bias, panel_f, panel_i = _resolve_loop_state()
                            if n < max_new:
                                tok = self._draw_first()
                            for tk_y in consumed:
                                yield tk_y
                            continue

                        # Normal speculative commit: emit t0 + d_1..d_a (a + 1 tokens!), next token is tok_next!
                        emitted = [t0_val] + d_list[:a]
                        for tk_c in emitted:
                            self.tokens.append(tk_c)
                            self.scored.add(len(self.tokens) - 1)
                        _commit_offset(a)
                        self._draft_pos = len(self.tokens)
                        tok, self.key, self.recent = tok_next, key_out, rec_out
                        round_dt = time.perf_counter() - t_last
                        # Adaptive EWMA fallback based on real rolling tok/s (zero extra mx.compile graphs!)
                        if self._spec_adaptive:
                            round_tps = len(emitted) / max(1e-6, round_dt)
                            ewma_spec_tps = 0.7 * ewma_spec_tps + 0.3 * round_tps
                            if ewma_spec_tps < 64.0:
                                spec_cooldown = 8
                                ewma_spec_tps = 78.0
                        n += len(emitted)
                        self.stats["decode_tokens"] += len(emitted)
                        self.stats["decode_seconds"] += round_dt
                        t_last = time.perf_counter()
                        for tk_y in emitted:
                            yield tk_y
                        continue

                if has_sc:
                    # Trap 2 fix: launch compiled GPU body advance BEFORE reading tok.item() & running CPU sparse_cache!
                    out = adv_fn(tok, *self._flat_dual_args())
                    mx.async_eval(*out)
                    t = int(tok.item())
                    anchor_changed = False
                    if t == 200022 and self._anchor_in_tool:
                        self._anchor_in_tool = False
                        anchor_changed = True
                    n += 1
                    self._count(t_last)
                    t_last = time.perf_counter()
                    if t in stop_set:
                        yield t
                        return
                    self.tokens.append(t)
                    self.scored.add(len(self.tokens) - 1)
                    if anchor_changed:
                        has_sc, adv_fn, first_sc_fn, step_fn, a_scale, a_bias, panel_f, panel_i = _resolve_loop_state()
                    c_ids_16, c_delta_16 = self._pack_sparse_cache_16(self.tokens)
                    if self._exp_stack is None:
                        tok, self.key, self.recent = first_sc_fn(out[0], c_ids_16, c_delta_16, self.ban, self.key, self.recent)
                    else:
                        tok, self.key, self.recent = first_sc_fn(
                            out[0], out[1 + nsb], self._exp_logw, a_scale, a_bias, panel_f, panel_i, c_ids_16, c_delta_16, self.ban, self.key, self.recent
                        )
                    mx.async_eval(tok, self.key, self.recent)
                    self._unpack_dual_advance(out)
                    yield t
                    continue

                if self._exp_stack is None:
                    nxt = step_fn(tok, self._sc_zero_ids, self._sc_zero_delta, self.ban, self.key, self.recent, *self._flat_dual_args())
                else:
                    nxt = step_fn(
                        tok, self._exp_logw, a_scale, a_bias, panel_f, panel_i, self._sc_zero_ids, self._sc_zero_delta, self.ban, self.key, self.recent, *self._flat_dual_args()
                    )
                mx.async_eval(*nxt)
                t = int(tok.item())
                anchor_changed = False
                if t == 200022 and self._anchor_in_tool:
                    self._anchor_in_tool = False
                    anchor_changed = True
                n += 1
                self._count(t_last)
                t_last = time.perf_counter()
                if t in stop_set:
                    yield t
                    return
                self.tokens.append(t)
                self.scored.add(len(self.tokens) - 1)
                tok, self.key, self.recent = nxt[0], nxt[1], nxt[2]
                self._unpack_dual_advance(nxt[3:])
                if anchor_changed:
                    has_sc, adv_fn, first_sc_fn, step_fn, a_scale, a_bias, panel_f, panel_i = _resolve_loop_state()
                yield t

        def warmup_for_chat(self, log: Callable[[str], None] = print) -> None:
            """Preload drafter + compile all hot Metal graphs (`first`, `step`, `advance`, `sparse_cache`,
            and fused `_spec_round_fn` across `exp_head_mode=0..2`) BEFORE the user types Turn 1."""
            if not self.is_dual_width:
                return
            t0 = time.perf_counter()
            have_fn = getattr(self, "have_body", None)
            def _have(name: str) -> bool:
                try:
                    return bool(have_fn(name)) if callable(have_fn) else False
                except Exception:
                    return False

            # 1. Load & int4-quantize the speculative drafter right now (not on Turn 1!)
            spec_ok = self._spec_enabled() and self._ensure_spec_drafter()

            # 2. Pick a real preloaded 3-expert panel to warm k=4 graphs + Mamba router
            core_pool = [
                "0.89t",
                "0.273",
                "0.82t",
                "pi81m-v2r11-python-algorithms",
                "pi81m-v2r11-human-chat-math",
                "pi81m-v2r11-memgpt-persona-recall",
                "pi81m-v2r11-liveweb-grounding",
                "pi81m-memgpt-prosecode",
            ]
            avail = [m for m in core_pool if _have(m)]
            k_exp_need = max(0, int(getattr(self, "k", 4)) - 1)
            dummy_ids = [200025, 200027, 200019, 1428, 198, 220, 200020, 198, 200019, 173781, 198]
            try:
                self.reset()
                self.feed(dummy_ids)
                if self.router is not None:
                    try:
                        self.reroute(turn_start=True)
                    except Exception:
                        pass
                if k_exp_need > 0 and len(self.members) <= 1 and len(avail) >= k_exp_need:
                    sel = ["seed"] + avail[:k_exp_need]
                    self.set_members(sel, np.zeros((len(sel),), dtype=np.float32))
                # Warm Turn-1 path (`first_dual`, `step_dual`, `advance_dual`, fused `_spec_round_fn` for both `gamma=base` & `gamma=2`, plus `_spec_draft_sync_chunk_fn`)
                # Note: pass `stop=()` so dummy generation never exits early on token 0 (`200020`) before executing speculative rounds!
                g_warm = max(2, min(8, int(self._spec_gamma))) if spec_ok else 0
                orig_gamma_cfg = self._spec_gamma
                orig_adapt_cfg = self._spec_adaptive
                try:
                    self._spec_adaptive = False
                    list(self.generate(max_new=1, stop=(), turn_start=True))
                    list(self.generate(max_new=max(6, g_warm + 2), stop=(), turn_start=True))
                    if spec_ok and g_warm != 2:
                        self._spec_gamma = 2
                        list(self.generate(max_new=5, stop=(), turn_start=False))
                        self._spec_gamma = orig_gamma_cfg
                    # Warm 1-token `feed([I.flag])` decode advance & `_spec_draft_sync_chunk_fn(8, 16, 32)`
                    self.feed([200027])
                    if spec_ok and self._draft_states is not None:
                        for b_sz in (8, 16, 32):
                            Ld_w = self._draft_stack["L"]
                            _so = self._spec_draft_sync_chunk_fn(b_sz)(
                                mx.array([198] * b_sz, dtype=mx.int32),
                                mx.array(0, dtype=mx.int32),
                                *self._draft_stack["flat"],
                                *[t for pair in self._draft_states for t in pair],
                            )
                            mx.eval(*_so)
                        self._sync_drafter()
                    # Pre-compile ALL `exp_head_mode = 0, 1, 2, 3` panels so creative prose, math, and recall turns never compile mid-turn!
                    if spec_ok and self._exp_stack is not None and k_exp_need >= 1:
                        math_m = "pi81m-v2r11-human-chat-math"
                        rec_m = "pi81m-v2r11-memgpt-persona-recall"
                        fill_all = [m for m in avail if m not in (math_m, rec_m)]
                        base_e = fill_all[0] if fill_all else (avail[0] if avail else (self.members[1] if len(self.members) > 1 else None))
                        fill_e = [m for m in fill_all if m != base_e]
                        extra_panels = []
                        if len(fill_all) >= k_exp_need:
                            p0 = ["seed"] + fill_all[:k_exp_need]
                            extra_panels.append(p0)
                        if base_e and _have(math_m) and k_exp_need >= 2:
                            p1 = ["seed", base_e, math_m] + fill_e[: max(0, k_exp_need - 2)]
                            if len(p1) == 1 + k_exp_need:
                                extra_panels.append(p1)
                        if base_e and _have(rec_m) and k_exp_need >= 2:
                            p2 = ["seed", base_e, rec_m] + fill_e[: max(0, k_exp_need - 2)]
                            if len(p2) == 1 + k_exp_need:
                                extra_panels.append(p2)
                        if base_e and _have(math_m) and _have(rec_m) and k_exp_need >= 3:
                            p3 = ["seed", base_e, math_m, rec_m] + fill_e[: max(0, k_exp_need - 3)]
                            if len(p3) == 1 + k_exp_need:
                                extra_panels.append(p3)
                        for panel in extra_panels:
                            self.set_members(panel, np.zeros((len(panel),), dtype=np.float32))
                            list(self.generate(max_new=max(6, g_warm + 2), stop=(), turn_start=False))
                            if g_warm != 2:
                                self._spec_gamma = 2
                                list(self.generate(max_new=5, stop=(), turn_start=False))
                                self._spec_gamma = orig_gamma_cfg
                    # Warm compiled `sparse_cache` speculative & single-token paths + `temperature=0.0` override!
                    orig_sc = self.sparse_cache
                    orig_temp = self.sampler.temperature
                    self.sparse_cache = lambda _toks: (None, None, 0.0)
                    try:
                        list(self.generate(max_new=6, stop=(), turn_start=True))
                        if orig_temp > 0.0:
                            self.sampler.temperature = 0.0
                            list(self.generate(max_new=6, stop=(), turn_start=True))
                            self.sparse_cache = None
                            list(self.generate(max_new=max(6, g_warm + 2), stop=(), turn_start=False))
                    finally:
                        self.sparse_cache = orig_sc
                        self.sampler.temperature = orig_temp
                finally:
                    self._spec_gamma = orig_gamma_cfg
                    self._spec_adaptive = orig_adapt_cfg
            except Exception as ex:
                log(f"warmup note: {ex}")
            finally:
                self.reset()
                try:
                    mx.clear_cache()
                except Exception:
                    pass
                for k_st in list(self.stats.keys()):
                    self.stats[k_st] = 0 if isinstance(self.stats[k_st], int) else 0.0
                self._spec_stats = {"rounds": 0, "drafted": 0, "accepted": 0, "draft_s": 0.0, "verify_s": 0.0, "sync_s": 0.0}
            log(f"warmed up {self.seed_size} seed + {self._draft_loaded_mode or 'off'} drafter + {len(self._dual_fns) + len(self._spec_fns)} Metal graphs in {time.perf_counter() - t0:.2f}s")

        def score(self, ids: Sequence[int], how: str = "prefill", chunk: int = 128) -> dict:
            """Exact per-token NLL of `ids` from cold state (`{"mix": (T-1,), "seed": (T-1,), "experts_mix": (T-1,)}`)."""
            if not self.is_dual_width:
                ids_list = [int(i) for i in ids]
                k = self.stack["k"]
                layers, norm_f = E.layers_of(self.stack["flat"], self.stack["L"], self.stack["bits"], self.stack["n_lin"])
                din, nh, cdim, dconv, ds = self._dims()
                pst = [[mx.zeros((k, dconv - 1, cdim), dtype=self.dt), mx.zeros((k, nh, din // nh, ds), dtype=E.F32)] for _ in range(self.stack["L"])]
                mix_nll, seed_nll = [], []
                for i in range(0, len(ids_list) - 1, chunk):
                    part = ids_list[i : i + chunk + 1]
                    x_ids = mx.array(np.asarray(part[:-1], dtype=np.int32))
                    y = mx.array(np.asarray(part[1:], dtype=np.int32))
                    x = mx.broadcast_to(self.embed(x_ids)[None], (k, x_ids.shape[0], self.d))
                    hs = E.body_forward(layers, norm_f, x, pst)  # (k, T, 1024)
                    # Seed alone loss (slot 0)
                    lg0 = self.logits(hs[0].astype(self.dt))
                    lp0 = mx.take_along_axis(lg0 - mx.logsumexp(lg0, axis=-1, keepdims=True), y[:, None], axis=-1)[:, 0]
                    if k == 1:
                        mix_nll.append(-lp0)
                        seed_nll.append(-lp0)
                    else:
                        # Hidden-space fused mixture loss (vectorized across T, 1 head pass)
                        if isinstance(self.combiner, HiddenCombinerMLX) and not self.combiner.stateful:
                            hs_f = hs.astype(mx.float32)
                            if self._align_slots is not None:
                                za = hs_f * self._align_slots["scale"][:, None, :] + self._align_slots["bias"][:, None, :]
                            else:
                                za = hs_f
                            za_tkd = mx.swapaxes(za, 0, 1)  # (T, k, 1024)
                            T_len = int(za_tkd.shape[0])
                            if self.weights == "combiner" and self.combiner.arch == "set_mlp":
                                w = self.combiner.mx_weights()
                                p0 = (za_tkd * mx.array(1.0 / 32.0, dtype=mx.float32)) @ w["in_proj.weight"].T + w["in_proj.bias"]
                                p = p0 * mx.sigmoid(p0)
                                ctx = mx.mean(p, axis=1, keepdims=True)
                                q = ctx @ w["q_proj.weight"].T + w["q_proj.bias"]
                                k_p = p @ w["k_proj.weight"].T + w["k_proj.bias"]
                                qk = mx.sum(q * k_p, axis=-1) * mx.array(1.0 / math.sqrt(float(self.combiner.width)), dtype=mx.float32)
                                cat = mx.concatenate([p, p - mx.broadcast_to(ctx, p.shape)], axis=-1)
                                hs0 = cat @ w["h_proj.weight"].T + w["h_proj.bias"]
                                lwf = self.logw.astype(mx.float32)
                                lw = mx.broadcast_to((lwf - mx.logsumexp(lwf, axis=0))[None, :], (T_len, k))
                                if "geom_proj.weight" in w:
                                    sq = za_tkd * za_tkd
                                    rms = mx.sqrt(mx.mean(sq, axis=-1) + mx.array(1e-6, dtype=mx.float32)) * mx.array(1.0 / 8.0, dtype=mx.float32)
                                    u = za_tkd * mx.rsqrt(mx.sum(sq, axis=-1, keepdims=True) + mx.array(1e-6, dtype=mx.float32))
                                    cos_seed = mx.sum(u * u[:, 0:1, :], axis=-1)
                                    cos_panel = mx.sum(u * mx.mean(u, axis=1, keepdims=True), axis=-1)
                                    is_seed = mx.broadcast_to(mx.array([1.0] + [0.0] * (k - 1), dtype=mx.float32)[None, :], (T_len, k))
                                    g = mx.stack([rms, cos_seed, cos_panel, is_seed, lw], axis=-1)
                                    hs0 = hs0 + (g @ w["geom_proj.weight"].T + w["geom_proj.bias"])
                                hs_act = hs0 * mx.sigmoid(hs0)
                                delta = (hs_act @ w["out_proj.weight"].T + w["out_proj.bias"])[..., 0] + qk
                                scores = delta + w["prior_eta"].reshape(()) * lw
                                b_w = mx.softmax(scores, axis=-1)
                                h_fused_mx = mx.sum(b_w[:, :, None] * za_tkd, axis=1).astype(self.dt)
                            else:
                                w_s_arr = mx.softmax(self.logw.astype(mx.float32), axis=0)[None, :, None]
                                h_fused_mx = mx.sum(w_s_arr * za_tkd, axis=1).astype(self.dt)
                        else:
                            T_len = int(hs.shape[1])
                            h_fused = []
                            for t_idx in range(T_len):
                                hm, _ = self._fuse_hidden(hs[:, t_idx], self.logw, None)
                                h_fused.append(hm)
                            h_fused_mx = mx.stack(h_fused, axis=0).astype(self.dt)
                        lgm = self.logits(h_fused_mx)
                        lpm = mx.take_along_axis(lgm - mx.logsumexp(lgm, axis=-1, keepdims=True), y[:, None], axis=-1)[:, 0]
                        mix_nll.append(-lpm)
                        seed_nll.append(-lp0)
                    mx.eval(mix_nll[-1], seed_nll[-1], pst)
                return {
                    "mix": np.array(mx.concatenate(mix_nll)),
                    "seed": np.array(mx.concatenate(seed_nll)),
                }

            ids_list = [int(i) for i in ids]
            bst = self._big_stack
            layers_b, norm_fb = E.layers_of(bst["flat"], bst["L"], bst["bits"], bst["n_lin"])
            din_b, nh_b, cdim_b, dconv_b, ds_b = _stack_dims(bst)
            pst_b = [[mx.zeros((1, dconv_b - 1, cdim_b), dtype=self.dt), mx.zeros((1, nh_b, din_b // nh_b, ds_b), dtype=E.F32)] for _ in range(bst["L"])]

            est = self._exp_stack
            if est is not None:
                ke = est["k"]
                layers_e, norm_fe = E.layers_of(est["flat"], est["L"], est["bits"], est["n_lin"])
                din_e, nh_e, cdim_e, dconv_e, ds_e = _stack_dims(est)
                pst_e = [[mx.zeros((ke, dconv_e - 1, cdim_e), dtype=self.dt), mx.zeros((ke, nh_e, din_e // nh_e, ds_e), dtype=E.F32)] for _ in range(est["L"])]
            else:
                pst_e = None

            w_s = self.active_seed_weight()
            spec_tr = _has_trained_special_rows(self._big_meta)
            cut_id = 200032 if spec_tr else 200027
            mix_nll, seed_nll, exp_nll = [], [], []
            for i in range(0, len(ids_list) - 1, chunk):
                part = ids_list[i : i + chunk + 1]
                x_ids = mx.array(np.asarray(part[:-1], dtype=np.int32))
                y = mx.array(np.asarray(part[1:], dtype=np.int32))

                x_ids_b = mx.where(x_ids >= cut_id, mx.array(198, dtype=mx.int32), x_ids)
                xb = _embed_with_head(self._big_head, self._big_d, x_ids_b, self.dt)[None]
                hb = E.body_forward(layers_b, norm_fb, xb, pst_b)  # (1, T, d_big)
                lg_b = _logits_with_head(self._big_head, hb[0].astype(self.dt))
                lp_b_full = lg_b - mx.logsumexp(lg_b, axis=-1, keepdims=True)
                lp_b = mx.take_along_axis(lp_b_full, y[:, None], axis=-1)[:, 0]
                seed_nll.append(-lp_b)

                if est is None:
                    mix_nll.append(-lp_b)
                    mx.eval(mix_nll[-1], seed_nll[-1], pst_b)
                    continue

                xe = mx.broadcast_to(self.embed(x_ids)[None], (est["k"], x_ids.shape[0], self.d))
                he = E.body_forward(layers_e, norm_fe, xe, pst_e)  # (k_exp, T, 1024)
                h_exp_mx = fuse_experts_batch_mx(self.combiner, self.weights, he, self._exp_align_slots, self._exp_logw).astype(self.dt)
                lg_e = self.logits(h_exp_mx)
                lp_e_full = lg_e - mx.logsumexp(lg_e, axis=-1, keepdims=True)
                lp_e = mx.take_along_axis(lp_e_full, y[:, None], axis=-1)[:, 0]
                exp_nll.append(-lp_e)

                if self._use_dual_gate():
                    w_vec = self._dual_gate.predict_w_batch(
                        lp_b_full,
                        lp_e_full,
                        self._gate_logit_prior(),
                        floor_w=self._gate_floor_w(),
                        ceil_w=self._gate_ceil_w(),
                        conf_floor_w=self._gate_conf_floor_w(),
                    )
                    lp_mix = mx.logaddexp(mx.log(w_vec) + lp_b, mx.log(1.0 - w_vec) + lp_e)
                    pi_tr_sc = bool((self._big_meta or {}).get("pi_post_trained", False))
                    v10_sc = bool((self._big_meta or {}).get("v10_post_trained", False))
                    score_wire_cut = 200032 if v10_sc else (200027 if (pi_tr_sc and spec_tr and self.seed_size in ("400m", "800m", "4b")) else 200021)
                    lp_mix = mx.where(y >= score_wire_cut, lp_e, lp_mix)
                else:
                    lp_mix = mx.logaddexp(
                        mx.array(math.log(w_s), dtype=E.F32) + lp_b,
                        mx.array(math.log(1.0 - w_s), dtype=E.F32) + lp_e,
                    )
                mix_nll.append(-lp_mix)
                mx.eval(mix_nll[-1], seed_nll[-1], exp_nll[-1], pst_b, pst_e)

            out = {
                "mix": np.array(mx.concatenate(mix_nll)),
                "seed": np.array(mx.concatenate(seed_nll)),
            }
            if exp_nll:
                out["experts_mix"] = np.array(mx.concatenate(exp_nll))
            return out

    return DualWidthSeedEngine
