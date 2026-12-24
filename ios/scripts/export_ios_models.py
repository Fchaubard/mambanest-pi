#!/usr/bin/env python3
"""Exports real MambaNest weights from `~/Downloads/MambaNest-Mac-Prof/weights` into
16,384-byte VM-page-aligned `.mbn` Metal zero-copy (`mmap` + `makeBuffer(bytesNoCopy:)`) files
for the 100% On-Device iPhone `MambaNest-iOS` app.

Included on-device pack:
  - T-Shirt v7 SFT+GRPO seeds: `800m` (default), `400m`, `80m`, `40m`, `8m`
  - 8 specialized 81M routed `pi` experts:
      * pi81m-v2r11-human-chat-math
      * pi81m-v2r11-liveweb-grounding
      * pi81m-v2r11-memgpt-persona-recall
      * pi81m-v2r11-python-algorithms
      * pi81m-v2r11-workspace-refactor
      * pi81m-v6-tools-s00
      * pi81m-memgpt-prosecode
      * self1
  - Shared 81M `int8` head (200,064 x 1,024)
  - 81M Hybrid Mamba + 16,384-d TF-IDF Centroid Router + HiddenCombiner (Aligned-Set-MLP-64) + DualWidthGateMLP64
  - Exact `o200k_base` tiktoken BPE vocabulary
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

PAGE_SIZE = 16384
TENSOR_ALIGN = 256
GROUP = 64

IOS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = IOS_ROOT.parent
if (REPO_ROOT / "weights" / "pi-memgpt-4096").is_dir():
    DEFAULT_W_ROOT = REPO_ROOT / "weights"
elif (Path.home() / ".cache" / "mambanest" / "pi-memgpt-4096").is_dir():
    DEFAULT_W_ROOT = Path.home() / ".cache" / "mambanest"
else:
    DEFAULT_W_ROOT = Path("/Users/francoischaubard/Downloads/MambaNest-Mac-Prof/weights")

W_ROOT = Path(os.environ.get("MAMBANEST_WEIGHTS_DIR") or DEFAULT_W_ROOT)
PI_ROOT = W_ROOT / "pi-memgpt-4096"
TS_ROOT = W_ROOT / "tshirt_seeds_grpo_v7"

OUT_DIR = Path(os.environ.get("MAMBANEST_IOS_MODELS_DIR") or (IOS_ROOT / "MambaNestApp" / "Resources" / "Models"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = ["800m", "400m", "80m", "40m", "8m"]
EXPERTS = [
    "pi81m-v2r11-human-chat-math",
    "pi81m-v2r11-liveweb-grounding",
    "pi81m-v2r11-memgpt-persona-recall",
    "pi81m-v2r11-python-algorithms",
    "pi81m-v2r11-workspace-refactor",
    "pi81m-v6-tools-s00",
    "pi81m-memgpt-prosecode",
    "self1",
]


def _align_up(n: int, mult: int) -> int:
    return ((n + mult - 1) // mult) * mult


def write_mbn(out_path: Path, kind: str, meta: dict, tensors: dict[str, np.ndarray]) -> int:
    """Write a 16,384-byte VM-page-aligned `.mbn` container with 256-byte aligned tensor offsets."""
    dtype_map = {
        np.dtype("uint32"): "u32",
        np.dtype("float16"): "f16",
        np.dtype("float32"): "f32",
        np.dtype("int32"): "i32",
    }
    prepared: list[tuple[str, np.ndarray, int]] = []
    cur_off = 0
    tensor_hdr = {}
    for name, arr in tensors.items():
        arr_c = np.ascontiguousarray(arr)
        dt_code = dtype_map[arr_c.dtype]
        cur_off = _align_up(cur_off, TENSOR_ALIGN)
        nb = int(arr_c.nbytes)
        tensor_hdr[name] = {
            "dtype": dt_code,
            "shape": list(arr_c.shape),
            "offset": cur_off,
            "nbytes": nb,
        }
        prepared.append((name, arr_c, cur_off))
        cur_off += nb

    payload_len = _align_up(max(cur_off, 1), PAGE_SIZE)
    hdr_obj = {
        "kind": kind,
        "meta": meta,
        "payload_bytes": payload_len,
        "tensors": tensor_hdr,
    }
    hdr_bytes = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    if 16 + len(hdr_bytes) > PAGE_SIZE:
        raise ValueError(f"Header too large ({len(hdr_bytes)} bytes) for single 16KB page in {out_path}")

    with open(out_path, "wb") as f:
        f.write(b"MBNPACK1")
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(b"\x00" * (PAGE_SIZE - 16 - len(hdr_bytes)))

        written = 0
        for _name, arr_c, off in prepared:
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(memoryview(arr_c))
            written += int(arr_c.nbytes)
        if payload_len > written:
            f.write(b"\x00" * (payload_len - written))

    total_sz = PAGE_SIZE + payload_len
    assert out_path.stat().st_size == total_sz and total_sz % PAGE_SIZE == 0
    return total_sz


def quantize_body_to_int4(safetensors_path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Load an `int6` Mamba-2 body safetensors, requantize `in_proj` & `out_proj` to `int4` (group=64),
    and convert norms / conv / SSM params to contiguous `float32` arrays ready for Metal."""
    raw = mx.load(str(safetensors_path))
    in_wq = raw["in_proj.wq"]
    orig_bits = 32 * in_wq.shape[-1] // (raw["in_proj.scales"].shape[-1] * GROUP)

    def _repack4(prefix: str):
        wq = raw[f"{prefix}.wq"]
        sc = raw[f"{prefix}.scales"].astype(mx.float16)
        bi = raw[f"{prefix}.biases"].astype(mx.float16)
        L = int(wq.shape[0])
        wq4_list, sc4_list, bi4_list = [], [], []
        for l_i in range(L):
            w_fp16 = mx.dequantize(wq[l_i], sc[l_i], bi[l_i], group_size=GROUP, bits=orig_bits).astype(mx.float16)
            q4, s4, b4 = mx.quantize(w_fp16, group_size=GROUP, bits=4)
            mx.eval(q4, s4, b4)
            wq4_list.append(np.array(q4, dtype=np.uint32))
            sc4_list.append(np.array(s4.astype(mx.float16), dtype=np.float16))
            bi4_list.append(np.array(b4.astype(mx.float16), dtype=np.float16))
        return np.stack(wq4_list, axis=0), np.stack(sc4_list, axis=0), np.stack(bi4_list, axis=0)

    in_wq4, in_sc4, in_bi4 = _repack4("in_proj")
    out_wq4, out_sc4, out_bi4 = _repack4("out_proj")

    conv_w = np.array(raw["conv_w"].astype(mx.float32), dtype=np.float32)
    conv_b = np.array(raw["conv_b"].astype(mx.float32), dtype=np.float32)
    dt_bias = np.array(raw["dt_bias"].astype(mx.float32), dtype=np.float32)
    A = -np.exp(np.array(raw["A_log"].astype(mx.float32), dtype=np.float32))
    D = np.array(raw["D"].astype(mx.float32), dtype=np.float32)
    norm = np.array(raw["norm"].astype(mx.float32), dtype=np.float32)
    gnorm = np.array(raw["gnorm"].astype(mx.float32), dtype=np.float32)
    norm_f = np.array(raw["norm_f"].astype(mx.float32), dtype=np.float32)

    L = int(conv_w.shape[0])
    d_model = int(norm_f.shape[0])
    din = int(gnorm.shape[1])
    cdim = int(conv_w.shape[1])
    d_conv = int(conv_w.shape[2])
    n_heads = int(A.shape[1])
    d_state = (cdim - din) // 2
    zw = int(in_wq4.shape[1])

    info = {
        "n_layers": L,
        "d_model": d_model,
        "d_inner": din,
        "c_dim": cdim,
        "d_conv": d_conv,
        "n_heads": n_heads,
        "headdim": din // n_heads,
        "d_state": d_state,
        "zw": zw,
        "bits": 4,
        "group_size": GROUP,
    }
    tensors = {
        "in_proj.wq": in_wq4,
        "in_proj.scales": in_sc4,
        "in_proj.biases": in_bi4,
        "out_proj.wq": out_wq4,
        "out_proj.scales": out_sc4,
        "out_proj.biases": out_bi4,
        "conv_w": conv_w,
        "conv_b": conv_b,
        "dt_bias": dt_bias,
        "A": A.astype(np.float32),
        "D": D,
        "norm": norm,
        "gnorm": gnorm,
        "norm_f": norm_f,
    }
    mx.clear_cache()
    return info, tensors


def export_head_int8(safetensors_path: Path, extra_special_from: Path | None = None) -> tuple[dict, dict[str, np.ndarray]]:
    """Export untouched `int8` tied embedding/LM head (`group=64`, `bits=8`) into page-aligned `.mbn`."""
    raw = mx.load(str(safetensors_path))
    wq = np.array(raw["head.wq"], dtype=np.uint32)
    sc = np.array(raw["head.scales"].astype(mx.float16), dtype=np.float16)
    bi = np.array(raw["head.biases"].astype(mx.float16), dtype=np.float16)
    vocab, words = int(wq.shape[0]), int(wq.shape[1])
    d_model = words * 4  # bits=8 -> 4 weights per uint32
    tensors: dict[str, np.ndarray] = {
        "head.wq": wq,
        "head.scales": sc,
        "head.biases": bi,
    }
    if extra_special_from is not None and extra_special_from.is_file():
        raw_sp = mx.load(str(extra_special_from))
        sp_deq = mx.dequantize(
            raw_sp["head.wq"][200019:200032],
            raw_sp["head.scales"][200019:200032],
            raw_sp["head.biases"][200019:200032],
            group_size=GROUP,
            bits=8,
        ).astype(mx.float16)
        mx.eval(sp_deq)
        tensors["special_80m_fp16"] = np.array(sp_deq, dtype=np.float16)
    info = {
        "vocab_size": vocab,
        "d_model": d_model,
        "bits": 8,
        "group_size": GROUP,
        "has_special_80m_fp16": "special_80m_fp16" in tensors,
    }
    mx.clear_cache()
    return info, tensors


def main() -> None:
    t0 = time.perf_counter()
    print(f"Exporting MambaNest-iOS on-device Metal model pack -> {OUT_DIR}")

    # 1. Copy o200k_base tiktoken BPE vocabulary
    tik_files = list((SRC_ROOT / "runtime" / "tiktoken_cache").iterdir())
    assert tik_files, "Missing tiktoken cache file!"
    shutil.copy2(tik_files[0], OUT_DIR / "o200k_base.tiktoken")
    print(f"  [1/5] Copied o200k_base.tiktoken ({(OUT_DIR / 'o200k_base.tiktoken').stat().st_size / 1e6:.2f} MB)")

    # 2. Export shared 81M head (with 80m GRPO v7 special rows 200019..200031 attached!)
    h81_info, h81_tensors = export_head_int8(
        PI_ROOT / "head_int8.safetensors",
        extra_special_from=TS_ROOT / "80m" / "head_int8.safetensors",
    )
    sz_h81 = write_mbn(OUT_DIR / "head_81m.mbn", "head", h81_info, h81_tensors)
    print(f"  [2/5] Wrote head_81m.mbn ({sz_h81 / 1e6:.1f} MB)")
    del h81_tensors

    # 3. Export T-Shirt v7 GRPO seeds (`800m`, `400m`, `80m`, `40m`, `8m`)
    seed_manifest = {}
    for sz in SEEDS:
        s_dir = TS_ROOT / sz
        meta = json.loads((s_dir / "meta.json").read_text())
        b_info, b_tensors = quantize_body_to_int4(s_dir / "body_int6.safetensors")
        b_info["seed_size"] = sz
        b_info["label"] = meta.get("label", sz)
        b_info["default_seed_weight"] = float(meta.get("default_seed_weight", 0.5))
        b_file = f"seed_{sz}_body.mbn"
        b_bytes = write_mbn(OUT_DIR / b_file, "body", b_info, b_tensors)
        del b_tensors

        if sz == "80m":
            h_file = "head_81m.mbn"
            h_bytes = 0
        else:
            h_info, h_tensors = export_head_int8(s_dir / "head_int8.safetensors")
            h_file = f"seed_{sz}_head.mbn"
            h_bytes = write_mbn(OUT_DIR / h_file, "head", h_info, h_tensors)
            del h_tensors

        seed_manifest[sz] = {
            "seed_size": sz,
            "label": meta.get("label", sz),
            "d_model": b_info["d_model"],
            "n_layers": b_info["n_layers"],
            "default_seed_weight": b_info["default_seed_weight"],
            "body_file": b_file,
            "head_file": h_file,
            "shares_81m_head": (sz == "80m"),
            "total_mb": round((b_bytes + (sz_h81 if sz == "80m" else h_bytes)) / 1e6, 1),
        }
        print(f"  [3/5] Seed {sz:4s}: body={b_bytes / 1e6:.1f} MB, head={(h_bytes / 1e6):.1f} MB")

    # 4. Export 8 specialized 81M routed experts
    man = json.loads((PI_ROOT / "manifest_v5_8192_r2.json").read_text())
    exp_by_id = {e["id"]: (idx, e) for idx, e in enumerate(man["experts"])}
    router_classes: list[str] = man["router"]["mamba"]["classes"]  # ["seed", exp0, exp1, ...]
    assert router_classes[0] == "seed"

    comb_info = man["pi"]["mix"].get("combiner") or man.get("combiner") or {}
    body_keys = comb_info.get("body_keys")
    if body_keys:
        body_id_map = {k: i for i, k in enumerate(body_keys)}
    else:
        body_id_map = {c: i for i, c in enumerate(router_classes[1:])}

    expert_manifest = []
    router_class_indices = [0]  # slot 0 = "seed"
    centroid_indices = []
    align_indices = []

    for exp_id in EXPERTS:
        assert exp_id in exp_by_id, f"Expert {exp_id} not in manifest!"
        _idx, e_entry = exp_by_id[exp_id]
        ep = PI_ROOT / e_entry["file"]
        assert ep.is_file(), f"Missing expert file {ep}"
        e_info, e_tensors = quantize_body_to_int4(ep)
        e_info["expert_id"] = exp_id
        e_file = f"exp_{exp_id}.mbn"
        eb = write_mbn(OUT_DIR / e_file, "body", e_info, e_tensors)
        del e_tensors

        r_cls_idx = router_classes.index(exp_id)
        router_class_indices.append(r_cls_idx)
        centroid_indices.append(r_cls_idx - 1)
        align_indices.append(body_id_map[exp_id])
        expert_manifest.append({
            "id": exp_id,
            "file": e_file,
            "router_class_index": r_cls_idx,
            "mb": round(eb / 1e6, 1),
        })
        print(f"  [4/5] Expert {exp_id:34s}: {eb / 1e6:.1f} MB (class_idx={r_cls_idx})")

    # 5. Export Router (`router_body.mbn` + `router_aux.mbn`) & Combiner+Gate (`combiner_gate.mbn`)
    r_path = PI_ROOT / "router" / "pi-memgpt-8192_v2_mamba_int6.safetensors"
    rb_info, rb_tensors = quantize_body_to_int4(r_path)
    rb_bytes = write_mbn(OUT_DIR / "router_body.mbn", "body", rb_info, rb_tensors)
    del rb_tensors

    r_raw = mx.load(str(r_path))
    r_head_w_full = np.array(r_raw["head.w"].astype(mx.float32), dtype=np.float32)  # (8193, 1024)
    r_head_b_full = np.array(r_raw["head.b"].astype(mx.float32), dtype=np.float32)  # (8193,)
    r_head_w = np.ascontiguousarray(r_head_w_full[router_class_indices])  # (1 + N_exp, 1024)
    r_head_b = np.ascontiguousarray(r_head_b_full[router_class_indices])  # (1 + N_exp,)
    del r_raw

    z_cent = np.load(str(PI_ROOT / "router" / "pi-memgpt-8192_v1_centroids_16k.npz"))
    idf_16k = np.ascontiguousarray(z_cent["idf"].astype(np.float32))  # (16384,)
    n_anchors = int(z_cent["n_anchors"]) if "n_anchors" in z_cent else 256
    beta_tfidf = float(z_cent["beta_tfidf"]) if "beta_tfidf" in z_cent else 1.25
    all_cents = z_cent["centroids"]  # (8192, 16384) float16
    anchor_cents = np.ascontiguousarray(all_cents[:n_anchors].astype(np.float16))
    exp_cents = np.ascontiguousarray(all_cents[centroid_indices].astype(np.float16))

    raux_bytes = write_mbn(
        OUT_DIR / "router_aux.mbn",
        "aux",
        {
            "classes": ["seed"] + EXPERTS,
            "beta_tfidf": beta_tfidf,
            "n_anchors": n_anchors,
        },
        {
            "head.w": r_head_w,
            "head.b": r_head_b,
            "idf": idf_16k,
            "anchor_centroids": anchor_cents,
            "expert_centroids": exp_cents,
        },
    )

    comb_raw = mx.load(str(PI_ROOT / "router" / "pi-memgpt-8192_v1_hidden_combiner.safetensors"))
    align_a_full = np.array(comb_raw["align.a"].astype(mx.float32), dtype=np.float32)
    align_c_full = np.array(comb_raw["align.c"].astype(mx.float32), dtype=np.float32)
    align_scale = np.ascontiguousarray(np.exp(align_a_full[align_indices]).astype(np.float32))  # (N_exp, 1024)
    align_bias = np.ascontiguousarray(align_c_full[align_indices].astype(np.float32))           # (N_exp, 1024)

    gate_raw = mx.load(str(TS_ROOT / "dual_width_gate_mlp64.safetensors"))
    cg_tensors = {
        "align.scale": align_scale,
        "align.bias": align_bias,
        "comb.in_proj.weight": np.array(comb_raw["in_proj.weight"].astype(mx.float32), dtype=np.float32),
        "comb.in_proj.bias": np.array(comb_raw["in_proj.bias"].astype(mx.float32), dtype=np.float32),
        "comb.q_proj.weight": np.array(comb_raw["q_proj.weight"].astype(mx.float32), dtype=np.float32),
        "comb.q_proj.bias": np.array(comb_raw["q_proj.bias"].astype(mx.float32), dtype=np.float32),
        "comb.k_proj.weight": np.array(comb_raw["k_proj.weight"].astype(mx.float32), dtype=np.float32),
        "comb.k_proj.bias": np.array(comb_raw["k_proj.bias"].astype(mx.float32), dtype=np.float32),
        "comb.h_proj.weight": np.array(comb_raw["h_proj.weight"].astype(mx.float32), dtype=np.float32),
        "comb.h_proj.bias": np.array(comb_raw["h_proj.bias"].astype(mx.float32), dtype=np.float32),
        "comb.geom_proj.weight": np.array(comb_raw["geom_proj.weight"].astype(mx.float32), dtype=np.float32),
        "comb.geom_proj.bias": np.array(comb_raw["geom_proj.bias"].astype(mx.float32), dtype=np.float32),
        "comb.out_proj.weight": np.array(comb_raw["out_proj.weight"].astype(mx.float32), dtype=np.float32),
        "comb.out_proj.bias": np.array(comb_raw["out_proj.bias"].astype(mx.float32), dtype=np.float32),
        "comb.prior_eta": np.array(comb_raw["prior_eta"].astype(mx.float32), dtype=np.float32).reshape(1),
        "gate.fc1.weight": np.array(gate_raw["fc1.weight"].astype(mx.float32), dtype=np.float32),
        "gate.fc1.bias": np.array(gate_raw["fc1.bias"].astype(mx.float32), dtype=np.float32),
        "gate.fc2.weight": np.array(gate_raw["fc2.weight"].astype(mx.float32), dtype=np.float32),
        "gate.fc2.bias": np.array(gate_raw["fc2.bias"].astype(mx.float32), dtype=np.float32),
        "gate.fc3.weight": np.array(gate_raw["fc3.weight"].astype(mx.float32), dtype=np.float32),
        "gate.fc3.bias": np.array(gate_raw["fc3.bias"].astype(mx.float32), dtype=np.float32),
    }
    cg_bytes = write_mbn(
        OUT_DIR / "combiner_gate.mbn",
        "aux",
        {"experts": EXPERTS, "width": 64, "dim": 1024},
        cg_tensors,
    )

    pack_index = {
        "format": "mambanest_ios_metal_v1",
        "default_seed": "800m",
        "default_k": 4,
        "vocab_size": 200064,
        "tokenizer_file": "o200k_base.tiktoken",
        "shared_81m_head_file": "head_81m.mbn",
        "router_body_file": "router_body.mbn",
        "router_aux_file": "router_aux.mbn",
        "combiner_gate_file": "combiner_gate.mbn",
        "seeds": seed_manifest,
        "experts": expert_manifest,
        "sampler_defaults": {
            "temperature": 0.06,
            "min_p": 0.08,
            "top_k": 0,
            "repetition_penalty": 1.10,
            "max_tokens": 1024,
        },
    }
    (OUT_DIR / "pack_manifest.json").write_text(json.dumps(pack_index, indent=2))
    total_mb = sum(f.stat().st_size for f in OUT_DIR.iterdir() if f.is_file()) / 1e6
    print(f"  [5/5] Router={((rb_bytes + raux_bytes) / 1e6):.1f} MB, Combiner+Gate={(cg_bytes / 1e3):.1f} KB")
    print(f"DONE in {time.perf_counter() - t0:.1f}s — Total on-device iOS model pack: {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
