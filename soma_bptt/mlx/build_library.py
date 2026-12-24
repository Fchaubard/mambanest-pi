"""Build an assembly library for the MLX decoder (spec v1.0 section 8):

    python -m soma_bptt.mlx.build_library --out library --seed runs/seed/step_N --cluster_file clusters_kN.pt \\
        --assemblies runs/seed_m0/step_M,runs/seed_m1/step_M,...        # in cluster order (assembly k = cluster k)

library/config.json   {"n_assemblies": N, "seed": "seed", "assemblies": ["asm_00000", ...], "cluster": "clusters.npz", "model": cfg}
library/seed/         the seed export (trunk.safetensors: shared head, routing encoder, bank; set_00 unused)
library/asm_k/        one export per assembly (its trunk.safetensors holds the body; the head copy is ignored)
library/clusters.npz  idf (n_buckets,), centroids (K, n_buckets), n_buckets, content_vocab: the routing labeller
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..model.config import SomaConfig
from ..model.export import export_safetensors
from ..model.soma import SomaLM
from ..train.checkpoint import load_checkpoint


def export_ckpt(step_dir: str, out: Path, dtype: str = "float32") -> dict:
    st = json.loads((Path(step_dir) / "state.json").read_text())
    cfg = SomaConfig.from_dict(st["model"])
    model = SomaLM(cfg)
    load_checkpoint(step_dir, model, None, restore_rng=False)
    model.eval()
    return export_safetensors(model, out, dtype)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", required=True, help="the seed checkpoint dir (shared head)")
    ap.add_argument("--assemblies", required=True, help="comma-separated assembly checkpoint dirs, assembly k = cluster k")
    ap.add_argument("--cluster_file", required=True)
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_manifest = export_ckpt(args.seed, out / "seed", args.dtype)
    names = []
    for k, d in enumerate([s for s in args.assemblies.split(",") if s.strip()]):
        name = f"asm_{k:05d}"
        export_ckpt(d, out / name, args.dtype)
        names.append(name)
        print("exported", name, "<-", d, flush=True)
    cl = torch.load(args.cluster_file, map_location="cpu", weights_only=False)
    sd = cl if isinstance(cl, dict) and "centroids" in cl else cl.state_dict()
    np.savez(out / "clusters.npz", idf=sd["idf"].numpy().astype(np.float32), centroids=sd["centroids"].numpy().astype(np.float32),
             n_buckets=np.int64(sd["n_buckets"]), content_vocab=np.int64(sd["content_vocab"] if sd.get("content_vocab") is not None else -1))
    assert int(sd["K"]) == len(names), (sd["K"], len(names))
    (out / "config.json").write_text(json.dumps({"n_assemblies": len(names), "seed": "seed", "assemblies": names, "cluster": "clusters.npz",
                                                 "model": seed_manifest["model"]}, indent=1))
    print("library:", out, "assemblies:", len(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
