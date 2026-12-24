"""safetensors export: ``trunk.safetensors`` (everything resident) + one ``set_{e}.safetensors`` per
expert set (the paged part) + ``config.json`` (model config, tokenizer table, tensor manifest).
Loaded by ``soma_bptt/mlx/soma_decode.py`` and by ``load_export`` (torch round-trip check)."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from ..data.tokenizer import get_tokenizer
from .config import SomaConfig
from .soma import SomaLM

FORMAT_VERSION = 1


def export_safetensors(model: SomaLM, out_dir: str | Path, dtype: str = "float32") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg
    td = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    sd = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    trunk = {k: v.to(td).contiguous() for k, v in sd.items() if ".ffn." not in k}
    save_file(trunk, str(out / "trunk.safetensors"), metadata={"format": "soma-bptt", "version": str(FORMAT_VERSION)})
    set_files = []
    for e in range(cfg.n_sets):
        tensors = {k: v[e].to(td).contiguous() for k, v in sd.items() if ".ffn." in k}
        fn = f"set_{e:02d}.safetensors"
        save_file(tensors, str(out / fn), metadata={"format": "soma-bptt-set", "set": str(e)})
        set_files.append(fn)
    manifest = {"format_version": FORMAT_VERSION, "dtype": dtype, "model": cfg.to_dict(), "config_hash": cfg.hash(),
                "tokenizer": get_tokenizer().to_json(), "trunk_file": "trunk.safetensors", "set_files": set_files,
                "n_params_trunk": sum(v.numel() for v in trunk.values()),
                "n_params_per_set": sum(v.numel() for k, v in sd.items() if ".ffn." in k) // cfg.n_sets}
    (out / "config.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def load_export(in_dir: str | Path, device="cpu") -> SomaLM:
    """Inverse of export_safetensors (used by tests to prove the round trip)."""
    d = Path(in_dir)
    manifest = json.loads((d / "config.json").read_text())
    cfg = SomaConfig.from_dict(manifest["model"])
    model = SomaLM(cfg)
    sd = load_file(str(d / manifest["trunk_file"]))
    sets = [load_file(str(d / fn)) for fn in manifest["set_files"]]
    for k in sets[0]:
        sd[k] = torch.stack([s[k] for s in sets], dim=0)
    missing, unexpected = model.load_state_dict({k: v.to(torch.float32) for k, v in sd.items()}, strict=True)
    return model.to(device)
