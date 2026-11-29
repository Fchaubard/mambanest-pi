#!/usr/bin/env python3
"""Build the folder of release assets: every weight file under a flat name, and the manifest the runtime reads.

    python3 scripts/make_release.py --manifest <source manifest.json> --from <folder> [--from <folder> ...] [--out release_staging]

The source manifest lists the files of a build with their sizes and SHA-256 (``head``, ``seed``, ``experts``, ``router``),
each with a ``file`` path relative to a build folder. This script

  1. finds every file in the ``--from`` folders (the first folder that has it wins);
  2. checks its size and its SHA-256 against the source manifest: a wrong file stops the script;
  3. puts it into ``--out`` under a flat name (a hard link when the folders are on one disk, else a copy);
  4. writes ``manifest.json`` (format 2: flat names, the same sizes and checksums) and ``SHA256SUMS``.

GitHub release assets have no folders and GitHub rewrites unusual characters, so asset names hold only letters, digits,
``.``, ``_`` and ``-``:

    manifest.json   head_int8.safetensors   seed_int6.safetensors   router_tfidf.npz   expert_0-967_int6.safetensors ...

Run it again at any time: files already staged with the right size and checksum are kept. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
MODEL_KEYS = ("d_model", "n_blocks", "mixer", "d_state", "headdim", "expand", "d_conv", "vocab_size", "norm_eps")


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def expert_file(expert_id: str, bits: int) -> str:
    return f"expert_{str(expert_id).replace('.', '-')}_int{int(bits)}.safetensors"


def run_name(source: str) -> str:
    """The training run a file came from, without folders or notes (``pi-seed-x1-g/step_261556`` stays as it is)."""
    m = re.match(r"^[A-Za-z0-9._-]+/step_\d+$", str(source or ""))
    return m.group(0) if m else ""


def plan(src: dict) -> tuple[dict, list]:
    """The new manifest and the list of (source relative path, flat name, bytes, sha256)."""
    body_bits, head_bits = int(src["body_bits"]), int(src["head_bits"])
    files = []

    def entry(old: dict, name: str, **more) -> dict:
        assert SAFE_NAME.match(name), name
        files.append((old["file"], name, int(old["bytes"]), old["sha256"]))
        return {"file": name, "bytes": int(old["bytes"]), "sha256": old["sha256"], **more}

    man = {"format": 2, "name": "", "library": "pi", "group": int(src.get("group", 64)), "body_bits": body_bits, "head_bits": head_bits,
           "model": {k: src["model"][k] for k in MODEL_KEYS if k in src["model"]},
           "head": entry(src["head"], f"head_int{head_bits}.safetensors", bits=head_bits),
           "seed": entry(src["seed"], f"seed_int{body_bits}.safetensors", bits=body_bits, id="seed", run=run_name(src["seed"].get("source", ""))),
           "experts": [], "router": {}, "pi": {k: v for k, v in src.get("pi", {}).items() if k in ("tools", "tape", "window", "stride", "sampler", "min_after", "backoff")}}
    for e in sorted(src["experts"], key=lambda e: e["position"]):
        eid = str(e.get("vertex") or e["id"])
        man["experts"].append(entry(e, expert_file(eid, body_bits), id=eid, position=int(e["position"]), bits=body_bits))
    for kind, r in (src.get("router") or {}).items():
        if kind != "tfidf":
            raise SystemExit(f"this runtime has no {kind} router")
        man["router"][kind] = entry(r, "router_tfidf.npz", kind="tfidf", window=int(r.get("window", 256)), n_buckets=int(r["n_buckets"]), hidden=int(r["hidden"]), classes=list(r["classes"]))
    names = [f[1] for f in files]
    assert len(set(names)) == len(names), "two files got the same flat name"
    ids = {e["id"] for e in man["experts"]}
    unknown = [c for c in man["router"].get("tfidf", {}).get("classes", [])[1:] if c not in ids]
    if unknown:
        raise SystemExit(f"the router names experts the manifest does not have: {unknown[:5]}")
    return man, files


def stage(rel: str, name: str, size: int, sha: str, froms: list, out: Path) -> str:
    """Put one file into ``out``. Returns "kept", "linked" or "copied"."""
    dest = out / name
    if dest.exists() and dest.stat().st_size == size and sha256_file(dest) == sha:
        return "kept"
    src = next((Path(d) / rel for d in froms if (Path(d) / rel).is_file()), None)
    if src is None:
        raise FileNotFoundError(rel)
    if src.stat().st_size != size:
        raise ValueError(f"{src}: {src.stat().st_size} bytes, the manifest says {size}")
    got = sha256_file(src)
    if got != sha:
        raise ValueError(f"{src}: SHA-256 {got[:16]}..., the manifest says {sha[:16]}...")
    dest.unlink(missing_ok=True)
    try:
        os.link(src, dest)
        return "linked"
    except OSError:
        shutil.copyfile(src, dest)
        return "copied"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="the source manifest of the build")
    ap.add_argument("--from", dest="froms", action="append", required=True, help="a folder that holds files of the build (repeat for more folders)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "release_staging"))
    ap.add_argument("--name", default="weights-v1", help="the release tag these assets are for (written into the manifest)")
    a = ap.parse_args(argv)
    src = json.loads(Path(a.manifest).expanduser().read_text())
    man, files = plan(src)
    man["name"] = a.name
    froms = [Path(f).expanduser() for f in a.froms]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    need = sum(f[2] for f in files)
    free = shutil.disk_usage(out).free
    print(f"{len(files)} files, {need / 1e9:.2f} GB; {free / 1e9:.1f} GB free at {out} (hard links take no room)")
    counts, missing = {"kept": 0, "linked": 0, "copied": 0}, []
    for i, (rel, name, size, sha) in enumerate(files):
        try:
            counts[stage(rel, name, size, sha, froms, out)] += 1
        except FileNotFoundError:
            missing.append(rel)
        except ValueError as ex:
            print(f"WRONG FILE: {ex}", file=sys.stderr)
            return 1
        if (i + 1) % 16 == 0 or i + 1 == len(files):
            print(f"  {i + 1} of {len(files)} checked")
    if missing:
        print(f"{len(missing)} files are in none of the --from folders:", file=sys.stderr)
        for rel in missing:
            print(f"  {rel}", file=sys.stderr)
        return 1
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    sums = [(sha, name) for _rel, name, _size, sha in files] + [(sha256_file(out / "manifest.json"), "manifest.json")]
    (out / "SHA256SUMS").write_text("".join(f"{sha}  {name}\n" for sha, name in sorted(sums, key=lambda x: x[1])))
    extra = sorted(p.name for p in out.iterdir() if p.name not in {n for _s, n in sums} | {"SHA256SUMS"})
    if extra:
        print(f"note: {len(extra)} files in {out} are not part of this release and would be uploaded too: {extra[:5]}", file=sys.stderr)
    base = man["head"]["bytes"] + man["seed"]["bytes"] + sum(r["bytes"] for r in man["router"].values())
    print(f"staged in {out}: {counts['linked']} linked, {counts['copied']} copied, {counts['kept']} already there; every SHA-256 matches")
    print(f"first start downloads {base / 1e6:.1f} MB (output layer, seed, router); {len(man['experts'])} experts are {sum(e['bytes'] for e in man['experts']) / 1e9:.2f} GB more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
