#!/usr/bin/env python3
"""Zero-copy APFS hard-link staging of MambaNest v2 Mac (`.safetensors` / `.npz`) + iOS (`.mbn` / `.tiktoken`)
weights into flat GitHub Release asset names (`/` -> `__`) for `https://github.com/Fchaubard/mambanest-pi/releases/tag/weights-v2`.

  - Hard-links every file <= 1.9 GB (`os.link`) so staging 18+ GB on the same volume uses 0 MB of extra disk space.
  - Records files > 1.9 GB (e.g. `4b/body_int6.safetensors`, 3.0 GB) in `OVERSIZE_SHARDS.tsv` so `publish_weights_v2.sh`
    extracts, uploads, and deletes one <=1.9 GB `.partN` shard at a time without duplicating 3 GB on disk.
  - Emits `UPLOAD_ORDER.txt` (core Mac startup + core iOS Metal pack + top experts first, remaining experts + 4b last)
    and `SHA256SUMS`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
GH_MAX_ASSET_BYTES = 1_900_000_000

PRIORITY_EXPERTS = [
    "pi81m-v2r11-human-chat-math",
    "pi81m-v2r11-liveweb-grounding",
    "pi81m-v2r11-memgpt-persona-recall",
    "pi81m-v2r11-python-algorithms",
    "pi81m-v2r11-workspace-refactor",
    "pi81m-v6-tools-s00",
    "pi81m-memgpt-prosecode",
    "self1",
    "0.89t",
    "0.273",
    "0.82t",
    "pi80m-t1c-c0-89",
    "pi80m-r19t-c0-89-s010",
    "pi81m-v2r5-plainchat-persona",
    "0.144",
    "0.290",
    "0.976",
    "pi81m-memgpt-edit",
    "pi81m-memgpt-traceback",
    "pi81m-memgpt-rounds",
]


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def link_or_copy(src: Path, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size == src.stat().st_size:
        return "kept"
    dest.unlink(missing_ok=True)
    try:
        os.link(src, dest)
        return "linked"
    except OSError:
        shutil.copy2(src, dest)
        return "copied"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mac-weights", default="/Users/francoischaubard/Downloads/MambaNest-Mac-Prof/weights")
    ap.add_argument("--ios-models", default="/Users/francoischaubard/Downloads/MambaNest-iOS/MambaNestApp/Resources/Models")
    ap.add_argument("--out", default="/Users/francoischaubard/Downloads/.mambanest_weights_v2_staging")
    ap.add_argument("--tier", choices=["core", "all"], default="all",
                    help="core = Mac 800m+all sub-4B seeds+top-24 experts + full iOS .mbn pack; all = every expert + 4b shards")
    args = ap.parse_args()

    mac_w = Path(args.mac_weights).expanduser().resolve()
    ios_m = Path(args.ios_models).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    man_path = mac_w / "pi-memgpt-4096" / "manifest_v5_8192_r2.json"
    man = json.loads(man_path.read_text())

    # (priority_bucket, flat_name, src_path, known_sha256_or_empty)
    plan: list[tuple[int, str, Path, str]] = []

    def add(prio: int, logical_rel: str, src: Path, sha: str = "") -> None:
        flat = logical_rel.strip("/").replace("/", "__")
        assert SAFE_NAME.match(flat), f"Unsafe GitHub asset name: {flat}"
        if src.is_file():
            plan.append((prio, flat, src, sha))

    # 1. Core pi-memgpt-4096 manifest, shared 81M head, seed, and router/combiner
    add(10, "pi-memgpt-4096/manifest_v5_8192_r2.json", man_path)
    add(11, f"pi-memgpt-4096/{man['head']['file']}", mac_w / "pi-memgpt-4096" / man["head"]["file"], man["head"].get("sha256", ""))
    if "seed" in man and isinstance(man["seed"], dict) and "file" in man["seed"]:
        add(12, f"pi-memgpt-4096/{man['seed']['file']}", mac_w / "pi-memgpt-4096" / man["seed"]["file"], man["seed"].get("sha256", ""))
    for _rk, rinfo in (man.get("router") or {}).items():
        if isinstance(rinfo, dict) and "file" in rinfo:
            add(13, f"pi-memgpt-4096/{rinfo['file']}", mac_w / "pi-memgpt-4096" / rinfo["file"], rinfo.get("sha256", ""))

    # 2. T-shirt v7 GRPO seeds (`800m` + `40m` drafter first, then remaining sub-4B seeds, then `4b`)
    ts_dir = mac_w / "tshirt_seeds_grpo_v7"
    add(14, "tshirt_seeds_grpo_v7/dual_width_gate_mlp64.safetensors", ts_dir / "dual_width_gate_mlp64.safetensors")
    for sz, prio in [("800m", 15), ("40m", 16), ("80m", 25), ("400m", 26), ("8m", 27), ("4m", 28), ("800k", 29), ("400k", 30), ("80k", 31)]:
        sdir = ts_dir / sz
        mp = sdir / "meta.json"
        if mp.is_file():
            smeta = json.loads(mp.read_text())
            add(prio, f"tshirt_seeds_grpo_v7/{sz}/meta.json", mp)
            for role in ("body", "head"):
                if role in smeta and isinstance(smeta[role], dict):
                    fn = smeta[role]["file"]
                    add(prio, f"tshirt_seeds_grpo_v7/{sz}/{fn}", sdir / fn, str(smeta[role].get("sha256", "")))

    # 3. iOS Metal `.mbn` model pack (core 800m + 8 experts at prio 20, extra T-shirt seeds at prio 32)
    if ios_m.is_dir():
        for p in sorted(ios_m.iterdir()):
            if not p.is_file() or p.name.startswith("."):
                continue
            is_extra_ios_seed = any(p.name.startswith(f"seed_{s}_") for s in ("400m", "80m", "40m", "8m"))
            add(32 if is_extra_ios_seed else 20, f"ios/{p.name}", p)

    # 4. Routed 81M expert bodies (top priority experts at prio 18, remaining cached experts at prio 50)
    prio_set = { nm: idx for idx, nm in enumerate(PRIORITY_EXPERTS) }
    for exp in man.get("experts", []):
        vid = str(exp.get("vertex") or exp.get("id") or "")
        rel_f = exp.get("file", "")
        if not rel_f:
            continue
        fp = mac_w / "pi-memgpt-4096" / rel_f
        if not fp.is_file():
            continue
        if vid in prio_set:
            add(18, f"pi-memgpt-4096/{rel_f}", fp, exp.get("sha256", ""))
        elif args.tier == "all":
            add(50, f"pi-memgpt-4096/{rel_f}", fp, exp.get("sha256", ""))

    # 5. Optional 4B T-shirt seed (`body_int6.safetensors` is 3.0 GB > 2.0 GiB -> recorded in OVERSIZE_SHARDS.tsv)
    if args.tier == "all" and (ts_dir / "4b" / "meta.json").is_file():
        mp4 = ts_dir / "4b" / "meta.json"
        smeta4 = json.loads(mp4.read_text())
        add(60, "tshirt_seeds_grpo_v7/4b/meta.json", mp4)
        for role in ("head", "body"):
            if role in smeta4 and isinstance(smeta4[role], dict):
                fn4 = smeta4[role]["file"]
                add(60, f"tshirt_seeds_grpo_v7/4b/{fn4}", ts_dir / "4b" / fn4, str(smeta4[role].get("sha256", "")))

    # Deduplicate by flat_name while keeping highest priority (lowest prio number)
    plan.sort(key=lambda x: (x[0], x[1]))
    seen: set[str] = set()
    deduped: list[tuple[int, str, Path, str]] = []
    for item in plan:
        if item[1] not in seen:
            seen.add(item[1])
            deduped.append(item)

    counts = {"kept": 0, "linked": 0, "copied": 0, "oversize": 0}
    upload_order: list[str] = []
    oversize_rows: list[str] = []
    sha_rows: list[tuple[str, str]] = []
    total_bytes = 0

    for idx, (_prio, flat, src, known_sha) in enumerate(deduped, 1):
        sz = src.stat().st_size
        total_bytes += sz
        sha = known_sha or sha256_file(src)
        if sz > GH_MAX_ASSET_BYTES:
            counts["oversize"] += 1
            n_shards = (sz + GH_MAX_ASSET_BYTES - 1) // GH_MAX_ASSET_BYTES
            for s_i in range(n_shards):
                off = s_i * GH_MAX_ASSET_BYTES
                slen = min(GH_MAX_ASSET_BYTES, sz - off)
                shard_name = f"{flat}.part{s_i}"
                oversize_rows.append(f"{shard_name}\t{src}\t{off}\t{slen}")
                upload_order.append(f"SHARD\t{shard_name}\t{src}\t{off}\t{slen}")
            sha_rows.append((sha, f"{flat} (stitched from {n_shards} shards)"))
        else:
            st = link_or_copy(src, out / flat)
            counts[st] += 1
            upload_order.append(f"FILE\t{flat}\t{sz}")
            sha_rows.append((sha, flat))
        if idx % 25 == 0 or idx == len(deduped):
            print(f"  [{idx}/{len(deduped)}] staged ({total_bytes / 1e9:.2f} GB logical)")

    (out / "UPLOAD_ORDER.tsv").write_text("\n".join(upload_order) + "\n")
    (out / "OVERSIZE_SHARDS.tsv").write_text(("\n".join(oversize_rows) + "\n") if oversize_rows else "")
    (out / "SHA256SUMS").write_text("".join(f"{s}  {n}\n" for s, n in sha_rows))

    print(
        f"Staged {len(deduped)} logical assets ({total_bytes / 1e9:.2f} GB) in {out}: "
        f"linked={counts['linked']}, kept={counts['kept']}, copied={counts['copied']}, oversize_sharded={counts['oversize']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
