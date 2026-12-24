"""A four-body system as a BUNDLE the PyTorch pi runtime loads (``pi_harness/runtime/torch_mix.py``): the router, the combiner, the list
of experts (PIMIX.md, part B step 6).

    python -m pi_harness.mix.export --label g --choice mamba:pair --variant rich+conf+hid:gru:192 --name g-mp-gru
    python -m pi_harness.mix.export --label g --choice tfidf_user --variant "" --name g-tu-router        # the router's own weights, no combiner

Reads ``mix/comb/<label>_<choice>.pt`` (``mix/comb.py``: the router or its name, the networks, the feature statistics) and the seed's
context projection ``mix/hid/<seed tag>/pca64.npz``. Writes ``pi_harness/mix/bundle/<name>/`` on Wasabi: ``spec.json``, ``router.pt``,
``combiner.safetensors``. ``--cadence turn`` asks the router again before every assistant turn (use it with a ``<choice>@turn`` combiner)."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import common as C


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--choice", required=True)
    ap.add_argument("--variant", default="rich+conf+hid:gru:192", help="the combiner; empty = none (the router's weights)")
    ap.add_argument("--cadence", default="", help="once | turn (default: turn for a <choice>@turn, else once)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--corr", default="", help="the tag of a mix/cstudy.py run of this label (mix/comb/<label>_<choice>_cs-<tag>.pt): the bundle gets its logit correction "
                                               "(runtime/corr.py) and that run's recurrent combiner as the maker of its inputs")
    ap.add_argument("--corr_spec", default="corr:192:32")
    ap.add_argument("--base_router", default="", help="choice mamba:repl: the base Mamba router (e.g. e12a-full) whose top k the bundle keeps; the comb file's router "
                                                     "becomes the second router that may replace the last slot")
    ap.add_argument("--base_head", default="pair")
    a = ap.parse_args(argv)
    import torch
    from safetensors.numpy import save_file
    from pi_harness import store
    from soma_bptt.chat.node import combiner_arrays
    s3, rs = store.mine(), store.research()
    W = C.work() / "bundle" / a.name
    W.mkdir(parents=True, exist_ok=True)
    nm = f"{a.label}_{a.choice.replace(':', '-').replace('@', '-').replace('/', '-')}{a.tag}"
    f = W / "comb.pt"
    if a.corr:                                                        # a study run: the same fields as a mix/comb.py file, from its record and the stored choice
        from pi_harness.mix.cstudy import BASE
        if "," in a.corr:                                             # several runs: the one with the lowest loss on the held-out tenth of the fit sets
            held = {t: (s3.read_json(f"mix/comb/{nm}_cs-{t}.json") or {}).get("held_out", {}).get(a.corr_spec, float("inf")) for t in a.corr.split(",")}
            a.corr = min(held, key=held.get)
            print(f"[export] held-out loss of {a.corr_spec} by run: {held}; taken: {a.corr}", flush=True)
        nm = f"{nm}_cs-{a.corr}"
        s3.client.download_file(s3.bucket, s3.key(f"mix/comb/{nm}.pt"), str(f))
        cs = torch.load(f, map_location="cpu", weights_only=False)
        s3.client.download_file(s3.bucket, s3.key(f"mix/cfeat/{a.label}/choice.npz"), str(W / "choice.npz"))
        with np.load(W / "choice.npz") as z:
            names, lw0 = [str(x) for x in z["names"]], float(z["lw_eval"][0, 0])
        meta = cs["meta"]
        assert meta["choice"] == a.choice and a.corr_spec in cs["nets"], (meta["choice"], list(cs["nets"]))
        ck = {"router": meta["router"], "swap": meta["swap"], "seed": meta["seed"], "k": meta["k"], "experts": names, "stats": cs["stats"], "models": {a.variant: cs["c2"]["c2:" + BASE]},
              "router_seed_weight": float(np.exp(lw0)) if meta["router"].get("head") != "nll_seed" else None, "fixed_seed_weight": None}
        assert a.variant == BASE, "the correction reads the inputs of " + BASE
    else:
        s3.client.download_file(s3.bucket, s3.key(f"mix/comb/{nm}.pt"), str(f))
        ck = torch.load(f, map_location="cpu", weights_only=False)
    r = ck["router"]
    assert r is not None, "a hindsight choice is a ceiling, not a system"
    keys = dict(C.pool(rs, ck.get("swap") or ""))
    spec = {"name": a.name, "seed": ck["seed"], "choice": a.choice, "k": int(ck["k"]), "cadence": a.cadence or ("turn" if a.choice.endswith("@turn") else "once"),
            "experts": list(ck["experts"]), "expert_keys": [keys[c] for c in ck["experts"]], "router_seed_weight": ck.get("router_seed_weight") or ck.get("fixed_seed_weight"),
            "weights": "combiner" if a.variant else "router", "source": f"mix/comb/{nm}.pt"}
    if r["kind"] == "tfidf":
        torch.save({"state": r["state"], "idf": r["idf"], "read": r["read"]}, W / "router.pt")
        spec["router"] = {"kind": "tfidf", "file": "router.pt", "read": r["read"]}
    elif r["kind"] == "rzoo":                                           # a router of mix/rzoo.py: the probe on the seed's own state
        assert r["name"].endswith("/probe"), "of the rzoo designs only the probe is in the runtime"
        s3.client.download_file(s3.bucket, s3.key(f"mix/rzoo/{r['name']}.pt"), str(W / "probe.pt"))
        torch.save({"state": torch.load(W / "probe.pt", map_location="cpu")}, W / "router.pt")
        spec["router"] = {"kind": "probe", "file": "router.pt", "name": r["name"]}
    elif ":repl" in a.choice:                                         # keep-or-replace (PIMIX 18.16): base router + the replacing router
        assert a.base_router, "--base_router"
        s3.client.download_file(s3.bucket, s3.key(f"mix/mrouter/{a.base_router}/router.pt"), str(W / "router.pt"))
        s3.client.download_file(s3.bucket, s3.key(f"mix/mrouter/{r['name']}/router.pt"), str(W / "router_repl.pt"))
        spec["router"] = {"kind": "mamba", "file": "router.pt", "head": a.base_head, "name": a.base_router}
        spec["repl"] = {"kind": "mamba", "file": "router_repl.pt", "head": r["head"], "name": r["name"]}
    else:
        s3.client.download_file(s3.bucket, s3.key(f"mix/mrouter/{r['name']}/router.pt"), str(W / "router.pt"))
        spec["router"] = {"kind": "mamba", "file": "router.pt", "head": r["head"], "name": r["name"]}
    if ck.get("reroute_every"):
        spec["reroute_every"] = int(ck["reroute_every"])
    if ck.get("hidden_combiner"):
        torch.save(ck["hidden_combiner"], W / "hidden_combiner.pt")
        spec.update(mix_space="hidden", weights="combiner", cadence=ck["cadence"])
        spec["combiner"] = {"kind": "hidden", "file": "hidden_combiner.pt", "input_set": "hidden"}
    elif a.variant:
        hp = W / "pca.npz"
        s3.client.download_file(s3.bucket, s3.key(f"mix/hid/{C.seed_tag(ck['seed'])}/pca64.npz"), str(hp))
        with np.load(hp) as z:
            mean, comp, scale = z["mean"], z["components"], z["scale"]
        mu, sd = (t.float().numpy() for t in ck["stats"])
        arrays, info = combiner_arrays(ck["models"][a.variant], mu, sd, mean, comp, scale)
        save_file(arrays, str(W / "combiner.safetensors"))
        spec["combiner"] = {"file": "combiner.safetensors", "info": info}
    if ck.get("cache_lw") is not None:                                # P2: the session copy cache is the last member column (mix/comb.py --cache_ppm)
        spec["cache"] = {"kind": "ppm2", "orders": 8, "lw": float(ck["cache_lw"])}
    if a.corr:
        sd = cs["nets"][a.corr_spec]
        save_file({k: v.float().numpy() for k, v in sd.items()}, str(W / "corr.safetensors"))
        spec["correction"] = {"file": "corr.safetensors", "spec": a.corr_spec, "union": 4, "clamp": 8.0, "weights": int(sum(v.numel() for v in sd.values())), "source": f"mix/comb/{nm}.pt"}
    (W / "spec.json").write_text(json.dumps(spec, indent=1))
    for fn in ("router.pt", "router_repl.pt", "hidden_combiner.pt", "combiner.safetensors", "corr.safetensors", "spec.json"):                # spec.json last: the bundle is there iff it is
        if (W / fn).exists():
            assert store.put_new(s3, W / fn, f"mix/bundle/{a.name}/{fn}"), f"mix/bundle/{a.name}/{fn} exists: choose another --name"
    print(f"[export] bundle {a.name}: {spec['router']}, weights {spec['weights']}, cadence {spec['cadence']}, {len(spec['experts'])} experts", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
