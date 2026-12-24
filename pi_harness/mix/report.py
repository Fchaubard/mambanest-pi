"""Tables of the pi mixture study from the result files (PIMIX.md): ``python -m pi_harness.mix.report ceil g`` | ``comb g``.

Every number is nats per scored (assistant) token; a difference is against the pi seed alone on the same tokens."""
from __future__ import annotations

import json
import sys

import numpy as np


def groups(res: dict, row: dict, base: dict) -> dict:
    """{column: (loss, difference to the seed)} for the report's columns: per set, per text kind (over the sets), first turn / later turns."""
    n = np.asarray(res["group_tokens"], dtype=np.float64).reshape(len(res["specs"]), 4, 2)
    s = np.asarray(row["group_loss_sums"], dtype=np.float64).reshape(n.shape)
    b = np.asarray(base["group_loss_sums"], dtype=np.float64).reshape(n.shape)
    out = {}

    def put(name, sel):
        t = n[sel].sum()
        if t > 0:
            out[name] = (s[sel].sum() / t, (s[sel].sum() - b[sel].sum()) / t, int(t))
    put("all", np.s_[:, :, :])
    for i, sp in enumerate(res["specs"]):
        put(sp, np.s_[i, :, :])
    for j, kd in enumerate(res["kinds"]):
        put(kd, np.s_[:, j, :])
    put("first assistant turn", np.s_[:, :, 0])
    put("later turns", np.s_[:, :, 1])
    return out


def table(res: dict, rows: list, cols: list) -> str:
    base = res["rows"]["seed"]
    g0 = groups(res, base, base)
    lines = ["| System | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols),
             "| pi seed alone (nats per assistant token) | " + " | ".join(f"{g0[c][0]:.4f}" if c in g0 else "" for c in cols) + " |",
             "| scored tokens | " + " | ".join(f"{g0[c][2]:,}" if c in g0 else "" for c in cols) + " |"]
    for name, label in rows:
        if name not in res["rows"]:
            continue
        g = groups(res, res["rows"][name], base)
        lines.append(f"| {label} | " + " | ".join(f"{g[c][1]:+.4f}" if c in g else "" for c in cols) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    from pi_harness import store
    kind, label = (argv or sys.argv[1:])[:2]
    s3 = store.mine()
    if kind == "ceil":
        res = s3.read_json(f"mix/ceil/{label}.json")
        cols = ["all"] + res["specs"] + res["kinds"] + ["first assistant turn", "later turns"]
        print(json.dumps({k: res[k] for k in ("counts", "experts_alone", "diversity", "read_lengths", "fixed3", "tree") if k in res}, indent=1))
        rows = []
        for c, cl in (("tfidf256", "tf-idf router, first 256 tokens (the released kind)"), ("tfidf_user", "tf-idf router, first user turn"), ("tfidf_turn", "tf-idf router, asked again every turn"),
                      ("fixed3", "the same 3 experts always (best on PI-router)"), ("hind_seg", "hindsight: 3 lowest-loss experts per segment"), ("hind_turn", "hindsight: 3 lowest-loss experts per turn"),
                      ("pair_seg", "hindsight: 3 experts that add most, per segment"), ("pair_turn", "hindsight: 3 experts that add most, per turn"),
                      ("tree:vertex", "tree's pick (whole segment), 2 bodies"), ("tree:vertex_user", "tree's pick (no system prompt), 2 bodies"), ("tree:vertex_req", "tree's pick (request only), 2 bodies")):
            for w, wl in (("router", "router's weights"), ("fixed", "one fixed seed weight"), ("em", "best fixed weights per unit, hindsight"), ("bayes", "online Bayes"), ("token", "per-token oracle")):
                rows.append((f"{c} | {w}", f"{cl}; {wl}"))
        rows.append(("token oracle over the seed and all 128", "per-token oracle over the seed and every expert"))
        print(table(res, rows, cols))
        print({k: (v.get("seed_weight"), v.get("mean_seed_weight")) for k, v in res["rows"].items() if "seed_weight" in v or "mean_seed_weight" in v})
    elif kind == "rzoo":
        res = s3.read_json(f"mix/rzoo/{label}.json")
        b = res["seed"]
        cols = [c for c in b if c not in ("after",)]
        print(f"seed alone: {b}; counts {res['counts']}")
        print("| Router design | Reads | Weights | " + " | ".join(f"{w}: {c}" for w in ("own weights", "one fixed seed weight") for c in cols) + " | best fixed weights per segment (all) | per-token oracle (all) | top 3 hold the best adder | trios |")
        for name, r in res["designs"].items():
            cells = []
            for w in ("own_weights", "one_fixed_seed_weight"):
                for c in cols:
                    cells.append(f"{r[w][c] - b[c]:+.4f}" if w in r and c in r[w] else "")
            print(f"| {name} | {r.get('reads', '')} | {r.get('weights', 0):,} | " + " | ".join(cells) + f" | {r['best_fixed_weights_per_segment']['all'] - b['all']:+.4f} | {r['per_token_oracle']['all'] - b['all']:+.4f} | "
                  f"{r['top3_hold_the_expert_that_adds_most']:.3f} | {r['diversity']['distinct_sets_of_three']} |")
    elif kind == "attn":
        choice = (argv or sys.argv[1:])[2]
        res = s3.read_json(f"mix/comb/{label}_{choice}.json")
        at = res.get("attn")
        print({k: res.get(k) for k in ("attn_error", "attn_eval_error") if res.get(k)})
        if at:
            print("fit:", {k: at[k] for k in ("fit_segments", "held_segments", "fit_tokens", "eval_every")}, "\nheld-out:", at["held_out"], "\nbaselines on the same held-out tokens:", at["held_out_baselines_same_tokens"])
            print("cost:", at["cost"])
            rows = at["rows"]
            sets = list(rows["seed"]["by_set"])
            print("| System (same draw of the eval segments) | " + " | ".join(f"{sp} all" for sp in sets) + " | " + " | ".join(f"{sp} after the read" for sp in sets) + " | AA proxy | seed weight |")
            for name, r in rows.items():
                bs = r["by_set"]
                print(f"| {name} | " + " | ".join(f"{bs[sp]['all']:.4f}" for sp in sets) + " | " + " | ".join(f"{bs[sp]['after']:.4f}" for sp in sets) + " | "
                      + " ".join(f"{bs[sp]['aa_index']:.4f}" for sp in sets if "aa_index" in bs[sp]) + " | " + " ".join(f"{bs[sp]['seed_weight_after']:.2f}" for sp in sets if "seed_weight_after" in bs[sp]) + " |")
        full = res["rows"]
        print("FULL sets:", {k: {kk: round(v[kk], 4) for kk in ("loss", "after", "aa_index") if kk in v} for k, v in full.items()})
    else:
        for key in sorted(k for k in s3.list_keys("mix/comb/") if k.rsplit("/", 1)[1].startswith(label + "_") and k.endswith(".json")):
            res = s3.read_json(key.split("/", 1)[1])
            cols = ["all"] + res["specs"] + res["kinds"] + ["first assistant turn", "later turns"]
            print(f"\n### choice {res['choice']}: diversity {res['diversity']}, router's mean seed weight {res['router_mean_seed_weight']:.3f}; held out of PI-router {res['held_out']}")
            rows = [("router", "router's weights"), ("fixed", "one fixed seed weight"), ("bayes", "online Bayes"), ("token", "per-token oracle")] + [(v, f"combiner {v}") for v in res["variants"]]
            print(table(res, rows, cols))
            print({v: {k: round(res["rows"][v][k], 3) for k in ("mean_seed_weight", "share_of_tokens_with_seed_weight_under_0.9", "share_under_0.5")} for v in res["variants"] if v in res["rows"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
