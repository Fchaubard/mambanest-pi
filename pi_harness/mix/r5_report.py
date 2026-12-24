"""Tables of PIMIX.md section 13 (pool e5 = 130 experts, and the library-size curve), from the result files on Wasabi. JSON only: runs on the laptop.

    python -m pi_harness.mix.r5_report pidev e5                 # PI-dev nats by kind of text: seed, router, + GRU, + correction; where the tool sessions go
    python -m pi_harness.mix.r5_report pi e5                    # real pi: hard-dev, hard-test, 60 probes, 52 tasks, two runs
    python -m pi_harness.mix.r5_report curve [--out <folder>]   # N = 4 .. 130: PI-dev nats and hard-dev; curve.json and curve.png"""
from __future__ import annotations

import argparse
import json
import sys

GRU = "rich+conf+hid:gru:192"
KINDS = ("chat", "long answers", "memory chats", "pi tool sessions")
NS = (4, 8, 16, 32, 64, 128, 130)


def lab(n: int) -> str:
    return "e5" if n == 130 else f"e5n{n}"


def comb_rows(j: dict) -> dict:
    """{row: {"all": loss, kind: loss}} of a mix/comb.py result (its groups are set x kind x first/later turn)."""
    gt = j["group_tokens"]
    out = {}
    for name, r in j["rows"].items():
        gs = r["group_loss_sums"]
        d = {"all": r["loss"]}
        for ki, k in enumerate(KINDS):
            idx = [s * 8 + ki * 2 + l for s in range(len(gt) // 8) for l in (0, 1)]
            n = sum(gt[i] for i in idx)
            d[k] = sum(gs[i] for i in idx) / n if n else float("nan")
        out[name] = d
    return out


def cs_rows(j: dict) -> dict:
    out = {}
    for name, r in j["rows"].items():
        d, tot = {}, 0
        for k in KINDS:
            n = sum(s.get("by_kind", {}).get(k, {}).get("tokens", 0) for s in r["by_set"].values())
            d[k] = sum(s["by_kind"][k]["loss"] * s["by_kind"][k]["tokens"] for s in r["by_set"].values() if k in s.get("by_kind", {})) / n if n else float("nan")
        n = sum(s["tokens"] for s in r["by_set"].values())
        d["all"] = sum(s["all"] * s["tokens"] for s in r["by_set"].values()) / n
        out[name] = d
    return out


def best_corr(s3, label: str, tags=("c8", "c40", "c80")):
    held = {}
    for t in tags:
        j = s3.read_json(f"mix/comb/{label}_mamba-amin_cs-{t}.json")
        if j and "corr:192:32" in j.get("held_out", {}):
            held[t] = (j["held_out"]["corr:192:32"], j)
    if not held:
        return None, None, {}
    t = min(held, key=lambda x: held[x][0])
    return t, held[t][1], {k: v[0] for k, v in held.items()}


def score(s3, key: str):
    j = s3.read_json(key)
    if not j:
        return None
    d = j["summary"]
    if "success" in d:
        return int(d["success"])
    k = d.get("success_by_kind", d.get("by_kind", {}))
    return int(d.get("ok", sum(int(v.split("/")[0]) for v in k.values())))


def pidev(s3, label: str) -> None:
    fmt = lambda d, s: " | ".join(f"{d[k]:.4f} ({d[k] - s[k]:+.4f})" for k in ("all",) + KINDS)      # noqa: E731
    print(f"| System, pool {label} | " + " | ".join(("all",) + KINDS) + " |\n|---|" + "---|" * 5)
    seed = None
    for ch, what in (("mamba-amin", "router `amin`, once per session"), ("mamba-amin-turn", "router `amin`, at every turn"), ("mamba-pair", "router `pair`, once per session"), ("mamba-pair-turn", "router `pair`, at every turn")):
        j = s3.read_json(f"mix/comb/{label}_{ch}.json")
        if not j:
            print(f"| {what}: missing |")
            continue
        R = comb_rows(j)
        if seed is None:
            seed = R["seed"]
            toks = [sum(j["group_tokens"][s * 8 + ki * 2 + l] for s in range(len(j["group_tokens"]) // 8) for l in (0, 1)) for ki in range(4)]
            print(f"| tokens | {sum(toks):,} | " + " | ".join(f"{t:,}" for t in toks) + " |")
            print(f"| pi seed alone | " + " | ".join(f"{seed[k]:.4f}" for k in ("all",) + KINDS) + " |")
        print(f"| {what}: its own weights (seed {j.get('router_seed_weight')}) | {fmt(R['router'], R['seed'])} |")
        print(f"| {what} + GRU 192 | {fmt(R[GRU], R['seed'])} |")
        print(f"|   BOUND per-token oracle of the four | {fmt(R['token'], R['seed'])} |")
        te = j.get("tool_experts", {}).get("by_kind", {})
        wk = j["rows"][GRU].get("weights_by_kind", {})
        for k in KINDS:
            if k in te:
                print(f"    [{what}] {k}: a tool expert among the three on {100 * te[k]['share_with_a_tool_expert_chosen']:.1f}% of tokens (both: {100 * te[k]['share_with_both_chosen']:.1f}%); router weight on tool experts "
                      f"{te[k]['router_weight_on_tool_experts']:.3f}, on the seed {te[k]['router_weight_on_the_seed']:.3f}; GRU: tool experts {wk.get(k, {}).get('tool_experts', float('nan')):.3f}, seed {wk.get(k, {}).get('seed', float('nan')):.3f}")
        print(f"    [{what}] held-out PI-router: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in j['held_out'].items()})}; diversity {j['diversity']}")
    tag, j, held = best_corr(s3, label) if label == "e5" else ("c40",) + ((s3.read_json(f"mix/comb/{label}_mamba-amin_cs-c40.json"),) * 1) + ({},)
    if j:
        R = cs_rows(j)
        print(f"| (study run {tag}) pi seed alone | " + " | ".join(f"{R['seed'][k]:.4f}" for k in ("all",) + KINDS) + " |")
        print(f"| (study run {tag}) router `amin` per session + GRU 192 | {fmt(R['c2:' + GRU], R['seed'])} |")
        print(f"| **router `amin` per session + logit correction** (run {tag}) | {fmt(R['corr:192:32'], R['seed'])} |")
        print(f"    held-out PI-router by run: {held}; true token in the union: {j.get('true_token_in_union')}")
        for t in ("c8", "c40", "c80"):
            jj = s3.read_json(f"mix/comb/{label}_mamba-amin_cs-{t}.json")
            if jj:
                print(f"    {t} held-out by epoch: " + ", ".join(f"{e['held']:.4f}" for e in jj["history"].get("corr:192:32", [])))


def pi(s3, label: str, systems=(("ms-gru", "msg"), ("mt-gru", "mtg"), ("ms-corr", "msc"))) -> None:
    print("| System | hard-dev r1 / r2 | hard-test r1 / r2 | 60 probes r1 / r2 | 52 tasks r1 / r2 |\n|---|---|---|---|---|")
    t = label.replace("-", "")
    for b, s in systems:
        g = lambda k: [score(s3, k.format(i=i)) for i in (1, 2)]                 # noqa: E731
        cells = [g(f"eval/probes/hard-dev_{t}{s}_{{i}}.json"), g(f"eval/probes/hard-test_{t}{s}_{{i}}.json"), g(f"eval/probes/mix-{label}-{b}_p{{i}}.json"), g(f"eval/tasks/mix-{label}-{b}_t{{i}}.json")]
        print(f"| {label}-{b} | " + " | ".join(" / ".join("?" if x is None else str(x) for x in c) for c in cells) + " |")


def curve(s3, out: str) -> None:
    rows = []
    for n in NS:
        L = lab(n)
        r = {"N": n, "label": L}
        j = s3.read_json(f"mix/comb/{L}_mamba-amin.json")
        if j:
            R = comb_rows(j)
            for nm, key in (("seed", "seed"), ("router", "router"), ("gru", GRU), ("oracle", "token")):
                r[nm] = R[key]["all"]
                r[nm + "_tool"] = R[key]["pi tool sessions"]
                r[nm + "_chat"] = R[key]["chat"]
            r["held_gru"] = j["held_out"].get(GRU)
        tag, jc, _ = best_corr(s3, L) if n == 130 else ("c40", s3.read_json(f"mix/comb/{L}_mamba-amin_cs-c40.json"), {})
        if jc:
            R = cs_rows(jc)
            r["corr"], r["corr_tool"], r["corr_chat"], r["corr_run"] = R["corr:192:32"]["all"], R["corr:192:32"]["pi tool sessions"], R["corr:192:32"]["chat"], tag
            r["gru_cs"] = R["c2:" + GRU]["all"]
        t = L.replace("-", "")
        for s, nm in (("msg", "hard_dev_gru"), ("msc", "hard_dev_corr")):
            r[nm] = [score(s3, f"eval/probes/hard-dev_{t}{s}_{i}.json") for i in (1, 2)]
        rows.append(r)
    f4 = lambda x: "" if x is None else f"{x:.4f}"                                     # noqa: E731
    print("| N experts | PI-dev: router | + GRU | + correction | tool sessions: router | + GRU | + correction | hard-dev GRU r1 / r2 | hard-dev correction r1 / r2 |\n|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        hd = lambda v: " / ".join("?" if x is None else str(x) for x in v)                # noqa: E731
        print(f"| {r['N']} | {f4(r.get('router'))} | {f4(r.get('gru'))} | {f4(r.get('corr'))} | {f4(r.get('router_tool'))} | {f4(r.get('gru_tool'))} | {f4(r.get('corr_tool'))} | {hd(r['hard_dev_gru'])} | {hd(r['hard_dev_corr'])} |")
    seed = next((r["seed"] for r in rows if "seed" in r), None)
    print(f"pi seed alone: {f4(seed)}")
    if out:
        from pathlib import Path
        d = Path(out)
        d.mkdir(parents=True, exist_ok=True)
        (d / "curve.json").write_text(json.dumps({"rows": rows, "seed": seed}, indent=1))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("no matplotlib here: curve.json only")
            return
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
        xs = [r["N"] for r in rows]
        for a_, keys, title, ylab in ((ax[0], (("router", "router alone"), ("gru", "+ GRU combiner"), ("corr", "+ logit correction")), "PI-dev, all 5.8M assistant tokens", "nats per token"),
                                      (ax[1], (("router_tool", "router alone"), ("gru_tool", "+ GRU combiner"), ("corr_tool", "+ logit correction")), "PI-dev, tool sessions only (204k tokens)", "nats per token")):
            for k, nm in keys:
                pts = [(r["N"], r[k]) for r in rows if r.get(k) is not None]
                if pts:
                    a_.plot([xs.index(p[0]) for p in pts], [p[1] for p in pts], marker="o", label=nm)
            sk = "seed_tool" if "tool" in keys[0][0] else "seed"
            sv = next((r[sk] for r in rows if sk in r), None)
            if sv is not None:
                a_.axhline(sv, color="gray", ls="--", lw=1, label="pi seed alone (release v3)")
            a_.set_xticks(range(len(xs))); a_.set_xticklabels([str(x) for x in xs]); a_.set_xlabel("experts in the library (N)"); a_.set_ylabel(ylab); a_.set_title(title); a_.legend(fontsize=8); a_.grid(alpha=0.3)
        for k, nm in (("hard_dev_gru", "+ GRU combiner"), ("hard_dev_corr", "+ logit correction")):
            pts = [(r["N"], sum(v for v in r[k] if v is not None) / max(1, sum(v is not None for v in r[k]))) for r in rows if any(v is not None for v in r[k])]
            if pts:
                ax[2].plot([xs.index(p[0]) for p in pts], [p[1] for p in pts], marker="o", label=nm)
        ax[2].axhline(15.5, color="gray", ls="--", lw=1, label="pi seed alone (release v3): 16, 15")
        ax[2].axhline(23, color="tab:green", ls=":", lw=1, label="e1tu: 23, 23")
        ax[2].set_xticks(range(len(xs))); ax[2].set_xticklabels([str(x) for x in xs]); ax[2].set_xlabel("experts in the library (N)"); ax[2].set_ylabel("tasks solved of 52 (mean of two runs)")
        ax[2].set_title("hard-dev in real pi 1.6.1"); ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)
        fig.suptitle("Four bodies (pi seed + the router's 3), library cut to its first N experts; router, GRU and correction retrained per N. The two tool-session experts enter at N = 130 (x axis: equal steps, not to scale).", fontsize=9)
        fig.tight_layout()
        fig.savefig(d / "curve.png", dpi=130)
        print(f"wrote {d / 'curve.json'} and {d / 'curve.png'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("pidev", "pi", "curve"))
    ap.add_argument("label", nargs="?", default="e5")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from pi_harness import store
    s3 = store.mine()
    if a.what == "pidev":
        pidev(s3, a.label)
    elif a.what == "pi":
        pi(s3, a.label, (("ms-gru", "msg"), ("mt-gru", "mtg"), ("pt-gru", "ptg"), ("pr-gru", "prg"), ("ms-corr", "msc")) if a.label == "e5" else (("ms-gru", "msg"), ("ms-corr", "msc")))
    else:
        curve(s3, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
