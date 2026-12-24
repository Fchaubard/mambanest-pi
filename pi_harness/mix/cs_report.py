"""Tables of the combiner design study (``mix/cstudy.py``), from its result files on Wasabi. JSON only: runs on the laptop.

    python -m pi_harness.mix.cs_report r            # the research library
    python -m pi_harness.mix.cs_report e1 --curves  # pool e1, with the held-out loss by epoch

Every job trains its own copy of the recurrent combiner ``rich+conf+hid:gru:192``; a design's difference is taken against the copy of
ITS job (same tokens, same split), and the copies' spread over the jobs is printed: it is the noise of a retraining."""
from __future__ import annotations

import argparse
import sys

BASE = "c2:rich+conf+hid:gru:192"
CHOICE = {"r": "rgrid", "e1": "mamba-pair", "rs": "rgrid", "e1s": "mamba-pair"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label")
    ap.add_argument("--curves", action="store_true")
    a = ap.parse_args(argv)
    from pi_harness import store
    s3 = store.mine()
    pre = f"mix/comb/{a.label}_{CHOICE[a.label]}_cs-"
    keys = sorted(k for k in s3.list_keys(pre) if k.endswith(".json"))
    res = {k.rsplit("_cs-", 1)[1][:-5]: s3.read_json(k.split("pi_harness/", 1)[1]) for k in keys}
    if not res:
        print("no result under", pre)
        return 1
    any_ = next(iter(res.values()))
    sets = list(any_["rows"]["seed"]["by_set"])

    def cols(r):
        out = [r["by_set"][s]["all"] for s in sets]
        aa = [r["by_set"][s]["aa_index"] for s in sets if "aa_index" in r["by_set"][s]]
        return out + aa
    head = [s.split(":")[1] for s in sets] + (["AA proxy"] if any("aa_index" in any_["rows"]["seed"]["by_set"][s] for s in sets) else [])
    print(f"sets: {', '.join(f'{s} ({any_['rows']['seed']['by_set'][s]['tokens']:,} tokens)' for s in sets)}")
    print("| job | design | weights | state bytes | multiply-adds | train tokens | held-out | " + " | ".join(head) + " | against the GRU of its job: " + " / ".join(head) + " |")
    print("|---|---|---|---|---|---|---|" + "---|" * (len(head) + 1))
    for tag, r in res.items():
        base = cols(r["rows"][BASE])
        for name, row in r["rows"].items():
            c = r.get("cost", {}).get(name, {})
            v = cols(row)
            d = " / ".join(f"{x - b:+.4f}" for x, b in zip(v, base))
            ho = r["held_out"].get(name, r["held_out"].get({"segment_weights": "segment_weights", "token_oracle": "token_oracle"}.get(name, name)))
            n_ = lambda k: format(c[k], ",") if k in c else ""                 # noqa: E731
            print(f"| {tag} | {name} | {n_('weights')} | {n_('state_bytes_float16')} | {n_('multiply_adds_per_token')} | {r['train_tokens']:,} | "
                  f"{ho if not isinstance(ho, float) else format(ho, '.4f')} | " + " | ".join(f"{x:.4f}" for x in v) + f" | {d} |")
        for sp, err in (r.get("errors") or {}).items():
            print(f"| {tag} | {sp} | FAILED: {err.strip().splitlines()[-1][:120]} |")
    if a.curves:
        for tag, r in res.items():
            for name, h in r["history"].items():
                print(f"{tag} {name}: held-out by epoch " + ", ".join(f"{e['held']:.4f}" for e in h) + (f"; seconds {h[-1].get('seconds', 0):.0f}" if h and "seconds" in h[-1] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
