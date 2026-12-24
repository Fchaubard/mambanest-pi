"""One body at a time: the pi seed, or the tool-session expert when the session has tools (PIMIX.md section 11.5).

    python -m pi_harness.mix.switch --seed pi-seed-x1-g/step_261556 --expert pi-x1-c0-290-g/step_264638 --name x290g

Per assistant token of PI-dev, the loss of ONE body chosen by a rule that the runtime can apply (no training, nothing fitted):
  seed      the pi seed alone
  expert    the tool-session expert alone
  sys       the expert for the whole session when its system prompt lists pi's tools (the four built-in tools named in the
            system turn), else the seed
  call      per assistant turn: the expert once a tool call or a tool result has appeared in the session before this turn, else the seed
  sys|call  the expert when either holds
The caches score every body on cold segments from the segment's start, so a body that comes in at a turn has read the session so
far (the runtime's switch reads the session with the new body). -> ``mix/switch/<name>.json``."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--expert", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--eval", default="v3:PI-dev,v6:PI-dev")
    a = ap.parse_args(argv)
    from pi_harness import store
    from pi_harness.mix import common as C
    from soma_bptt.data.cluster import CONTENT_VOCAB
    from soma_bptt.data.tokenizer import get_tokenizer
    tok = get_tokenizer()
    s3 = store.mine()
    sys_tok = tok.encode("system\n")
    rules = ("seed", "expert", "sys", "call", "sys|call")
    out = {"seed": a.seed, "expert": a.expert, "eval": a.eval, "rules": list(rules), "sets": {}}
    tot: dict = {}
    for spec in a.eval.split(","):
        S = C.load_set(s3, spec)
        T = C.turns_of(S)
        kind = C.kinds_of(S)
        tokens = np.asarray(S["tokens"])
        lp_s = C.load_conf(s3, spec, C.seed_tag(a.seed))["lp"].astype(np.float64)
        lp_x = C.load_conf(s3, spec, C.seed_tag(a.expert))["lp"].astype(np.float64)
        n_seg = S["seg_start"].size
        # tool marks before every position: cumulative count of <|tool_call|> and <|tool_result|> in the document
        mark = (tokens == tok.tool_call) | (tokens == tok.tool_result)
        cum = np.concatenate([[0], np.cumsum(mark)])
        doc_of_turn = S["seg_doc"][T["t_seg"]]
        d0 = np.asarray(S["doc_start"], dtype=np.int64)
        call_turn = (cum[T["t_first"]] - cum[d0[doc_of_turn]]) > 0                       # a call or result before this turn in the session
        # the system turn of each document: does it name pi's four tools?
        names = [tok.encode(w) for w in (" read", " bash", " edit", " write")]
        sys_doc = np.zeros(len(S["docs"]), dtype=bool)
        for i in range(len(S["docs"])):
            st, ln = int(d0[i]), int(S["doc_len"][i])
            head = tokens[st:st + min(ln, 6000)]
            ims = np.flatnonzero(head == tok.im_start)
            if ims.size == 0 or list(head[ims[0] + 1:ims[0] + 1 + len(sys_tok)]) != sys_tok:
                continue
            end = ims[1] if ims.size > 1 else head.size
            txt = tok.decode([int(t) for t in head[ims[0]:end] if t < CONTENT_VOCAB]).lower()
            sys_doc[i] = all(w in txt for w in ("read", "bash", "edit", "write"))
        sys_turn = sys_doc[doc_of_turn]
        per_tok_turn = T["turn"]
        use = {"seed": np.zeros(per_tok_turn.size, bool), "expert": np.ones(per_tok_turn.size, bool), "sys": sys_turn[per_tok_turn],
               "call": call_turn[per_tok_turn], "sys|call": (sys_turn | call_turn)[per_tok_turn]}
        seg_of_tok = np.repeat(np.arange(n_seg), np.diff(S["off"]))
        k_tok = kind[seg_of_tok]
        res = {"tokens": int(per_tok_turn.size), "docs_with_tool_system_prompt": int(sys_doc.sum()), "docs": len(S["docs"]), "by_kind": {}}
        for r in rules:
            lp = np.where(use[r], lp_x, lp_s)
            res[r] = {"loss": float(-lp.mean()), "expert_share": float(use[r].mean())}
            tot.setdefault(r, [0.0, 0])
            tot[r][0] += float(-lp.sum())
            tot[r][1] += int(lp.size)
            for j, (kn, _) in enumerate(C.KINDS):
                m = k_tok == j
                if m.any():
                    res["by_kind"].setdefault(kn, {"tokens": int(m.sum())})[r] = {"loss": float(-lp[m].mean()), "expert_share": float(use[r][m].mean())}
        out["sets"][spec] = res
        print(f"[switch] {spec}: " + ", ".join(f"{r} {res[r]['loss']:.4f} ({res[r]['expert_share']:.2f})" for r in rules), flush=True)
        for kn, v in res["by_kind"].items():
            print(f"[switch]   {kn} ({v['tokens']:,}): " + ", ".join(f"{r} {v[r]['loss']:.4f} ({v[r]['expert_share']:.2f})" for r in rules), flush=True)
    out["all"] = {r: tot[r][0] / tot[r][1] for r in rules}
    print("[switch] all: " + ", ".join(f"{r} {v:.4f}" for r, v in out["all"].items()), flush=True)
    assert store.put_json_new(s3, f"mix/switch/{a.name}.json", out), f"mix/switch/{a.name}.json exists"
    print(json.dumps(out["all"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
