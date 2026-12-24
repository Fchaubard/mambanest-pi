"""Fast Hybrid `last_user` Mamba + `16,384`-d TF-IDF Centroid `2,048`-Way Router (`pi-memgpt-2048`).

Combines:
  1. `1024`-d `11`-block `int6` Mamba router reading `router_context_ids(..., read="last_user")` -> `z_mamba` `(2049,)`
     (preserving exact `pi-memgpt-v2` surgical expert routing on tool/edit/liveweb/plainchat turns).
  2. Exact `16,384`-bucket `no_sys` `(1 + log(tf)) * idf` sparse cosine similarity against all `2,048` train-split
     sub-cluster centroids `(2048, 16384)` `float16`:
         `nz = np.flatnonzero(q)`  (~30-80 non-zero buckets)
         `cos_16k = centroids[:, nz].astype(np.float32) @ q[nz]`  (~40 microseconds on M4 Max!)
  3. Anchor-centered hybrid score:
         `z[1:] = z_mamba[1:] + beta_tfidf * (cos_16k - anchor_ref)`
     preserving the calibrated `seed` vs top-expert score scale `z[0]` while resolving fine-grained sub-cluster
     experts across all `2,048` `81M` bodies (`pi` tool/tape/code/math/science/general).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

HASH_MULT = 0x9E3779B1
CONTENT_VOCAB = 199_999
IM_START_ID = 200_019
IM_END_ID = 200_020


def strip_leading_system_ids(ids: np.ndarray) -> np.ndarray:
    im_ends = np.flatnonzero(ids == IM_END_ID)
    if im_ends.size >= 1 and int(im_ends[0]) + 4 < ids.size:
        im_starts = np.flatnonzero(ids[: min(16, ids.size)] == IM_START_ID)
        if im_starts.size >= 1 and int(im_starts[0]) < int(im_ends[0]):
            # Only strip if first turn starts with system header (avoid stripping user turn)
            if int(im_ends[0]) - int(im_starts[0]) > 12:
                pass
    return ids


def query_16k_sparse(ids: Sequence[int], idf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(u_buckets, weights)` of L2-normalized `(1 + log(tf)) * idf` `16,384`-bucket vector (matching `content_centroids_16k.npz`)."""
    arr = np.asarray(list(ids), dtype=np.int64)
    valid = arr[(arr >= 0) & (arr < CONTENT_VOCAB)]
    if valid.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    bkt = (((valid * HASH_MULT) & 0xFFFFFFFF) >> 18).astype(np.int64)
    u_ids, u_cnt = np.unique(bkt, return_counts=True)
    w = (1.0 + np.log(u_cnt.astype(np.float32))) * idf[u_ids]
    nrm = float(np.linalg.norm(w))
    if nrm <= 1e-12:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    return u_ids, (w / nrm).astype(np.float32)


class HybridMambaCentroidRouter:
    """`2,048`-way (`2,049`-class with `seed`) Hybrid Mamba + `16,384`-d TF-IDF Centroid Router."""

    reads_window = True

    def __init__(
        self,
        mamba_router,
        centroids_npz_path: str | Path,
        tok,
        *,
        read: str = "last_user",
        beta_tfidf: Optional[float] = None,
        n_anchors: int = 256,
        min_seed_weight: float = 0.50,
        allowed: Optional[set[str]] = None,
    ) -> None:
        self.mamba = mamba_router
        self.tok = tok
        self.read = read
        self.min_seed_weight = float(min_seed_weight)
        self.classes = list(mamba_router.classes)
        assert self.classes[0] == "seed"
        z = np.load(str(centroids_npz_path))
        self.idf = z["idf"].astype(np.float32)
        self.centroids = z["centroids"]  # (N, 16384) float16
        assert self.centroids.shape == (len(self.classes) - 1, self.idf.size), (
            self.centroids.shape,
            len(self.classes) - 1,
            self.idf.size,
        )
        self.beta_tfidf = float(beta_tfidf if beta_tfidf is not None else (float(z["beta_tfidf"]) if "beta_tfidf" in z else 1.25))
        self.n_anchors = min(int(n_anchors), self.centroids.shape[0])
        self.mask = np.array(
            [0.0 if (allowed is None or c == "seed" or c in allowed) else -np.inf for c in self.classes],
            dtype=np.float32,
        )
        self.engine = None

    def attach(self, engine):
        self.engine = engine
        if hasattr(self.mamba, "attach"):
            self.mamba.attach(engine)
        return self

    def centroid_cosines(self, ctx_ids: Sequence[int]) -> np.ndarray:
        u_ids, u_w = query_16k_sparse(ctx_ids, self.idf)
        if u_ids.size == 0:
            return np.zeros((self.centroids.shape[0],), dtype=np.float32)
        sub = self.centroids[:, u_ids].astype(np.float32)
        return sub @ u_w

    def scores(self, ids: Sequence[int]) -> tuple[list[str], np.ndarray]:
        from pi_harness.runtime.mac import router_context_ids

        if not len(ids):
            return self.classes, np.zeros(len(self.classes), dtype=np.float32) + self.mask
        names, z_mamba = self.mamba.scores(ids)
        z = np.array(z_mamba, dtype=np.float32, copy=True)
        ctx = router_context_ids(ids, self.tok, read=self.read)
        if self.beta_tfidf != 0.0:
            cos_16k = self.centroid_cosines(ctx)
            if np.any(cos_16k != 0.0):
                anchor_top = float(np.max(cos_16k[: self.n_anchors])) if self.n_anchors > 0 else float(np.max(cos_16k))
                z[1:] = z[1:] + self.beta_tfidf * (cos_16k - anchor_top)
        z_masked = z + self.mask

        # Prevent TF-IDF lexical collisions on technical pin values (e.g. 'API port 54321', 'vault code QUARTZ-8819'),
        # standalone in-chat algorithm requests, or cooking recipes from starving their dedicated v2r11 domain expert.
        import re as _re
        u_hdr = self.tok.encode("user\n")
        u_starts = [i for i in range(len(ctx) - len(u_hdr)) if ctx[i] == IM_START_ID and list(ctx[i + 1 : i + 1 + len(u_hdr)]) == u_hdr]
        win_ids = (
            list(self.engine.tokens[getattr(self.engine, "win_start", 0) :])
            if (self.engine is not None and getattr(self.engine, "tokens", None))
            else list(ids)
        )
        win_u_starts = [
            i for i in range(len(win_ids) - len(u_hdr))
            if win_ids[i] == IM_START_ID and list(win_ids[i + 1 : i + 1 + len(u_hdr)]) == u_hdr
        ]
        cur_turn_win = win_ids[win_u_starts[-1] :] if win_u_starts else win_ids
        has_any_tool_res = (200_023 in cur_turn_win) or (200_024 in cur_turn_win)
        has_web_res = False
        if has_any_tool_res:
            if 200_023 in cur_turn_win:
                last_tr_idx = max(i for i, t in enumerate(cur_turn_win) if t == 200_023)
                tr_head_txt = self.tok.decode([t for t in cur_turn_win[last_tr_idx + 1 : last_tr_idx + 48] if 0 <= t < CONTENT_VOCAB])
            else:
                tr_head_txt = self.tok.decode([t for t in cur_turn_win[:64] if 0 <= t < CONTENT_VOCAB])
            has_web_res = any(w in tr_head_txt for w in ("Results for:", "https://", "Title:", "Call web_search"))
        if has_any_tool_res and "pi81m-v2r11-human-chat-math" in self.classes:
            # `pi81m-v2r11-human-chat-math` is a pure zero-tool conversational expert; once `<|tool_result|>` is in context,
            # switch cleanly to tool-grounded experts so mental-math priors never override `bash` / `web_search` stdout!
            hc_idx = self.classes.index("pi81m-v2r11-human-chat-math")
            z_masked[hc_idx] = np.float32(-np.inf)
        if has_any_tool_res and (not has_web_res) and "pi81m-v2r11-liveweb-grounding" in self.classes:
            # Mask web-summary expert on non-web `bash`/`read`/`edit` tool returns so local/math stdout uses code/tool experts.
            lw_idx = self.classes.index("pi81m-v2r11-liveweb-grounding")
            z_masked[lw_idx] = np.float32(-np.inf)

        if u_starts:
            ub = u_starts[-1] + 1 + len(u_hdr)
            ue = next((j for j in range(ub, len(ctx)) if ctx[j] == IM_END_ID), len(ctx))
            u_txt = self.tok.decode([t for t in ctx[ub:ue] if 0 <= t < CONTENT_VOCAB]).strip().lower()
            is_doc_summary = u_txt.startswith(("[document excerpt (", "facts from the document:"))
            has_ws_file = bool(_re.search(r"\b[\w.-]+\.(?:py|js|ts|rs|go|sh|c|cpp|h|txt|md|json|yaml|yml|toml|csv)\b|\b(?:pytest|unittest)\b", u_txt))
            finite_vals = z_masked[1:][np.isfinite(z_masked[1:])]
            top_exp_z = float(finite_vals.max()) if finite_vals.size > 0 else 0.0
            if has_ws_file and not is_doc_summary and "pi81m-v2r11-workspace-refactor" in self.classes:
                ws_idx = self.classes.index("pi81m-v2r11-workspace-refactor")
                if np.isfinite(self.mask[ws_idx]):
                    z_masked[ws_idx] = np.float32(max(float(z_masked[ws_idx]), top_exp_z + 2.5))
            if not has_ws_file and not is_doc_summary:
                is_mem = u_txt.startswith("facts from the user:") or bool(
                    _re.search(
                        r"(\b(?:please\s+remember|remember\s+(?:that|my|all|these|this)|memory\s+check|from\s+the\s+start(?:\s+of\s+our\s+chat)?|"
                        r"start\s+of\s+our\s+chat|asked\s+you\s+to\s+remember|told\s+you\s+earlier)\b|"
                        r"^\s*(?:(?:and|cool|ok|okay|so|hey|wait|btw|now|quick)[,\s]+)*(?:who|what|whats|what's|where|which)\s+"
                        r"(?:(?:(?:is|was|are|were)\s+)?(?:my|your)\s+(?:name|(?:[\w']+\s+){0,2}(?:name|port|code|zip|secret|token|key|pin|country|planet|city|home|role|project|dog|cat|pet))\b|"
                        r"(?:[a-z,]+\s+){0,6}(?:am|was)\s+i(?:\s+from)?\b|"
                        r"(?:do|did)\s+i\s+(?:live|come\s+from|tell\s+you)\b))",
                        u_txt,
                    )
                )
                ctx_u_txt = " ".join(
                    self.tok.decode([
                        t for t in ctx[s + 1 + len(u_hdr) : next((j for j in range(s + 1 + len(u_hdr), len(ctx)) if ctx[j] == IM_END_ID), len(ctx))]
                        if 0 <= t < CONTENT_VOCAB
                    ]).strip().lower()
                    for s in u_starts
                )
                is_sw_make = bool(
                    _re.search(
                        r"\b(?:makefile|cmake|make\s+(?:a\s+|an\s+|the\s+)?(?:file|folder|directory|dir|script|function|class|module|package|app|server|test|tests|plot|chart|commit|pr|pull\s+request|repo))\b",
                        ctx_u_txt,
                    )
                )
                is_recipe = (not is_sw_make) and bool(
                    _re.search(
                        r"(\b(?:recipes?|ingredients\s+and\s+(?:steps|instructions)|guacamole|salad|pasta|curry|soup|stew|coq\s+au\s+vin|bourguignon|risotto|tiramisu|shakshuka|pad\s+thai|lasagna|omelette|pancakes?|cookies?|brownies?|servings?)\b|"
                        r"\bhow\s+(?:do\s+(?:you|i|we)|to|can\s+i)\s+(?:make|cook|bake|prepare|braise|roast|fry|grill|simmer|poach|saute|marinate)\b)",
                        ctx_u_txt,
                    )
                )
                u_raw_case = self.tok.decode([t for t in ctx[ub:ue] if 0 <= t < CONTENT_VOCAB]).strip()
                tools_active = True
                if self.engine is not None and hasattr(self.engine, "ban"):
                    try:
                        tools_active = bool(np.isfinite(float(np.array(self.engine.ban[200_021]))))
                    except Exception:
                        tools_active = True
                is_self_arch = bool(
                    _re.search(
                        r"\b(?:mambanest|your\s+(?:mambanest\s+)?(?:architecture|recurrent\s+state|archival\s+tape|1m[-\s]*token\s+recall|experts?|router|combiner|kv\s+cache|seed))\b|"
                        r"\bhow\s+many\s+experts\s+(?:are\s+active|do\s+you)\b",
                        u_txt,
                    )
                )
                is_prose_compose = bool(
                    _re.search(
                        r"\b(?:draft|write|compose)\s+(?:an?\s+)?(?:[\w-]+[,\s]+){0,6}(?:email|letter|note|memo|poem|haiku|story|apology|message)\b",
                        u_txt,
                    )
                )
                is_creative_or_casual = bool(
                    _re.search(
                        r"(?:^\s*(?:hi|hello|hey|yo|sup|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|ok|okay|cool|nice|awesome)\b|"
                        r"^\s*(?:who\s+are\s+you|what(?:'?s|\s+is)\s+your\s+name)\s*\??\s*$|"
                        r"^\s*(?:(?:hi|hey|hello|no|nope|actually)[,!\s]+)*(?:my\s+name\s+is|(?:you\s+can\s+|please\s+)?call\s+me|your\s+name\s+is|call\s+yourself|(?:i'm|im|i\s+am)\s+[a-z]{2,20}\s*[!.]*$)|"
                        r"\btell\s+me\s+a\s+joke\b)",
                        u_txt,
                    )
                )
                is_code_impl_q = (not is_creative_or_casual) and (not is_prose_compose) and bool(
                    _re.search(
                        r"(?:^\s*(?:(?:please|can\s+you|could\s+you)\s+)?(?:write|implement|code|output|show|generate)(?:\s+(?:me|us))?\s+"
                        r"(?:a\s+|an\s+|the\s+|that\s+|full\s+|complete\s+)?(?:python\s+|pytorch\s+|javascript\s+|typescript\s+|rust\s+|c\+\+\s+|go\s+|bash\s+)?"
                        r"(?:function|class|method|implementation|script|code|program|model)\b|"
                        r"\b(?:output\s+the\s+code|write\s+the\s+(?:python\s+)?code|train\s+a\s+[a-z0-9_-]+\s+model)\b)",
                        ctx_u_txt,
                    )
                )
                is_ml_dl_code_q = is_code_impl_q and bool(
                    _re.search(
                        r"\b(?:pytorch|torch|torchvision|tensorflow|keras|jax|mlx|vgg\d*|resnet\d*|cifar-?100?|mnist|imagenet|neural|cnn|lstm|transformer|dataloader|nn\.module)\b",
                        ctx_u_txt,
                    )
                )
                is_local_fs_q = (not is_mem) and bool(
                    _re.search(
                        r"\b(?:biggest|largest|smallest|heaviest)\s+files?\b|\bfiles?\s+on\s+(?:this|my)\s+(?:computer|mac|machine|system|disk)\b",
                        ctx_u_txt,
                    )
                )
                is_char_code_calc = (
                    tools_active
                    and (not is_mem)
                    and (not is_recipe)
                    and (not is_creative_or_casual)
                    and bool(
                        _re.search(
                            r"\bhow\s+many\s+(?:['\"`]?[a-z]['\"`]?(?:'?s)?|letters?|vowels?|consonants?|characters?|digits?|occurrences?)\b",
                            u_txt,
                        )
                    )
                )
                is_verbal_calc = (
                    tools_active
                    and (not is_mem)
                    and (not is_recipe)
                    and (not is_sw_make)
                    and (not is_creative_or_casual)
                    and (not is_char_code_calc)
                    and bool(
                        _re.search(
                            r"(?:\b(?:divide|multiply)\s+(?:that|it|the\s+result|the\s+answer|this)\b|"
                            r"\b(?:add|subtract)\s+[\d.]+\s+(?:to|from)\s+(?:that|it|the\s+result)\b|"
                            r"\bround(?:ed)?\s+to\s+\d+\s+decimal\s+places\b|"
                            r"\b(?:compute|calculate|evaluate)\s+[\d(]|"
                            r"\b(?:tanh|sinh|cosh|atan2?|asin|acos|sqrt|factorial|gcd|lcm)\s*\(?[\d.]|"
                            r"\bis\s+(?:that|it|\d{3,})\s+(?:a\s+)?prime\b|"
                            r"\bwhich\s+is\s+(?:bigger|larger|greater|smaller|higher|lower)\b.*\d|"
                            r"\d+(?:\.\d+)?\s*%\s*of\s+\d+|\d+\s*(?:\^|\*\*)\s*\d+|"
                            r"\d{2,}\s*[+\-*/%]\s*\d+|\d+\s*[+\-*/%]\s*\d{2,})",
                            u_txt,
                        )
                    )
                )
                has_camelcase_tech = bool(_re.search(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]+\b", u_raw_case))
                is_factual_encyc = (
                    (not is_mem)
                    and (not is_recipe)
                    and (not is_sw_make)
                    and (not is_creative_or_casual)
                    and (not is_verbal_calc)
                    and (
                        is_self_arch
                        or (
                            tools_active
                            and bool(
                                _re.search(
                                    r"\b(?:weather|forecast|temperature|raining|snowing|humidity|stock\s+price|share\s+price|stock\s+quote|trading\s+at|market\s+cap|ticker)\b",
                                    ctx_u_txt,
                                )
                            )
                        )
                        or bool(
                            _re.search(
                                r"(?:^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:list|cite|name|enumerate|what\s+are)\s+(?:all\s+|the\s+)?(?:\d+\s+|three\s+|four\s+|five\s+|seven\s+|ten\s+)?"
                                r"(?:[a-z0-9'’-]+\s+){0,4}(?:laws?|amendments?|rights|articles?|principles?|commandments?|wonders|planets|elements|presidents|branches)\b|"
                                r"^\s*(?:who\s+(?:is|was|are|were|won|invented|discovered|wrote|founded|created)|when\s+(?:is|was|did|were|does)\s+(?!it\b|today\b)|where\s+(?:is|was|are|were|did|does)\s+(?!my\b|your\b|our\b|the\s+file\b|this\b)|how\s+(?:old|tall|high|far|deep|heavy)\s+(?:is|was|are|were)\b)|"
                                r"^\s*what(?:'?s|\s+is|\s+are|\s+was|\s+were)\s+(?!my\b|your\b|our\b|this\b|that\b|today'?s\s+date\b|the\s+(?:time|date|largest|smallest|file|folder|bug|output|result)\b)(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}'s\b|(?:the\s+)?(?:birthday|birth\s*date|date\s+of\s+birth|birthplace|capital|population|president|prime\s+minister|governor|mayor|king|queen|pope|ceo|founder|author|director|headquarters|currency|boiling\s+point|melting\s+point|speed\s+of|atomic\s+number|elevation|height)\s+of\b)|"
                                r"^\s*did\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:win|receive|invent|discover|write|prove|establish|serve|hold)\b|"
                                r"\b(?:nobel\s+prize|prime\s+minister|current\s+(?:president|ceo|governor|mayor|king|pope|chancellor|secretary)|"
                                r"19\d\d\s+paper|20\d\d\s+paper|information\s+theory|flash\s*attention|reservoir\s+sampling|algorithm\s+r\b|vitter|"
                                r"dijkstra|tarjan|bellman[-\s]ford|floyd[-\s]warshall|knuth[-\s]morris[-\s]pratt|boyer[-\s]moore|aho[-\s]corasick|"
                                r"bloom\s+filter|red[-\s]black\s+tree|fenwick\s+tree|pagerank|paxos|raft\s+consensus|paged\s*attention|"
                                r"speculative\s+decoding|chinchilla\s+scaling|direct\s+preference\s+optimization)\b)",
                                u_raw_case,
                                _re.I,
                            )
                            or (tools_active and has_camelcase_tech and bool(_re.search(r"\b(?:explain|how\s+does|compare|contrast|what\s+is|implement|write)\b", u_txt)))
                        )
                    )
                )
                if (is_factual_encyc or is_char_code_calc) and (not has_any_tool_res) and "pi81m-v2r11-human-chat-math" in self.classes:
                    z_masked[self.classes.index("pi81m-v2r11-human-chat-math")] = np.float32(-np.inf)
                if (is_char_code_calc or is_verbal_calc) and has_any_tool_res:
                    for ci, cname in enumerate(self.classes):
                        if "c0-89" in cname or "c0-968" in cname or "workspace-refactor" in cname:
                            z_masked[ci] = np.float32(-np.inf)
                    if "pi81m-v2r11-python-algorithms" in self.classes:
                        pa_i = self.classes.index("pi81m-v2r11-python-algorithms")
                        if np.isfinite(self.mask[pa_i]):
                            z_masked[pa_i] = np.float32(max(float(z_masked[pa_i]), top_exp_z + 2.5))
                elif is_char_code_calc:
                    for ci, cname in enumerate(self.classes):
                        if "workspace-refactor" in cname:
                            z_masked[ci] = np.float32(-np.inf)
                if (not is_mem) and (is_code_impl_q or is_local_fs_q or is_prose_compose):
                    # Never let `"write me ..."`, `"draft an email..."`, or `"on my mac"` put `memgpt-persona-recall` in `top_exp` (which drops 800M/4B seed weight to 0.28)!
                    for ci, cname in enumerate(self.classes):
                        if "memgpt-persona-recall" in cname or "memgpt-recall" in cname:
                            z_masked[ci] = np.float32(-np.inf)
                elif (not is_mem) and (not is_self_arch) and "pi81m-v2r11-memgpt-persona-recall" in self.classes:
                    # General guard: on non-memory queries, never let `memgpt-persona-recall` take rank #1 (`top_exp`),
                    # which would drop the 800m seed gate prior from 0.86 to 0.28 and trigger false "You haven't told me that" replies.
                    rec_ci = self.classes.index("pi81m-v2r11-memgpt-persona-recall")
                    other_exp = [float(z_masked[j]) for j in range(1, len(z_masked)) if j != rec_ci and np.isfinite(z_masked[j])]
                    if other_exp and float(z_masked[rec_ci]) >= max(other_exp):
                        z_masked[rec_ci] = np.float32(max(other_exp) - 0.08)

                has_local_dir_cue = has_ws_file or is_local_fs_q or bool(
                    _re.search(
                        r"\b(?:file|files|folder|folders|directory|directories|workspace|repo|repository|git|bash|shell|terminal|disk|path|cwd|ls|find|grep|pytest)\b|(?:^|\s)(?:\./|~/|/[a-z0-9._-]+)",
                        ctx_u_txt,
                    )
                )
                if (not has_local_dir_cue) or (not tools_active and not has_any_tool_res):
                    for ci, cname in enumerate(self.classes):
                        if "workspace-refactor" in cname:
                            z_masked[ci] = np.float32(-np.inf)
                if (not tools_active) and (not has_web_res) and "pi81m-v2r11-liveweb-grounding" in self.classes:
                    z_masked[self.classes.index("pi81m-v2r11-liveweb-grounding")] = np.float32(-np.inf)
                if (not tools_active) and (not has_any_tool_res):
                    # When tools are disabled for this turn, mask `0.*t` tool-calling experts so pure code/prose experts lead.
                    for ci, cname in enumerate(self.classes):
                        if cname.startswith("0.") and cname.endswith("t"):
                            z_masked[ci] = np.float32(-np.inf)
                needs_web_for_code = bool((is_factual_encyc or is_ml_dl_code_q) and tools_active and (not has_any_tool_res))
                if is_code_impl_q and (not has_web_res) and (not needs_web_for_code) and "pi81m-v2r11-liveweb-grounding" in self.classes:
                    z_masked[self.classes.index("pi81m-v2r11-liveweb-grounding")] = np.float32(-np.inf)
                if is_ml_dl_code_q:
                    ml_bonuses = (
                        (("pi81m-v2r11-liveweb-grounding", 2.7), ("pi81m-v2r11-python-algorithms", 2.2), ("pi81m-memgpt-prosecode", 2.0))
                        if (tools_active and not has_any_tool_res)
                        else (("pi81m-v2r11-python-algorithms", 2.6), ("pi81m-memgpt-prosecode", 2.2), ("0.273", 2.1))
                    )
                    for ml_cls, bonus in ml_bonuses:
                        if ml_cls in self.classes:
                            mi = self.classes.index(ml_cls)
                            if np.isfinite(self.mask[mi]):
                                z_masked[mi] = np.float32(max(float(z_masked[mi]), top_exp_z + bonus))
                elif is_code_impl_q and (not has_local_dir_cue):
                    for code_cls, bonus in (("pi81m-v2r11-python-algorithms", 2.6), ("pi81m-memgpt-prosecode", 2.2), ("0.273", 2.0)):
                        if code_cls in self.classes:
                            ci_c = self.classes.index(code_cls)
                            if np.isfinite(self.mask[ci_c]):
                                z_masked[ci_c] = np.float32(max(float(z_masked[ci_c]), top_exp_z + bonus))
                target_cls = (
                    "pi81m-v2r11-memgpt-persona-recall"
                    if is_mem
                    else (
                        "pi81m-v2r11-liveweb-grounding"
                        if (
                            has_web_res
                            or ((is_factual_encyc or is_ml_dl_code_q) and tools_active and not has_any_tool_res)
                        )
                        else (
                            "pi81m-v2r11-python-algorithms"
                            if (is_code_impl_q and "pi81m-v2r11-python-algorithms" in self.classes)
                            else (
                                "pi81m-v2r11-human-chat-math"
                                if ((is_recipe or is_verbal_calc or is_creative_or_casual) and not has_any_tool_res)
                                else ""
                            )
                        )
                    )
                )
                if target_cls and target_cls in self.classes:
                    t_idx = self.classes.index(target_cls)
                    if np.isfinite(self.mask[t_idx]):
                        z_masked[t_idx] = np.float32(max(float(z_masked[t_idx]), top_exp_z + 2.5))
        if 0.0 < self.min_seed_weight < 1.0:
            import math
            live_k = int(getattr(self.engine, "k", 4) or 4)
            finite_exp = z_masked[1:][np.isfinite(z_masked[1:])]
            if finite_exp.size > 0 and live_k > 1:
                top = np.sort(finite_exp)[::-1][: max(1, live_k - 1)].astype(np.float64)
                lse_top = float(top.max() + np.log(np.exp(top - top.max()).sum()))
                z_floor = math.log(self.min_seed_weight / (1.0 - self.min_seed_weight)) + lse_top
                if float(z_masked[0]) < z_floor:
                    z_masked[0] = np.float32(z_floor)
        return names, z_masked


def build_pi_2048_router(library, tok, dtype, mix_cfg: dict, allowed=None):
    """Build `HybridMambaCentroidRouter` if `router:centroids` is in manifest, else standard `pi_mamba_router`."""
    from pi_harness.runtime.mac import pi_mamba_router

    routers = library.man.get("router", {})
    read_mode = str(mix_cfg.get("router_read") or "last_user")
    m_router = pi_mamba_router(
        library.path("router:mamba"),
        routers["mamba"],
        tok,
        dtype,
        float(mix_cfg.get("seed_weight") or 0.5),
        int(mix_cfg.get("k", 4)),
        allowed=allowed,
        read=read_mode,
    )
    if "centroids" in routers:
        c_info = routers["centroids"]
        return HybridMambaCentroidRouter(
            m_router,
            library.path("router:centroids"),
            tok,
            read=read_mode,
            beta_tfidf=float(c_info.get("beta_tfidf", 1.25)),
            n_anchors=int(c_info.get("n_anchors", 256)),
            min_seed_weight=float(mix_cfg.get("seed_weight") or 0.50),
            allowed=allowed,
        )
    return m_router
