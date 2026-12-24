"""Shared pieces of the pi mixture study (pi_harness/docs/PIMIX.md): the held-out pi sets, their segments, turns, and the compact caches.

A SET is ``<build>:<name>`` (``v3:PI-dev``): the held-out teacher text of one build in the research's set format. A SEGMENT is the
research's (``library.cut_segments``): a document from its start, cut every 4,096 tokens; every model reads it from a cold state.
Everything here is stored COMPACT: one number per SCORED token (an assistant token, the segment's first token left out), in the order
of ``rung1_law.token_index``. ``mix/index/<build>_<name>.npz`` holds that order.

A TURN is one assistant turn. For a router that must not read the constant system prompt, the READ of a turn is the text from the
first user turn of the segment up to the turn's first token."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

PARENT_RUN, PARENT_STEP = "mn-seed-a-final_long_r3q_lr0.1_2h_full", 222901
PARENT_DIR = Path("/workspace/pi_parent") / PARENT_RUN / f"step_{PARENT_STEP}"
KINDS = (("chat", ("pi_chat",)), ("long answers", ("pi_long",)), ("memory chats", ("pi_tape",)), ("pi tool sessions", ("pi_tools", "pi_fix", "pi_fixgrep", "pi_toolsgrep", "pi_t1fit")))


def work() -> Path:
    return Path(os.environ.get("PI_WORK", "/workspace/w0"))


def tag_of(sets: str) -> str:
    return sets.replace(":", "_")


def seed_tag(seed: str) -> str:
    return f"seed_{PARENT_RUN}_{PARENT_STEP}" if seed == "parent" else "seed_" + seed.replace("/step_", "_")


RESEARCH_FILES = ("docs.bin", "mask.bin", "doc_index.json", "manifest.json")


def pull_set(s3, spec: str) -> Path:
    """``<build>:<name>`` = a held-out pi set of ours; ``research:<name>`` = a set of the research (TARGET-dev, ROUTER-general, ...),
    READ ONLY from the research prefix."""
    ver, name = spec.split(":")
    d = work() / "sets" / ver / name
    if ver == "research":
        from pi_harness import store
        rs = store.research()
        d.mkdir(parents=True, exist_ok=True)
        for f in RESEARCH_FILES:
            if not (d / f).exists():
                rs.download_file(f"target/{name}/{f}", d / f)
        return d
    if not (d / "manifest.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        keys = sorted(s3.list_keys(f"data/{ver}/sets/{name}/"), key=lambda k: k.endswith("manifest.json"))     # the manifest last
        for k in keys:
            s3.client.download_file(s3.bucket, k, str(d / k.rsplit("/", 1)[1]))
    return d


def load_set(s3, spec: str) -> dict:
    """Tokens, mask, documents, segments, and the compact order of one set."""
    from soma_bptt.grow import evalcache as ec
    from soma_bptt.grow.library import cut_segments
    from soma_bptt.grow.rung1_law import token_index
    t = ec.load_target(pull_set(s3, spec))
    st, ln, sd = cut_segments(t["tokens"], t["doc_start"], t["doc_len"])
    f = work() / "index" / f"{tag_of(spec)}.npz"
    if f.exists():
        z = np.load(f)
        pos, off = z["pos"], z["off"]
        assert np.array_equal(z["seg_start"], st)
    else:
        pos, off = token_index(np.asarray(t["mask"]), st, ln)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, pos=pos, off=off, seg_start=st, seg_len=ln, seg_doc=sd)
    return {"spec": spec, "dir": t["dir"], "tokens": t["tokens"], "mask": t["mask"], "docs": t["docs"], "doc_start": t["doc_start"], "doc_len": t["doc_len"], "seg_start": st, "seg_len": ln,
            "seg_doc": sd, "pos": pos, "off": off, "index_file": f}


def kinds_of(S: dict) -> np.ndarray:
    """(S,) the kind of every segment: an index into KINDS, by the source of its document."""
    if S["spec"].startswith("research:"):                         # a research set is one kind (column 0)
        return np.zeros(S["seg_start"].size, dtype=np.int64)
    src = [str(d.get("source", "")) for d in S["docs"]]
    out = np.full(len(src), -1, dtype=np.int64)
    for i, s in enumerate(src):
        base = s.rsplit("_", 1)[0]                                # pi_chat_dev -> pi_chat
        for j, (_, names) in enumerate(KINDS):
            if base in names or any(s.startswith(n + "_") for n in names):     # pi_chat_short_capability -> pi_chat
                out[i] = j
                break
    assert (out >= 0).all(), sorted(set(src))
    return out[S["seg_doc"]]


def turns_of(S: dict) -> dict:
    """The assistant turns of every segment, from the tokens.
    ``turn`` (T,) for every scored token the index of its turn in the list of all turns of the set; ``t_seg`` (N,) the segment of every
    turn; ``t_ord`` (N,) its place among the assistant turns of its segment; ``t_doc_ord`` (N,) its place among those of its document;
    ``t_first`` (N,) the position in docs.bin of its first scored token; ``t_off`` (N + 1,) its scored tokens in the compact order;
    ``seg_user`` (S,) the position of the first ``<|im_start|>user`` of the segment (the segment's start when it has none: a later
    piece of a long document); ``seg_t0`` (S + 1,) the turns of each segment."""
    from soma_bptt.data.tokenizer import get_tokenizer
    tok = get_tokenizer()
    tokens = np.asarray(S["tokens"])
    pos, off = S["pos"], S["off"]
    n = np.diff(off)
    im = np.concatenate([[0], np.cumsum(tokens == tok.im_start)])                 # im[p] = the number of <|im_start|> before position p
    cnt = im[pos]                                                                 # the turn a scored token is in (any role opens one)
    seg = np.repeat(np.arange(n.size), n)
    new = np.ones(pos.size, dtype=bool)
    new[1:] = (cnt[1:] != cnt[:-1]) | (seg[1:] != seg[:-1])
    turn = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    t_seg = seg[first]
    t_off = np.append(first, pos.size)
    seg_t0 = np.searchsorted(t_seg, np.arange(n.size + 1))
    t_ord = np.arange(first.size) - seg_t0[t_seg]
    doc = S["seg_doc"][t_seg]
    d0 = np.searchsorted(doc, np.arange(len(S["docs"]) + 1))
    user = tok.encode("user\n")
    ims = np.flatnonzero(tokens == tok.im_start)
    isu = ims[(ims + len(user) < tokens.size)]
    isu = isu[np.all(np.stack([tokens[isu + 1 + i] == u for i, u in enumerate(user)]), axis=0)]
    j = np.searchsorted(isu, S["seg_start"])
    seg_user = np.where((j < isu.size) & (isu[np.minimum(j, max(isu.size - 1, 0))] < S["seg_start"] + S["seg_len"]), isu[np.minimum(j, max(isu.size - 1, 0))], S["seg_start"]) if isu.size else S["seg_start"].copy()
    seg_user = seg_user.astype(np.int64)
    has = seg_t0[1:] > seg_t0[:-1]                                                # a later piece of a long document may open inside an answer: the read then
    seg_first = np.full(n.size, np.iinfo(np.int64).max)                          # starts at the segment's start, never after the first token the assistant writes
    seg_first[has] = pos[t_off[:-1][seg_t0[:-1][has]]]
    seg_user = np.where(seg_user < seg_first, seg_user, S["seg_start"])
    return {"t_is_start": np.r_[True, cnt[first[1:]] != cnt[first[1:] - 1]], "turn": turn, "t_seg": t_seg, "t_ord": t_ord, "t_doc_ord": np.arange(first.size) - d0[doc], "t_first": pos[first], "t_off": t_off, "seg_user": seg_user.astype(np.int64), "seg_t0": seg_t0}


def experts(rs) -> list:
    """[(cache name, snapshot key)] of the library's 128 experts (the research's post-trained copies), in class order."""
    plan = rs.read_json("scoreplan/long_r3q_score.json")
    return [(f"ctree7_{v.replace('.', '-')}_zero_{tag}@{step}", f"leaf_ctree7_{v.replace('.', '-')}_zero_{tag}/snaps/step_{step}") for v, step, tag in plan]


def drop_cache(path) -> None:
    """Tell the kernel that the file's pages are not needed in memory (Linux; a no-op elsewhere). A rented container's limit counts
    the page cache: 2026-11-29 the research combiner run (31 GB of caches, 37 GB of expert snapshots, a 20 GB array) stopped five
    nodes of 104 to 110 GB."""
    try:
        for f in ([path] if Path(path).is_file() else [x for x in Path(path).rglob("*") if x.is_file()]):
            fd = os.open(str(f), os.O_RDONLY)
            try:
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
    except Exception:  # noqa: BLE001
        pass


def local_copy(s3, key: str, f) -> bool:
    """On a fleet node whose store is a local folder (``PI_LOCAL_STORE``, the folder rclone serves as the bucket), link the stored file
    instead of downloading a second copy (2026-12-02: the per-node copies of the caches filled node 091's disk)."""
    root = os.environ.get("PI_LOCAL_STORE")
    src = Path(root) / key if root else None
    if src is None or not src.is_file():
        return False
    try:
        os.symlink(src, f)
    except FileExistsError:
        pass
    return True


def load_conf(s3, spec: str, cname: str, keys=("lp",)) -> dict:
    """The compact cache of one model on one set (downloaded once)."""
    ver, name = spec.split(":")
    f = Path(os.environ.get("PI_CONF", "/workspace/pi_conf")) / ver / name / f"{cname}.npz"      # one copy per node: its jobs share it
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f"{f}.{os.getpid()}.part"
        from pi_harness import store
        mykey = f"mix/conf/{ver}/{name}/{cname}.npz"
        if ver == "research" and not store.exists(s3, mykey):     # the research's confidence file (one value per token of the set), made compact here
            # read into memory, never written: 128 experts x 5 sets of full files are 69 GB of writes, and the pages waiting for
            # the disk count against a rented container's memory limit (2026-11-29: two nodes stopped answering while they loaded)
            import io
            rs = store.research()
            buf = io.BytesIO()
            rs.client.download_fileobj(rs.bucket, rs.key(f"conf/{name}/{cname}.npz"), buf)
            buf.seek(0)
            pos = np.load(work() / "index" / f"{tag_of(spec)}.npz")["pos"]
            with np.load(buf) as z:
                with open(tmp, "wb") as fo:
                    np.savez(fo, **{k: z[k][pos].astype(np.float16) for k in ("lp", "ent", "lmax")})
            del buf
            try:                                                  # the compact file under our prefix: the next node reads 31 GB, not 69
                store.put_new(s3, Path(tmp), mykey)
            except Exception:  # noqa: BLE001
                pass
        elif local_copy(s3, s3.key(mykey), f):
            tmp = None
        else:
            s3.client.download_file(s3.bucket, s3.key(f"mix/conf/{ver}/{name}/{cname}.npz"), tmp)
        if tmp is not None:
            os.replace(tmp, f)
    with np.load(f) as z:
        out = {k: z[k] for k in keys}
    drop_cache(f)
    return out


def load_matrix(s3, spec: str, names: list, key: str = "lp", threads: int = 8, log=print) -> np.ndarray:
    """(len(names), T) float16: one key of many models' caches."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        rows = list(ex.map(lambda c: load_conf(s3, spec, c, (key,))[key].astype(np.float16), names))
    log(f"[mix] {spec}: {len(names)} caches of {key} read, {rows[0].size:,} scored tokens")
    return np.stack(rows)


def lse(x, axis=0):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def swaps(swap: str) -> dict:
    """``--swap``: {cluster id: run/step of ours}: a RETRAINED COPY (pi_harness/tree/retrain.py) takes the place of that cluster's expert
    in the pool. The library's own expert is not touched; the pool is "the pi seed, these copies, the other experts as they are"."""
    return dict(x.split("=") for x in swap.split(",") if x and not x.startswith("top="))


def top_n(swap: str) -> int:
    """``top=<N>`` in ``--swap``: the pool is cut to the first N experts of the library's order (the order of the research's law,
    ``scoreplan/long_r3q_score.json``; a cluster of ``--swap`` that has no expert there comes after them, in the order given).
    0 = the whole pool. The library-size curve of PIMIX.md section 13."""
    return next((int(x[4:]) for x in swap.split(",") if x.startswith("top=")), 0)


def pool(rs, swap: str = "", vertices: bool = False) -> list:
    """[(cache name, where its weights are)] of the pool in class order: a research snapshot key, or ``pi:<run>/step_<n>`` for a body of
    ours. A cluster of ``--swap`` that has no expert in the library (0.290) is a NEW class at the end. ``vertices``: the clusters instead."""
    sw = swaps(swap)
    plan = rs.read_json("scoreplan/long_r3q_score.json")
    have = [str(v) for v, _s, _t in plan]
    out = [(seed_tag(sw[v]), "pi:" + sw[v]) if v in sw else ck for ck, v in zip(experts(rs), have)]
    extra = [v for v in sw if v not in have]
    out += [(seed_tag(sw[v]), "pi:" + sw[v]) for v in extra]
    n = top_n(swap) or len(out)
    return (have + extra)[:n] if vertices else out[:n]


def scored_experts(s3, rs, specs: list, only_scored: bool = False, swap: str = "") -> list:
    """The cache names of the pool in class order; with ``only_scored`` those already scored on every set (a smoke run)."""
    names = [c for c, _ in pool(rs, swap)]
    if not only_scored:
        return names
    have = None
    for sp in specs:
        ver, name = sp.split(":")
        got = {k.rsplit("/", 1)[1][:-5] for k in s3.list_keys(f"mix/conf/{ver}/{name}/") if k.endswith(".json")}
        have = got if have is None else have & got
    return [n for n in names if n in have]


def tree_pick(s3, rs, specs: list, names: list, swap: str = "", label: str = "vertex_req") -> np.ndarray:
    """(S,) for every segment of the sets the class (index into ``names``) of the expert of the cluster the TREE gives it
    (``pi_harness/tree/assign.py``), -1 when the tree gives no cluster or the cluster has no body in the pool.
    ``label``: vertex (the tree's rule: the whole segment), vertex_user (without the system prompt), vertex_req (the request alone)."""
    order = s3.read_json("tree/order.json")
    unit = np.asarray(order["unit"])
    cls = {v: i for i, v in enumerate(pool(rs, swap, vertices=True)[:len(names)])}
    lut = np.asarray([cls.get(str(u), -1) for u in unit], dtype=np.int64)
    ok_key = {"vertex": "ok", "vertex_user": "ok_user", "vertex_req": "ok_req"}[label]
    out = []
    for sp in specs:
        f = work() / "treesets" / f"{tag_of(sp)}.npz"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            s3.client.download_file(s3.bucket, s3.key(f"tree/sets/{tag_of(sp)}.npz"), str(f))
        with np.load(f) as z:
            out.append(np.where(z[ok_key], lut[z[label].astype(np.int64)], -1))
    return np.concatenate(out)


def load_hid(s3, spec: str, stag: str) -> np.ndarray:
    """(T, 64) float16: the seed's reduced hidden state at every scored token (ours: mix/hid/<seed tag>/; a research set: hid/<set>/seedlong_pca64.npy)."""
    ver, name = spec.split(":")
    f = Path(os.environ.get("PI_CONF", "/workspace/pi_conf")) / "hid" / stag / f"{tag_of(spec)}.npy"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f"{f}.{os.getpid()}.part"
        if ver == "research":
            from pi_harness import store
            store.research().download_file(f"hid/{name}/seedlong_pca64.npy", Path(tmp + ".full.npy"))
            pos = np.load(work() / "index" / f"{tag_of(spec)}.npz")["pos"]
            with open(tmp, "wb") as fo:
                np.save(fo, np.load(tmp + ".full.npy", mmap_mode="r")[pos])
            os.remove(tmp + ".full.npy")
        elif local_copy(s3, s3.key(f"mix/hid/{stag}/{tag_of(spec)}.npy"), f):
            tmp = None
        else:
            s3.client.download_file(s3.bucket, s3.key(f"mix/hid/{stag}/{tag_of(spec)}.npy"), tmp)
        if tmp is not None:
            os.replace(tmp, f)
    return np.load(f, mmap_mode="r")
