"""Streaming Hugging Face sources for the M0 mix (spec section 8.1, three starting sources).

Each source yields ``Document`` objects; ``files`` is set for repo-level code documents (one
``<|segment|>`` per file). All sources are streamed (no local dataset copies); their cursor is
``IterableDataset.state_dict()`` where the installed ``datasets`` supports it, else a document count.

Sources
-------
* ``fineweb_edu``  HuggingFaceFW/fineweb-edu ``sample-10BT`` (English web, score >= 3).
* ``fineweb2``     HuggingFaceFW/fineweb-2, languages cmn_Hani / spa_Latn / fra_Latn / por_Latn
                   interleaved with the section-8.1 caps (zh 7, es 5, fr 4, pt 4) as weights.
* ``code``         Python + JavaScript. The Stack v2 only ships Software-Heritage ids (file contents
                   need SWH S3 credentials) and every bigcode dataset is gated (accept the terms and
                   set HF_TOKEN), so the default without a token is ``codeparrot/github-code-clean``
                   (ungated, parquet, repo_name/path/code/language columns, filtered to Python and
                   JavaScript); repo-level packing by (repo, path) through a bounded buffer.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterator, Optional

FINEWEB2_LANGS = {"cmn_Hani": 7.0, "spa_Latn": 5.0, "fra_Latn": 4.0, "por_Latn": 4.0}
CODE_LANGS = ("python", "javascript")


@dataclass
class Document:
    text: str = ""
    files: Optional[list[str]] = None     # repo-level code document
    meta: dict = field(default_factory=dict)


class StreamingSource:
    """Wraps a ``datasets.IterableDataset`` with resumable iteration."""

    def __init__(self, name: str, ds, to_document) -> None:
        self.name = name
        self.ds = ds
        self.to_document = to_document
        self._iter = None
        self.n_yielded = 0

    def state_dict(self) -> dict:
        st = {"n_yielded": self.n_yielded}
        if hasattr(self.ds, "state_dict"):
            try:
                st["ds_state"] = self.ds.state_dict()
            except Exception:
                pass
        return st

    def load_state_dict(self, st: dict | None) -> None:
        if not st:
            return
        self.n_yielded = int(st.get("n_yielded", 0))
        if st.get("ds_state") is not None and hasattr(self.ds, "load_state_dict"):
            self.ds.load_state_dict(st["ds_state"])
        elif self.n_yielded:
            self.ds = self.ds.skip(self.n_yielded)

    def __iter__(self) -> Iterator[Document]:
        for row in self.ds:
            doc = self.to_document(row)
            self.n_yielded += 1
            if doc is not None:
                yield doc


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def fineweb_edu(name: str = "sample-10BT", seed: int = 0, worker: int = -1, n_workers: int = 1) -> StreamingSource:
    """``worker``/``n_workers``: a parallel build takes a disjoint, contiguous subset of the config's parquet files per worker."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name=name, split="train", streaming=True, token=_hf_token())
    if worker >= 0 and n_workers > 1:
        ds = ds.shard(num_shards=n_workers, index=worker)
    return StreamingSource("fineweb_edu", ds, lambda r: Document(text=r["text"], meta={"id": r.get("id")}))


def fineweb2(langs: dict[str, float] | None = None, seed: int = 0) -> StreamingSource:
    from datasets import interleave_datasets, load_dataset
    langs = langs or FINEWEB2_LANGS
    parts, probs = [], []
    for lang, w in langs.items():
        parts.append(load_dataset("HuggingFaceFW/fineweb-2", name=lang, split="train", streaming=True, token=_hf_token()))
        probs.append(float(w))
    tot = sum(probs)
    ds = interleave_datasets(parts, probabilities=[p / tot for p in probs], seed=seed, stopping_strategy="all_exhausted")
    return StreamingSource("fineweb2", ds, lambda r: Document(text=r["text"], meta={"lang": r.get("language")}))


class RepoGrouper:
    """Groups a stream of (repo, path, content) rows into repo-level documents with a bounded
    buffer: a repo is emitted when it has ``max_files`` files or when it is the oldest of more than
    ``max_repos`` open repos. Keeps files of one repo adjacent even though the stream is not sorted."""

    def __init__(self, max_repos: int = 512, max_files: int = 64, max_chars: int = 400_000) -> None:
        self.max_repos, self.max_files, self.max_chars = max_repos, max_files, max_chars
        self.open: dict[str, list[tuple[str, str]]] = {}
        self.chars: dict[str, int] = {}

    def push(self, repo: str, path: str, content: str) -> Iterator[Document]:
        if not content:
            return
        repo = repo or "<unknown>"
        files = self.open.setdefault(repo, [])
        files.append((path or "", content))
        self.chars[repo] = self.chars.get(repo, 0) + len(content)
        if len(files) >= self.max_files or self.chars[repo] >= self.max_chars:
            yield self._emit(repo)
        while len(self.open) > self.max_repos:
            yield self._emit(next(iter(self.open)))

    def _emit(self, repo: str) -> Document:
        files = self.open.pop(repo)
        self.chars.pop(repo, None)
        files.sort(key=lambda f: f[0])         # pack by path (spec 8.1: repo-level packing by path)
        return Document(files=[c for _, c in files], meta={"repo": repo, "n_files": len(files)})

    def drain(self) -> Iterator[Document]:
        for repo in list(self.open):
            yield self._emit(repo)


def code(langs: tuple[str, ...] = CODE_LANGS, dataset: str = "auto", seed: int = 0, max_files: int = 8) -> StreamingSource:
    """Python + JavaScript files as repo-level documents. ``max_files`` caps the parquet files streamed
    from github-code-clean (each ~1 GB mixed-language; 8 files are plenty for the M0 corpus)."""
    from datasets import interleave_datasets, load_dataset
    token = _hf_token()
    choice = dataset
    parts = []
    if choice == "auto":
        choice = "starcoderdata" if token else "github-code-clean"
    if choice == "stack-v2":
        raise RuntimeError("The Stack v2 ships Software Heritage ids only; file contents require SWH S3 "
                           "credentials. Use --code_dataset starcoderdata (gated) or stack-smol.")
    if choice == "starcoderdata":
        for lang in langs:
            parts.append(load_dataset("bigcode/starcoderdata", data_dir=lang, split="train", streaming=True, token=token))
        fields = ("max_stars_repo_name", "max_stars_repo_path", "content")
    elif choice == "stack-smol":
        for lang in langs:
            parts.append(load_dataset("bigcode/the-stack-smol", data_dir=f"data/{lang}", split="train", streaming=True, token=token))
        fields = ("max_stars_repo_name", "max_stars_repo_path", "content")
    elif choice == "github-code-clean":
        # the repo still carries a (now unsupported) loading script; stream its parquet files directly
        from huggingface_hub import HfApi
        files = sorted(f for f in HfApi().list_repo_files("codeparrot/github-code-clean", repo_type="dataset")
                       if f.startswith("data/") and f.endswith(".parquet"))[:max_files]
        urls = [f"hf://datasets/codeparrot/github-code-clean/{f}" for f in files]
        parts.append(load_dataset("parquet", data_files={"train": urls}, split="train", streaming=True, token=token))
        fields = ("repo_name", "path", "code")
    else:
        raise ValueError(choice)
    if len(parts) > 1:
        ds = interleave_datasets(parts, probabilities=[0.6, 0.4][: len(parts)] if len(parts) == 2 else None,
                                 seed=seed, stopping_strategy="all_exhausted")
    else:
        ds = parts[0]
    grouper = RepoGrouper()
    src = StreamingSource("code", ds, lambda r: r)   # grouping happens in iter_code_documents below
    wanted = {"python": "Python", "javascript": "JavaScript"}
    keep = {wanted[l] for l in langs if l in wanted}
    src.meta = {"dataset": choice, "fields": fields, "grouper": grouper,
                "filter": (lambda r: r.get("language") in keep) if choice == "github-code-clean" else None}
    return src


def iter_code_documents(src: StreamingSource) -> Iterator[Document]:
    """Iterate repo-level documents from a ``code()`` source (grouper state is NOT part of the
    resumable cursor; on resume up to one buffer of repos is re-emitted, which is harmless)."""
    repo_f, path_f, content_f = src.meta["fields"]
    grouper: RepoGrouper = src.meta["grouper"]
    flt = src.meta.get("filter")
    for row in src.ds:
        src.n_yielded += 1
        if flt is not None and not flt(row):
            continue
        yield from grouper.push(row.get(repo_f), row.get(path_f), row.get(content_f))
    yield from grouper.drain()


SOURCES = {"fineweb_edu": fineweb_edu, "fineweb2": fineweb2, "code": code}
