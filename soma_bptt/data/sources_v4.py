"""Streaming sources of the corpus data_v4 (docs/SOMA_GROW_ONLY_RUN_STE.md section 2, docs/GROW_IMPL.md).

Five sources, each a list of *components* (one Hugging Face dataset each, parquet files only, no token needed):

    fineweb_edu_full   HuggingFaceFW/fineweb-edu, the full ``data/CC-MAIN-*`` tree     target ~280B tokens
    code_v4            codeparrot/github-code-clean, repo-level documents, 24 languages  target  ~60B
    math_v4            HuggingFaceTB/finemath (3plus configs) + open-web-math            target  ~20B
    longdoc_v4         English Wikipedia, PG-19, arXiv full text, as whole documents     target  ~32B
    target_pool        chat, tool and agent conversations in the chat format             target  ~20B

Worker sharding. The parquet files of all components of a source are put in one fixed pseudo-random order (a hash
of seed, repository and path); worker ``w`` of ``n`` reads the files ``order[w::n]``. The subsets are disjoint and
together cover every file, and each worker sees a mix of the components from its first file on, so a build stopped
at ``--tokens`` is a sample of the whole source and not its first crawl.

Resume. The cursor is ``{"file_idx", "docs_in_file"}``: the position in this worker's file list and the number of
documents the current file has produced. On resume (and on a retry after a network error) the file is read again
from its start and that many documents are skipped. No tokenization is redone; this is exact for every source,
the repo-grouped code included, because the grouper is drained at each file end and holds nothing across files.

The target pool refuses to run without an exclusion list (``exclude.json`` from ``soma_bptt.grow.target``): every
conversation passes ``ExclusionList.check_chat`` before it is emitted. The other sources apply the cheap checks
(benchmark canary strings; for code, the repositories of the benchmark tasks).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional, Sequence

from .chatfmt import ExclusionList, Turn, canonical_call, is_trainable, normalize
from .sources import Document, RepoGrouper, StreamingSource, _hf_token

TARGET_TOKENS = {"fineweb_edu_full": 280e9, "code_v4": 60e9, "math_v4": 20e9, "longdoc_v4": 32e9, "target_pool": 20e9}

# github-code-clean's own language labels. The first 13 are the required list; the rest are the other
# programming and build languages of the dataset (HTML, CSS, TeX, Markdown, Assembly, FORTRAN, Visual Basic left out).
CODE_V4_LANGS = ("Python", "JavaScript", "TypeScript", "Java", "C", "C++", "GO", "Rust", "Shell", "SQL", "Ruby", "PHP",
                 "C#", "Scala", "Lua", "Perl", "Haskell", "Julia", "Dockerfile", "Makefile", "CMake", "PowerShell",
                 "Batchfile", "Markdown")
MAX_CODE_FILE_CHARS = 1_000_000
POOL_LANGUAGES = ("English",)          # TARGET part A is English; a center drawn in another language is a wasted leaf


@dataclass
class ChatDocument(Document):
    """A conversation; the builder tokenizes ``turns`` with ``chatfmt`` (not with plain text encoding)."""
    turns: list = field(default_factory=list)


@dataclass
class Component:
    name: str
    repo: str
    include: str                                   # regex over the repository's file paths
    mapper: Callable[[dict, dict], Iterable[Document]]
    columns: Optional[tuple] = None                # parquet columns to read (None = all)
    revision: Optional[str] = None                 # e.g. "refs/convert/parquet" for a repository that ships JSON
    licence: str = ""
    kind: str = "text"                             # text | code | chat
    finish: Optional[Callable[[dict], Iterable[Document]]] = None      # called at each file end
    note: str = ""


# ── file listing and reading ───────────────────────────────────────────────────────────────
_LISTINGS: dict[tuple, list[tuple[str, int]]] = {}


def list_parquet(repo: str, revision: Optional[str] = None) -> list[tuple[str, int]]:
    """(path, size) of every parquet file of a dataset repository, sorted by path."""
    key = (repo, revision)
    if key not in _LISTINGS:
        from huggingface_hub import HfApi
        api = HfApi(token=_hf_token() or False)
        out = []
        for f in api.list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True):
            size = getattr(f, "size", None)
            if size is not None and f.path.endswith(".parquet"):
                out.append((f.path, int(size)))
        _LISTINGS[key] = sorted(out)
    return _LISTINGS[key]


def component_files(c: Component) -> list[tuple[str, int]]:
    pat = re.compile(c.include)
    return [(p, s) for p, s in list_parquet(c.repo, c.revision) if pat.search(p)]


def _order_key(seed: int, repo: str, path: str) -> bytes:
    return hashlib.blake2b(f"{seed}:{repo}/{path}".encode(), digest_size=8).digest()


def _transient_errors() -> tuple:
    """Exception types a retry can cure: sockets, truncated reads, HTTP errors from the hub."""
    errs: list = [OSError, EOFError]
    try:
        import pyarrow as pa
        errs.append(pa.ArrowInvalid)
    except Exception:
        pass
    try:
        from huggingface_hub.errors import HfHubHTTPError
        errs.append(HfHubHTTPError)
    except Exception:
        pass
    try:
        import httpx
        errs.append(httpx.HTTPError)
    except Exception:
        pass
    return tuple(errs)


class V4Source(StreamingSource):
    """Documents of one data_v4 source for one worker. Same protocol as ``StreamingSource``
    (``name``, ``state_dict``, ``load_state_dict``, iteration yields ``Document``)."""

    def __init__(self, name: str, components: Sequence[Component], worker: int = -1, n_workers: int = 1,
                 exclusion: Optional[ExclusionList] = None, fetch: str = "stream", seed: int = 0,
                 scratch: Optional[str] = None, retries: int = 6,
                 files: Optional[list[tuple[int, str, int]]] = None) -> None:
        assert fetch in ("stream", "download"), fetch
        self.name = name
        self.ds = None
        self.to_document = None
        self._iter = None
        self.components = list(components)
        self.worker, self.n_workers = int(worker), int(n_workers)
        self.exclusion = exclusion
        self.fetch = fetch
        self.seed = int(seed)
        self.scratch = scratch
        self.retries = int(retries)
        self.stats: Counter = Counter()
        self.n_yielded = 0
        self.cursor = {"file_idx": 0, "docs_in_file": 0}
        self.all_files = self.plan() if files is None else None
        self.files = list(files) if files is not None else self.worker_files(self.all_files, worker, n_workers)

    # ── the plan ───────────────────────────────────────────────────────────────────────
    def plan(self) -> list[tuple[int, str, int]]:
        """Every (component index, path, size) of the source in the fixed pseudo-random order."""
        out = []
        for i, c in enumerate(self.components):
            out.extend((i, p, s) for p, s in component_files(c))
        out.sort(key=lambda f: (_order_key(self.seed, self.components[f[0]].repo, f[1]), f[1]))
        return out

    @staticmethod
    def worker_files(files: list, worker: int, n_workers: int) -> list:
        if worker < 0 or n_workers <= 1:
            return list(files)
        assert 0 <= worker < n_workers, (worker, n_workers)
        return list(files[worker::n_workers])

    # ── cursor ─────────────────────────────────────────────────────────────────────────
    def state_dict(self) -> dict:
        return {"file_idx": self.cursor["file_idx"], "docs_in_file": self.cursor["docs_in_file"],
                "n_yielded": self.n_yielded, "n_files": len(self.files),
                "file": self.files[self.cursor["file_idx"]][1] if self.cursor["file_idx"] < len(self.files) else None}

    def load_state_dict(self, st: Optional[dict]) -> None:
        if not st:
            return
        if st.get("n_files") not in (None, len(self.files)):
            raise RuntimeError(f"{self.name}: the file list changed since the checkpoint ({st.get('n_files')} -> {len(self.files)} files)")
        fi = int(st.get("file_idx", 0))
        if st.get("file") is not None and fi < len(self.files) and self.files[fi][1] != st["file"]:
            raise RuntimeError(f"{self.name}: file {fi} is {self.files[fi][1]}, the checkpoint says {st['file']}")
        self.cursor = {"file_idx": fi, "docs_in_file": int(st.get("docs_in_file", 0))}
        self.n_yielded = int(st.get("n_yielded", 0))

    # ── reading ────────────────────────────────────────────────────────────────────────
    def _open(self, c: Component, path: str):
        """(file object or local path, cleanup callable)."""
        if self.fetch == "download":
            from huggingface_hub import hf_hub_download
            d = os.path.join(self.scratch or os.path.join(os.environ.get("TMPDIR", "/tmp"), "soma_v4_dl"), c.name)
            local = hf_hub_download(c.repo, path, repo_type="dataset", revision=c.revision, local_dir=d, token=_hf_token() or False)

            def cleanup():
                try:
                    os.remove(local)
                except OSError:
                    pass
            return local, cleanup
        from urllib.parse import quote

        from huggingface_hub import HfFileSystem
        rev = f"@{quote(c.revision, safe='')}" if c.revision else ""
        f = HfFileSystem(token=_hf_token() or False).open(f"datasets/{c.repo}{rev}/{path}", "rb")
        return f, f.close

    def rows(self, c: Component, path: str, start_group: int = 0, batch_rows: int = 256) -> Iterator[dict]:
        """Rows of one parquet file as dicts, from row group ``start_group`` on."""
        import pyarrow.parquet as pq
        f, cleanup = self._open(c, path)
        try:
            pf = pq.ParquetFile(f)
            names = set(pf.schema_arrow.names)
            cols = [x for x in c.columns if x in names] if c.columns else None
            groups = list(range(min(start_group, max(0, pf.num_row_groups - 1)), pf.num_row_groups))
            for batch in pf.iter_batches(batch_size=batch_rows, row_groups=groups, columns=cols):
                yield from batch.to_pylist()
        finally:
            cleanup()

    def file_meta(self, c: Component, path: str) -> dict:
        import pyarrow.parquet as pq
        f, cleanup = self._open(c, path)
        try:
            md = pq.ParquetFile(f).metadata
            return {"num_rows": md.num_rows, "num_row_groups": md.num_row_groups}
        finally:
            cleanup()

    def map_rows(self, c: Component, rows: Iterable[dict], state: Optional[dict] = None) -> Iterator[Document]:
        """Mapper output for a row stream, file-end documents included, before the exclusion checks."""
        state = {"src": self} if state is None else state
        for row in rows:
            self.stats["rows"] += 1
            yield from c.mapper(row, state)
        if c.finish is not None:
            yield from c.finish(state)

    def keep(self, doc: Document) -> bool:
        ex = self.exclusion
        if isinstance(doc, ChatDocument):
            if not is_trainable(doc.turns):
                self.stats["dropped_untrainable"] += 1
                return False
            if ex is not None:
                why = ex.check_chat(doc.turns, doc.meta)
                if why:
                    self.stats[f"excluded_{why}"] += 1
                    return False
        elif ex is not None and ex.canaries:
            texts = doc.files if doc.files is not None else [doc.text]
            if any(ex.check_text(t) for t in texts):
                self.stats["excluded_canary"] += 1
                return False
        return True

    def _file_docs(self, c: Component, path: str) -> Iterator[Document]:
        skip = self.cursor["docs_in_file"]
        k = 0
        for doc in self.map_rows(c, self.rows(c, path)):
            k += 1
            if k <= skip:
                continue
            self.cursor["docs_in_file"] = k           # set before the yield: the cursor always means "after this document"
            if self.keep(doc):
                self.n_yielded += 1
                yield doc

    def __iter__(self) -> Iterator[Document]:
        while self.cursor["file_idx"] < len(self.files):
            fi = self.cursor["file_idx"]
            ci, path, _ = self.files[fi]
            c = self.components[ci]
            attempt = 0
            while True:
                try:
                    yield from self._file_docs(c, path)
                    break
                except _transient_errors() as e:      # network and partial-read errors; a retry re-reads the file and skips what was yielded
                    if type(e).__name__ in ("GatedRepoError", "RepositoryNotFoundError", "EntryNotFoundError", "RevisionNotFoundError"):
                        raise
                    attempt += 1
                    if attempt > self.retries:
                        raise
                    self.stats["retries"] += 1
                    print(f"  {self.name}: {type(e).__name__} on {c.repo}/{path} (attempt {attempt}/{self.retries}): {str(e)[:160]}", flush=True)
                    time.sleep(min(120, 5 * 2 ** (attempt - 1)))
            self.stats["files_done"] += 1
            self.cursor = {"file_idx": fi + 1, "docs_in_file": 0}

    def describe(self) -> dict:
        per = {}
        for i, c in enumerate(self.components):
            mine = [f for f in self.files if f[0] == i]
            per[c.name] = {"repo": c.repo, "revision": c.revision, "licence": c.licence, "kind": c.kind,
                           "files": len(mine), "bytes": sum(f[2] for f in mine)}
        return {"source": self.name, "worker": self.worker, "n_workers": self.n_workers, "seed": self.seed,
                "files": len(self.files), "components": per}


# ── plain text and code mappers ────────────────────────────────────────────────────────────
def _text_mapper(col: str = "text", title: Optional[str] = None, id_col: Optional[str] = None, min_chars: int = 1):
    def m(row: dict, state: dict) -> Iterator[Document]:
        text = row.get(col)
        if not isinstance(text, str) or len(text) < min_chars:
            return
        if title and row.get(title):
            text = f"{row[title]}\n\n{text}"
        yield Document(text=text, meta={"id": row.get(id_col)} if id_col else {})
    return m


def _code_mapper(langs: Sequence[str]):
    keep = set(langs)

    def m(row: dict, state: dict) -> Iterator[Document]:
        src: V4Source = state["src"]
        if row.get("language") not in keep:
            return
        code = row.get("code")
        if not code or len(code) > MAX_CODE_FILE_CHARS:
            return
        repo = row.get("repo_name")
        if src.exclusion is not None and src.exclusion.repo_excluded(repo):
            src.stats["excluded_repo_files"] += 1
            return
        g = state.get("grouper")
        if g is None:
            g = state["grouper"] = RepoGrouper()
        yield from g.push(repo, row.get("path"), code)

    def finish(state: dict) -> Iterator[Document]:
        g = state.pop("grouper", None)
        if g is not None:
            yield from g.drain()
    return m, finish


# ── chat mappers ───────────────────────────────────────────────────────────────────────────
_INSTANCE_REPO = re.compile(r"^(?P<owner>[^_].*?)__(?P<repo>.+?)(?:-\d+|\.[0-9a-f]{6,}(?:\..*)?)?$")


def repo_of_instance(instance_id: Optional[str]) -> Optional[str]:
    """``django__django-11099`` -> ``django/django``; ``davidhalter__parso.338a5760.lm_rewrite__x`` -> ``davidhalter/parso``."""
    m = _INSTANCE_REPO.match(instance_id or "")
    return f"{m.group('owner')}/{m.group('repo')}" if m else None


def _chat(row_or_msgs, component: str, meta: Optional[dict] = None, **kw) -> Iterator[ChatDocument]:
    try:
        turns = normalize(row_or_msgs, **kw)
    except (ValueError, TypeError, KeyError):
        return
    if turns:
        m = {"component": component}
        m.update(meta or {})
        yield ChatDocument(turns=turns, meta=m)


def _wildchat(languages: Sequence[str] = POOL_LANGUAGES):
    langs = set(languages or ())

    def m(row: dict, state: dict) -> Iterator[Document]:
        if row.get("toxic"):
            state["src"].stats["wildchat_toxic"] += 1
            return
        if langs and row.get("language") not in langs:
            state["src"].stats["wildchat_other_language"] += 1
            return
        yield from _chat(row.get("conversation") or [], "wildchat",
                         {"user": row.get("hashed_ip"), "source_id": ("wildchat", row.get("conversation_hash")), "model": row.get("model")})
    return m


def _messages(component: str, key: str = "messages", skip_source: Optional[str] = None, task_col: Optional[str] = None,
              json_string: bool = False):
    skip = re.compile(skip_source) if skip_source else None

    def m(row: dict, state: dict) -> Iterator[Document]:
        if skip is not None and skip.search(str(row.get("source") or "")):
            state["src"].stats[f"{component}_skipped_source"] += 1
            return
        msgs = row.get(key)
        if json_string and isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except ValueError:
                return
        if isinstance(msgs, dict):                       # a struct of lists (toolbench-v1): {"from": [...], "value": [...]}
            keys = list(msgs)
            msgs = [dict(zip(keys, vals)) for vals in zip(*(msgs[k] for k in keys))]
        meta = {}
        if task_col and row.get(task_col) is not None:
            meta["task_id"] = str(row[task_col])
            meta["repo"] = repo_of_instance(meta["task_id"])
        system = row.get("system_prompt") if isinstance(row.get("system_prompt"), str) else None
        tools = row.get("tools") if isinstance(row.get("tools"), (list, tuple, str)) and row.get("tools") else None
        yield from _chat(msgs or [], component, meta, system=system, tools=tools)
    return m


_GLAIVE_SPLIT = re.compile(r"(?:^|\n)\s*(USER|ASSISTANT|FUNCTION RESPONSE):\s*")
_GLAIVE_CALL = re.compile(r"<functioncall>\s*(\{.*\})\s*$", re.S)


def parse_glaive(system: str, chat: str) -> list[Turn]:
    """glaive-function-calling-v2: ``SYSTEM: ...`` and one string ``USER: ... ASSISTANT: ... FUNCTION RESPONSE: ...``."""
    turns: list[Turn] = []
    system = re.sub(r"^\s*SYSTEM:\s*", "", system or "").strip()
    if system:
        turns.append(Turn("system", system))
    parts = _GLAIVE_SPLIT.split((chat or "").replace("<|endoftext|>", ""))
    for tag, body in zip(parts[1::2], parts[2::2]):
        body = body.strip()
        if not body:
            continue
        if tag == "USER":
            turns.append(Turn("user", body))
        elif tag == "FUNCTION RESPONSE":
            turns.append(Turn("tool", body))
        else:
            c = _GLAIVE_CALL.search(body)
            if c is None:
                turns.append(Turn("assistant", body))
                continue
            raw = c.group(1)
            name = re.search(r'"name"\s*:\s*"([^"]*)"', raw)
            args = re.search(r'"arguments"\s*:\s*\'(.*)\'\s*\}\s*$', raw, re.S) or re.search(r'"arguments"\s*:\s*(\{.*\})\s*\}\s*$', raw, re.S)
            call = canonical_call(name.group(1) if name else "", args.group(1) if args else None)
            turns.append(Turn("assistant", body[:c.start()].strip(), [call]))
    return turns


def _glaive(row: dict, state: dict) -> Iterator[Document]:
    turns = parse_glaive(row.get("system") or "", row.get("chat") or "")
    if turns:
        yield ChatDocument(turns=turns, meta={"component": "glaive_fc"})


def _nl2bash(row: dict, state: dict) -> Iterator[Document]:
    nl, cmd = row.get("nl_command"), row.get("bash_code")
    if nl and cmd:
        yield ChatDocument(turns=[Turn("user", nl), Turn("assistant", "", [canonical_call("bash", {"command": cmd})])],
                           meta={"component": "nl2bash"})


def _oasst_row(row: dict, state: dict) -> Iterator[Document]:
    state.setdefault("oasst", []).append(row)
    return iter(())


def oasst_threads(rows: Iterable[dict], lang: str = "en") -> Iterator[list[dict]]:
    """One thread per message tree: from the root, the best-ranked reply at every step."""
    kids: dict[Optional[str], list[dict]] = {}
    for r in rows:
        if r.get("deleted"):
            continue
        kids.setdefault(r.get("parent_id"), []).append(r)
    for root in sorted(kids.get(None, []), key=lambda r: str(r.get("message_id"))):
        if lang and root.get("lang") != lang:
            continue
        thread, node = [root], root
        while kids.get(node.get("message_id")):
            ch = sorted(kids[node["message_id"]], key=lambda r: (r.get("rank") is None, r.get("rank") or 0, str(r.get("message_id"))))
            node = ch[0]
            thread.append(node)
        yield thread


def _oasst_finish(state: dict) -> Iterator[Document]:
    for thread in oasst_threads(state.pop("oasst", [])):
        yield from _chat([{"role": r.get("role"), "content": r.get("text")} for r in thread], "oasst2",
                         {"source_id": ("oasst2", thread[0].get("message_tree_id"))})


# ── the five sources ───────────────────────────────────────────────────────────────────────
def _select(components: list[Component], names: Optional[Sequence[str]]) -> list[Component]:
    if not names:
        return components
    by = {c.name: c for c in components}
    missing = [n for n in names if n not in by]
    if missing:
        raise ValueError(f"unknown components {missing}; have {sorted(by)}")
    return [by[n] for n in names]


def fineweb_edu_full_components() -> list[Component]:
    return [Component("fineweb_edu", "HuggingFaceFW/fineweb-edu", r"^data/CC-MAIN-[^/]+/.*\.parquet$",
                      _text_mapper("text", id_col="id"), columns=("text", "id"), licence="odc-by",
                      note="the full dataset (data/), not the sample/ configs")]


def code_v4_components(langs: Sequence[str] = CODE_V4_LANGS) -> list[Component]:
    m, fin = _code_mapper(langs)
    return [Component("github_code_clean", "codeparrot/github-code-clean", r"^data/.*\.parquet$", m,
                      columns=("code", "repo_name", "path", "language"), licence="apache-2.0 (card); per-file licences in the data",
                      kind="code", finish=fin)]


def math_v4_components() -> list[Component]:
    return [
        Component("finemath_3plus", "HuggingFaceTB/finemath", r"^finemath-3plus/.*\.parquet$", _text_mapper("text"), columns=("text",), licence="odc-by"),
        Component("infiwebmath_3plus", "HuggingFaceTB/finemath", r"^infiwebmath-3plus/.*\.parquet$", _text_mapper("text"), columns=("text",), licence="odc-by"),
        Component("open_web_math", "open-web-math/open-web-math", r"^data/.*\.parquet$", _text_mapper("text"), columns=("text",), licence="odc-by-1.0 (card text)"),
    ]


def longdoc_v4_components() -> list[Component]:
    return [
        Component("wikipedia_en", "wikimedia/wikipedia", r"^20231101\.en/.*\.parquet$", _text_mapper("text", title="title", id_col="id"),
                  columns=("id", "title", "text"), licence="cc-by-sa-3.0, gfdl"),
        Component("pg19", "emozilla/pg19", r"^data/train-.*\.parquet$", _text_mapper("text"), columns=("text",),
                  licence="public-domain books (deepmind/pg19: apache-2.0); this parquet copy states no licence",
                  note="parquet copy of deepmind/pg19 (which ships a loading script the installed datasets cannot run)"),
        Component("arxiv", "ragarwal/arxiv-markdown", r".*\.parquet$", _text_mapper("text", min_chars=2000), columns=("text",),
                  licence="other (per-paper arXiv licences)", note="full text as markdown; replaces RedPajama arXiv (script + raw urls)"),
        # optional, not in the default list: it holds the PG-19 books again
        Component("gutenberg_en", "sedthh/gutenberg_english", r"^data/.*\.parquet$", _text_mapper("TEXT"), columns=("TEXT",), licence="mit",
                  note="optional alternative to pg19 (superset; do not use both)"),
    ]


LONGDOC_DEFAULT = ("wikipedia_en", "pg19", "arxiv")


def target_pool_components(languages: Sequence[str] = POOL_LANGUAGES) -> list[Component]:
    conv = "refs/convert/parquet"
    return [
        Component("wildchat", "allenai/WildChat-4.8M", r"^data/.*\.parquet$", _wildchat(languages),
                  columns=("conversation_hash", "model", "conversation", "language", "toxic", "hashed_ip"), licence="odc-by", kind="chat",
                  note="superset of WildChat-1M; TARGET part A conversations, users and near-duplicates are removed by the exclusion list"),
        Component("smoltalk", "HuggingFaceTB/smoltalk", r"^data/all/train-.*\.parquet$", _messages("smoltalk", skip_source="^openhermes-100k$"), columns=("messages", "source"),
                  licence="apache-2.0 for the new subsets; the others keep their source licences (card text)", kind="chat",
                  note="its openhermes-100k subset is skipped (OpenHermes-2.5 is read directly)"),
        Component("tulu3", "allenai/tulu-3-sft-mixture", r"^data/.*\.parquet$", _messages("tulu3", skip_source="(?i)wildchat|slimorca|oasst1"),
                  columns=("id", "messages", "source"), licence="odc-by (mixture; per-subset licences)", kind="chat",
                  note="its WildChat, SlimOrca and oasst1 subsets are skipped: those datasets are read directly (WildChat with the user-level exclusion)"),
        Component("ultrachat", "HuggingFaceH4/ultrachat_200k", r"^data/train_(sft|gen)-.*\.parquet$", _messages("ultrachat"), columns=("messages",), licence="mit", kind="chat"),
        Component("openhermes", "teknium/OpenHermes-2.5", r"^default/train/.*\.parquet$", _messages("openhermes", key="conversations"),
                  columns=("conversations", "system_prompt", "source"), revision=conv, licence="not stated on the card", kind="chat"),
        Component("slimorca", "Open-Orca/SlimOrca", r"^default/train/.*\.parquet$", _messages("slimorca", key="conversations"),
                  columns=("conversations",), revision=conv, licence="mit", kind="chat"),
        Component("oasst2", "OpenAssistant/oasst2", r"^default/train/.*\.parquet$", _oasst_row,
                  columns=("message_id", "parent_id", "text", "role", "lang", "deleted", "rank", "message_tree_id"), revision=conv,
                  licence="apache-2.0", kind="chat", finish=_oasst_finish),
        Component("glaive_fc", "glaiveai/glaive-function-calling-v2", r"^default/train/.*\.parquet$", _glaive, columns=("system", "chat"),
                  revision=conv, licence="apache-2.0", kind="chat"),
        Component("toolbench", "tuandunghcmut/toolbench-v1", r"^data/train-.*\.parquet$", _messages("toolbench", key="conversations"),
                  columns=("id", "conversations"), licence="apache-2.0", kind="chat", note="a parquet copy of the ToolBench (ToolLLM) trajectories"),
        Component("nl2bash", "AnishJoshi/nl2bash-custom", r"^default/train/.*\.parquet$", _nl2bash, columns=("bash_code", "nl_command"),
                  revision=conv, licence="not stated on the card (NL2Bash is MIT)", kind="chat"),
        Component("agentinstruct", "THUDM/AgentInstruct", r"^data/.*\.parquet$", _messages("agentinstruct", key="conversations", task_col="id"),
                  columns=("conversations", "id"), licence="not stated on the card", kind="chat",
                  note="only the trajectories TARGET part B did not take (task ids in the exclusion list)"),
        Component("swe_nebius", "nebius/SWE-agent-trajectories", r"^data/.*\.parquet$", _messages("swe_nebius", key="trajectory", task_col="instance_id"),
                  columns=("instance_id", "trajectory", "target"), licence="cc-by-4.0", kind="chat", note="resolved and unresolved trajectories"),
        Component("swe_smith", "SWE-bench/SWE-smith-trajectories", r"^data/tool-.*\.parquet$", _messages("swe_smith", task_col="instance_id", json_string=True),
                  columns=("messages", "instance_id", "resolved"), licence="mit", kind="chat",
                  note="the tool-call rendering only (ticks/xml/train are the same trajectories in other renderings)"),
        Component("swe_gym", "SWE-Gym/OpenHands-Sampled-Trajectories", r"^data/.*\.parquet$", _messages("swe_gym", task_col="instance_id"),
                  columns=("instance_id", "messages", "tools", "resolved"), licence="not stated on the card", kind="chat"),
        Component("nemotron_terminal", "nvidia/Nemotron-Terminal-Corpus", r".*\.parquet$", _messages("nemotron_terminal", key="conversations", task_col="task"),
                  columns=("conversations", "task"), licence="cc-by-4.0", kind="chat", note="terminal-agent trajectories (terminus-2 format)"),
    ]


def _make(name: str, comps: list[Component], components: Optional[Sequence[str]], **kw) -> V4Source:
    return V4Source(name, _select(comps, components), **kw)


def fineweb_edu_full(components=None, **kw) -> V4Source:
    return _make("fineweb_edu_full", fineweb_edu_full_components(), components, **kw)


def code_v4(components=None, langs: Sequence[str] = CODE_V4_LANGS, **kw) -> V4Source:
    return _make("code_v4", code_v4_components(langs), components, **kw)


def math_v4(components=None, **kw) -> V4Source:
    return _make("math_v4", math_v4_components(), components, **kw)


def longdoc_v4(components=None, **kw) -> V4Source:
    return _make("longdoc_v4", longdoc_v4_components(), components or LONGDOC_DEFAULT, **kw)


def target_pool(components=None, languages: Sequence[str] = POOL_LANGUAGES, allow_unfiltered: bool = False, **kw) -> V4Source:
    if not kw.get("exclusion") and not allow_unfiltered:
        raise RuntimeError("target_pool needs the exclusion list of the TARGET sets (exclude.json from soma_bptt.grow.target); "
                           "without it the test conversations and the benchmark tasks would be trained on")
    return _make("target_pool", target_pool_components(languages), components, **kw)


SOURCES_V4 = {"fineweb_edu_full": fineweb_edu_full, "code_v4": code_v4, "math_v4": math_v4, "longdoc_v4": longdoc_v4,
              "target_pool": target_pool}

# Checked 2026-11-10 without a token and NOT used (the report of the data job lists them):
GATED = {
    "lmsys/lmsys-chat-1m": "gated (auto); research licence that needs an accepted agreement",
    "Salesforce/xlam-function-calling-60k": "gated (auto), cc-by-4.0; its APIGen family is in smoltalk (apigen-80k)",
    "allenai/WildChat-1M-Full": "gated (manual); the toxic conversations, not wanted",
    "allenai/WildChat-nontoxic": "gated (auto); superseded by WildChat-1M / WildChat-4.8M (ungated)",
    "bigcode/starcoderdata": "gated (auto); replaced by codeparrot/github-code-clean",
    "deepmind/pg19": "not gated but ships a loading script (no parquet); replaced by emozilla/pg19",
    "togethercomputer/RedPajama-Data-1T": "not gated but a loading script over raw urls; arXiv replaced by ragarwal/arxiv-markdown",
}
