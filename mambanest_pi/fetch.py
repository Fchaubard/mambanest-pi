"""Getting the weight files onto the Mac: plain https, resumable, checksummed. Standard library only.

A *source* is where the release lives:

    https://<host>/<path>       a web folder: one GET per file, with a Range header to continue a broken download.
                                Redirects are followed (GitHub sends a release asset's address on to its file server).
    /a/local/folder             files already on a disk (a copy of the release).

The default source is the GitHub release of the weights (``DEFAULT_SOURCE``). ``MAMBANEST_SOURCE`` names another one.
``MAMBANEST_CACHE`` is where the files are kept (default ``~/.cache/mambanest-pi``). ``MAMBANEST_OFFLINE=1``: nothing is
downloaded; the router chooses among the experts already on the disk.

The release is a flat list of files: ``manifest.json`` and the assets it names. An asset's name holds only letters, digits,
``.``, ``_`` and ``-`` (GitHub rewrites other characters); a manifest that names anything else is refused.

A file is written to ``<name>.part``, continued from where a broken download stopped, checked against the size and the
SHA-256 of the manifest, and only then renamed. A wrong checksum deletes the part: nothing unchecked is ever loaded.
"""
from __future__ import annotations

import errno
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from . import WEIGHTS

DEFAULT_SOURCE = f"https://github.com/Fchaubard/mambanest-pi/releases/download/{WEIGHTS}"
MANIFEST = "manifest.json"
CHUNK = 1 << 20
RETRY_PAUSE = 120.0          # after an expert could not be downloaded, seconds before the next try
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
USER_AGENT = "mambanest-pi"


class FetchError(RuntimeError):
    pass


def default_source() -> str:
    return os.environ.get("MAMBANEST_SOURCE", "") or DEFAULT_SOURCE


def default_cache() -> Path:
    given = os.environ.get("MAMBANEST_CACHE", "")
    return Path(given).expanduser() if given else Path.home() / ".cache" / "mambanest-pi"


def expert_file(expert_id: str, bits: int) -> str:
    """The asset name of an expert: its id with the dot written as a dash (``0.967`` -> ``expert_0-967_int6.safetensors``)."""
    return f"expert_{str(expert_id).replace('.', '-')}_int{int(bits)}.safetensors"


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def free_gb(path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


class Source:
    """One place the release can be read from. ``open(name, start)`` returns a response-like object (``read``, ``status``)."""

    def __init__(self, spec: str) -> None:
        spec = str(spec)
        self.kind = "http" if spec.startswith(("http://", "https://")) else "dir"
        if self.kind == "dir" and "://" in spec:
            raise FetchError(f"the weight source {spec!r} is not understood: give an https:// address or a folder")
        self.spec = spec.rstrip("/") if self.kind == "http" else str(Path(spec).expanduser())

    def describe(self) -> str:
        return self.spec

    def url(self, name: str) -> str:
        return f"{self.spec}/{urllib.parse.quote(name)}"

    def open(self, name: str, start: int = 0, timeout: float = 30.0):
        if self.kind == "dir":
            try:
                f = open(Path(self.spec) / name, "rb")
            except FileNotFoundError:
                raise FetchError(f"{name} is not in the folder {self.spec}") from None
            f.seek(start)
            f.status = 206 if start else 200
            return f
        headers = {"User-Agent": USER_AGENT, "Accept": "application/octet-stream"}
        if start:
            headers["Range"] = f"bytes={start}-"
        req = urllib.request.Request(self.url(name), headers=headers, method="GET")
        try:
            return urllib.request.urlopen(req, timeout=timeout)     # follows redirects; the Range header goes along
        except urllib.error.HTTPError as ex:
            if ex.code == 416:                                       # the part on the disk is already the whole file
                raise
            if ex.code == 404:
                raise FetchError(f"{name} was not found at {self.spec} (HTTP 404). The release may not be published yet, "
                                 "or MAMBANEST_SOURCE points at the wrong place.") from None
            raise FetchError(f"{self.url(name)}: HTTP {ex.code} {ex.reason}") from None
        except urllib.error.URLError as ex:
            host = urllib.parse.urlsplit(self.spec).netloc
            raise ConnectionError(f"cannot reach {host} ({ex.reason})") from None

    def read_json(self, name: str) -> dict:
        try:
            with self.open(name) as r:
                return json.loads(r.read().decode())
        except ConnectionError as ex:
            raise FetchError(f"{ex}. The weights are downloaded on the first start: check the network connection and run again.") from None
        except (ValueError, UnicodeDecodeError):
            raise FetchError(f"{name} at {self.spec} is not a JSON file") from None


def fetch(source: Source, name: str, dest: Path, size: Optional[int] = None, sha256: Optional[str] = None,
          progress: Optional[Callable[[int, Optional[int]], None]] = None, retries: int = 4, min_free_gb: float = 0.0, wait: Callable[[float], None] = time.sleep) -> Path:
    """``dest`` holds the file ``name`` of the source, whole and checked. Continues ``dest.part`` when one is there.

    A connection that breaks is tried again ``retries`` times, each time from the bytes already on the disk. A file whose
    checksum is wrong is deleted and downloaded once more from the start; a second wrong checksum is an error."""
    dest = Path(dest)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for round_ in (1, 2):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have > size:
            part.unlink()
            have = 0
        need = (size or 0) - have
        if min_free_gb and free_gb(dest.parent) - need / 1e9 < min_free_gb:
            raise FetchError(f"not enough disk for {name}: {need / 1e6:.0f} MB to download, {free_gb(dest.parent):.1f} GB free, and {min_free_gb:g} GB must stay free. "
                             "Free some space (./mambanest clean deletes the downloaded experts) or lower MAMBANEST_MIN_FREE_GB.")
        attempt = 0
        while size is None or have < size:
            try:
                with source.open(name, have) as r, open(part, "ab" if have else "wb") as out:
                    if have and getattr(r, "status", 200) == 200:        # the server ignored the Range: start again
                        out.truncate(0)
                        have = 0
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        out.write(b)
                        have += len(b)
                        if progress:
                            progress(have, size)
                if size is None or have >= size:
                    break
                raise ConnectionError(f"the connection closed at {have} of {size} bytes")
            except urllib.error.HTTPError as ex:                        # 416: nothing left to ask for
                if ex.code == 416:
                    break
                raise FetchError(f"{name}: HTTP {ex.code} {ex.reason}") from None
            except (OSError, http.client.HTTPException) as ex:          # a broken connection, a timeout, a short read
                if getattr(ex, "errno", None) in (errno.ENOSPC, errno.EDQUOT):
                    raise FetchError(f"the disk is full: {name} could not be written to {dest.parent}. Free some space and run again; "
                                     "the download continues where it stopped.") from None
                if isinstance(ex, (PermissionError, IsADirectoryError)):
                    raise FetchError(f"cannot write {part}: {ex.strerror or ex}") from None
                attempt += 1
                have = part.stat().st_size if part.exists() else 0
                if attempt > retries:
                    raise FetchError(f"{name}: the download failed after {attempt} tries ({ex}). Check the network connection and run again: "
                                     f"it continues from {have / 1e6:.0f} MB.") from None
                wait(min(2 ** attempt, 20))
        got_size = part.stat().st_size if part.exists() else 0
        ok = size is None or got_size == size
        why = f"{got_size} bytes on the disk, the manifest says {size}"
        if ok and sha256 is not None:
            got = sha256_file(part)
            ok = got == sha256
            why = f"checksum mismatch: expected {sha256[:16]}..., got {got[:16]}..."
        if ok:
            os.replace(part, dest)
            return dest
        part.unlink(missing_ok=True)                                    # nothing unchecked is kept
        if round_ == 2:
            raise FetchError(f"{name}: {why}, twice. The file at the source does not match the manifest; nothing was kept.")
    return dest


def check_manifest(man: dict) -> dict:
    """Refuse a manifest this code cannot run, or one that names a file outside the flat release folder."""
    if not isinstance(man, dict) or man.get("format") != 2 or not isinstance(man.get("experts"), list):
        raise FetchError("the manifest is not a MambaNest release manifest of format 2 (is MAMBANEST_SOURCE the right place?)")
    entries = [man.get("head"), man.get("seed"), *man["experts"], *(man.get("router") or {}).values()]
    for e in entries:
        if not isinstance(e, dict) or not SAFE_NAME.match(str(e.get("file", ""))) or not isinstance(e.get("bytes"), int) or not re.fullmatch(r"[0-9a-f]{64}", str(e.get("sha256", ""))):
            raise FetchError(f"the manifest has an entry that is not a flat file name with a size and a SHA-256: {str(e)[:120]}")
    return man


class Progress:
    """One line per file. On a terminal the line is rewritten as the bytes arrive; in a log a line is written every few seconds."""

    def __init__(self, label: str, out=None, every: float = 5.0) -> None:
        self.label, self.out = label, out or sys.stderr
        self.tty = bool(getattr(self.out, "isatty", lambda: False)())
        self.every = 0.2 if self.tty else every
        self.t0 = self.last = time.time()
        self.start: Optional[int] = None

    def __call__(self, have: int, size: Optional[int]) -> None:
        now = time.time()
        if self.start is None:
            self.start = have
        if now - self.last < self.every:
            return
        self.last = now
        rate = (have - self.start) / max(now - self.t0, 1e-6) / 1e6
        pct = f" ({100 * have / size:.0f}%)" if size else ""
        total = f" of {size / 1e6:.0f}" if size else ""
        line = f"  downloading {self.label}: {have / 1e6:.0f}{total} MB{pct}, {rate:.1f} MB/s"
        self.out.write(("\r" + line + "   ") if self.tty else (line + "\n"))
        self.out.flush()

    def done(self, size: int) -> None:
        line = f"  downloaded {self.label}: {size / 1e6:.0f} MB in {time.time() - self.t0:.1f} s, checksum ok"
        self.out.write(("\r" + line + " " * 24 + "\n") if self.tty else (line + "\n"))
        self.out.flush()


class Library:
    """The release as the Mac sees it: a manifest, a cache folder, and files fetched when first asked for."""

    def __init__(self, source: Optional[str] = None, cache: Optional[Path] = None, min_free_gb: Optional[float] = None, log: Callable[[str], None] = print, out=None) -> None:
        self.log, self.out = log, out
        self.dir = Path(cache or default_cache()) / WEIGHTS
        self.min_free_gb = float(os.environ.get("MAMBANEST_MIN_FREE_GB", "2")) if min_free_gb is None else float(min_free_gb)
        self.cache_gb = float(os.environ.get("MAMBANEST_CACHE_GB", "0") or 0)       # 0 = no cap on the experts kept on the disk
        self.in_use = lambda: ()                                                    # the experts that must not be evicted (set by the runtime)
        self.warned = False
        self.retry_after = 0.0                                                      # no on-demand download before this time (the last one failed)
        self._source_spec, self._source = source, None
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError as ex:
            raise FetchError(f"cannot make the cache folder {self.dir}: {ex.strerror or ex}. Set MAMBANEST_CACHE to a folder you can write to.") from None
        mf = self.dir / MANIFEST
        if not mf.exists():
            if offline():
                raise FetchError(f"no weights in {self.dir} and MAMBANEST_OFFLINE is set: nothing is downloaded")
            data = check_manifest(self.source.read_json(MANIFEST))
            tmp = mf.with_name(mf.name + ".part")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, mf)
        try:
            self.man = check_manifest(json.loads(mf.read_text()))
        except ValueError:
            mf.unlink()
            raise FetchError(f"{mf} was damaged and has been deleted: run again") from None
        self.experts = {e["id"]: e for e in self.man["experts"]}
        self.order = [e["id"] for e in sorted(self.man["experts"], key=lambda e: e["position"])]

    @property
    def source(self) -> Source:
        if self._source is None:
            self._source = Source(self._source_spec or default_source())
        return self._source

    def info(self, what: str) -> dict:
        if what == "head":
            return self.man["head"]
        if what == "seed":
            return self.man["seed"]
        if what.startswith("router:"):
            return self.man["router"][what.split(":", 1)[1]]
        return self.experts[what]

    def base(self) -> list[str]:
        """What every start needs: the output layer, the seed and the router."""
        return ["head", "seed"] + [f"router:{r}" for r in self.man.get("router", {})]

    def have(self, what: str) -> bool:
        i = self.info(what)
        f = self.dir / i["file"]
        return f.exists() and f.stat().st_size == i["bytes"]

    def missing_bytes(self, whats) -> int:
        return sum(self.info(w)["bytes"] for w in whats if not self.have(w))

    def path(self, what: str, quiet: bool = False, retries: int = 4) -> Path:
        """The local file of ``what`` ("head", "seed", "router:<kind>", or an expert's id), downloaded when missing."""
        i = self.info(what)
        f = self.dir / i["file"]
        if f.exists() and f.stat().st_size == i["bytes"]:
            return f
        if offline():
            raise FetchError(f"{i['file']} is not on this disk and MAMBANEST_OFFLINE is set: nothing is downloaded")
        self.make_room(i["bytes"], keep=(what,))
        prog = None if quiet else Progress(i["file"], self.out)
        fetch(self.source, i["file"], f, i["bytes"], i["sha256"], prog, retries=retries, min_free_gb=self.min_free_gb)
        if prog:
            prog.done(i["bytes"])
        return f

    def make_room(self, need: int, keep: tuple = ()) -> int:
        """Before a download: delete the experts used longest ago (never one in use, never the seed, the output layer or the
        router) until ``need`` bytes fit under the disk floor and the cache cap. Returns the bytes freed."""
        keep = set(keep) | set(self.in_use())
        freed = 0
        old = sorted((v for v in self.cached() if v not in keep), key=lambda v: (self.dir / self.experts[v]["file"]).stat().st_mtime)
        exp_bytes = sum(self.experts[v]["bytes"] for v in self.cached())

        def short() -> bool:
            over_floor = self.min_free_gb and free_gb(self.dir) - need / 1e9 < self.min_free_gb
            over_cap = self.cache_gb and (exp_bytes - freed + need) / 1e9 > self.cache_gb
            return bool(over_floor or over_cap)
        while old and short():
            f = self.dir / self.experts[old.pop(0)]["file"]
            freed += f.stat().st_size
            f.unlink()
        return freed

    def ensure(self, what: str) -> bool:
        """True when ``what`` is on the disk (fetched now if needed). False when it cannot be: no room, no network.
        The engine asks this in the middle of an answer, so a failure must be quick: one retry, and after a failure no
        other download is tried for ``RETRY_PAUSE`` seconds (the router then chooses among the experts on this disk)."""
        if not self.have(what) and time.time() < self.retry_after:
            return False
        try:
            f = self.path(what, retries=1)
            os.utime(f)                                              # the time of the last use: what make_room sorts by
            return True
        except (FetchError, OSError) as ex:
            self.retry_after = time.time() + RETRY_PAUSE
            if not self.warned and not offline():
                self.warned = True
                self.log(f"  [an expert could not be downloaded ({ex}); the router chooses among the experts on this disk]")
            return False

    def cached(self) -> list[str]:
        return [v for v in self.order if self.have(v)]

    def cached_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.dir.iterdir() if f.is_file())

    def evict(self, keep: tuple = ()) -> int:
        """Delete cached expert files (never the seed, the output layer or the router). Returns the bytes freed."""
        n = 0
        for v in self.cached():
            if v not in keep:
                f = self.dir / self.experts[v]["file"]
                n += f.stat().st_size
                f.unlink()
        return n


def offline() -> bool:
    return os.environ.get("MAMBANEST_OFFLINE", "") not in ("", "0")


def fetch_all(library: Library, say=print) -> None:
    """Every expert that fits, in the library's order, never past the disk floor, nothing evicted."""
    todo = [v for v in library.order if not library.have(v)]
    need = sum(library.experts[v]["bytes"] for v in todo)
    room = (free_gb(library.dir) - library.min_free_gb) * 1e9
    if library.cache_gb:
        room = min(room, library.cache_gb * 1e9 - sum(library.experts[v]["bytes"] for v in library.cached()))
    say(f"{len(todo)} experts to download, {need / 1e9:.2f} GB; room on this disk above the floor of {library.min_free_gb:g} GB free: {max(room, 0) / 1e9:.1f} GB")
    t0, got = time.time(), 0
    for i, v in enumerate(todo):
        if library.experts[v]["bytes"] > room:
            say(f"stopped at {got} of {len(todo)}: no more room. The rest are downloaded when the router picks them.")
            break
        library.path(v, quiet=True)
        room -= library.experts[v]["bytes"]
        got += 1
        if got % 8 == 0 or i + 1 == len(todo):
            say(f"  {got} of {len(todo)} experts ({time.time() - t0:.0f} s)")
