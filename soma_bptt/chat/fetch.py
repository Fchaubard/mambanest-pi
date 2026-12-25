"""Getting the weight files onto the Mac: resumable, checksummed, lazy. Standard library only.

A *source* is where the release lives. Three kinds, chosen by its spelling:

    s3://<bucket>/<prefix>      a private S3 bucket (Wasabi). Needs WASABI_ACCESS_KEY and WASABI_SECRET_KEY (or the AWS names) in
                                the environment; WASABI_ENDPOINT / WASABI_REGION say where (default: Wasabi us-east-1).
    https://<host>/<path>       a plain web folder (what a public release would be): GET with a Range header, no key.
    /a/local/folder             files already on a disk.

Default: ``MAMBANEST_SOURCE`` in the environment, else ``s3://$SOMA_S3_BUCKET/mambanest/release/mlx`` (``MAMBANEST_S3_PREFIX`` changes ``mambanest``).
``MAMBANEST_OFFLINE=1``: nothing is downloaded; the router chooses among the experts already on the disk.

A file is written to ``<name>.part``, continued from where a broken download stopped (HTTP Range), checked against the size and
the SHA-256 of the manifest, and only then renamed. A wrong checksum deletes the part and stops: nothing unchecked is ever loaded.
"""
from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional

CHUNK = 1 << 20
WEIGHTS_RELEASE_TAG = os.environ.get("MAMBANEST_RELEASE_TAG", "weights-v2")
DEFAULT_RELEASE_SOURCE = f"https://github.com/Fchaubard/mambanest-pi/releases/download/{WEIGHTS_RELEASE_TAG}"
GH_MAX_ASSET_BYTES = 1_900_000_000
USER_AGENT = "mambanest-pi/2.0"


class FetchError(RuntimeError):
    pass


def default_source() -> str:
    src = os.environ.get("MAMBANEST_SOURCE", "")
    if src:
        return src
    bucket = os.environ.get("SOMA_S3_BUCKET", "")
    if bucket:
        return f"s3://{bucket}/{os.environ.get('MAMBANEST_S3_PREFIX', 'mambanest').strip('/')}/release/mlx"
    local_weights = Path(__file__).resolve().parents[2] / "weights"
    if local_weights.is_dir() and ((local_weights / "pi-wholenest-v10").is_dir() or (local_weights / "pi-memgpt-4096").is_dir()):
        return str(local_weights)
    return DEFAULT_RELEASE_SOURCE


def default_cache() -> Path:
    return Path(os.environ.get("MAMBANEST_CACHE", "") or (Path.home() / ".cache" / "mambanest"))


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


# ── S3 (signature version 4), GET only ─────────────────────────────────────────────────────────────
def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def s3_request(url: str, region: str, access: str, secret: str, headers: Optional[dict] = None, now: Optional[datetime.datetime] = None) -> urllib.request.Request:
    """A signed GET for ``url`` (path-style: https://endpoint/bucket/key). ``headers`` may carry Range (it is not signed)."""
    u = urllib.parse.urlsplit(url)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    amz, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    empty = hashlib.sha256(b"").hexdigest()
    canon_uri = urllib.parse.quote(urllib.parse.unquote(u.path), safe="/-_.~")
    q = sorted(urllib.parse.parse_qsl(u.query, keep_blank_values=True))
    canon_q = "&".join(f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}" for k, v in q)
    signed = "host;x-amz-content-sha256;x-amz-date"
    canon = "\n".join(["GET", canon_uri, canon_q, f"host:{u.netloc}", f"x-amz-content-sha256:{empty}", f"x-amz-date:{amz}", "", signed, empty])
    scope = f"{day}/{region}/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz, scope, hashlib.sha256(canon.encode()).hexdigest()])
    k = _sign(_sign(_sign(_sign(("AWS4" + secret).encode(), day), region), "s3"), "aws4_request")
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    full = urllib.parse.urlunsplit((u.scheme, u.netloc, canon_uri, canon_q, ""))
    req = urllib.request.Request(full, method="GET")
    req.add_header("x-amz-date", amz)
    req.add_header("x-amz-content-sha256", empty)
    req.add_header("Authorization", f"AWS4-HMAC-SHA256 Credential={access}/{scope}, SignedHeaders={signed}, Signature={sig}")
    for name, v in (headers or {}).items():
        req.add_header(name, v)
    return req


class Source:
    """One place the release can be read from. ``open(rel, start)`` returns a response-like object (``read``, ``status``)."""

    def __init__(self, spec: str) -> None:
        self.spec = spec.rstrip("/")
        self.kind = "s3" if spec.startswith("s3://") else "http" if spec.startswith(("http://", "https://")) else "dir"
        self.gh_release_base = ""
        self.gh_prefix = ""
        if self.kind == "http" and "/releases/download/" in self.spec:
            pre, _, after = self.spec.partition("/releases/download/")
            parts = after.split("/", 1)
            self.gh_release_base = f"{pre}/releases/download/{parts[0]}"
            self.gh_prefix = parts[1].strip("/") if len(parts) > 1 else ""
        if self.kind == "s3":
            rest = self.spec[len("s3://"):]
            self.bucket, _, self.prefix = rest.partition("/")
            self.region = os.environ.get("WASABI_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
            self.endpoint = (os.environ.get("WASABI_ENDPOINT") or os.environ.get("AWS_ENDPOINT_URL") or f"https://s3.{self.region}.wasabisys.com").rstrip("/")
            self.access = os.environ.get("WASABI_ACCESS_KEY") or os.environ.get("AWS_ACCESS_KEY_ID") or ""
            self.secret = os.environ.get("WASABI_SECRET_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY") or ""
            if not self.access or not self.secret:
                raise FetchError("the weight source is a private bucket and no key is set: point MAMBANEST_SOURCE at a local folder or a public URL")

    def describe(self) -> str:
        return {"s3": f"private bucket {self.spec}", "http": f"web release {self.spec}", "dir": f"local folder {self.spec}"}[self.kind]

    def _request(self, rel: str, start: int, end: Optional[int] = None):
        headers = {"User-Agent": USER_AGENT}
        if end is not None:
            headers["Range"] = f"bytes={start}-{end}"
        elif start:
            headers["Range"] = f"bytes={start}-"
        if self.kind == "s3":
            s3_hdrs = {k: v for k, v in headers.items() if k != "User-Agent"}
            key = f"{self.prefix}/{rel}".lstrip("/")
            return s3_request(f"{self.endpoint}/{self.bucket}/{key}", self.region, self.access, self.secret, s3_hdrs)
        if self.gh_release_base:
            logical = f"{self.gh_prefix}/{rel}".strip("/") if self.gh_prefix else rel.strip("/")
            flat_name = logical.replace("/", "__")
            return urllib.request.Request(f"{self.gh_release_base}/{urllib.parse.quote(flat_name)}", headers=headers, method="GET")
        return urllib.request.Request(f"{self.spec}/{urllib.parse.quote(rel)}", headers=headers, method="GET")

    def open(self, rel: str, start: int = 0, timeout: float = 60.0, end: Optional[int] = None):
        if self.kind == "dir":
            f = open(Path(self.spec) / rel, "rb")
            f.seek(start)
            f.status = 206 if (start or end is not None) else 200
            return f
        try:
            return urllib.request.urlopen(self._request(rel, start, end=end), timeout=timeout)
        except urllib.error.HTTPError as ex:
            if ex.code == 416:                                       # the part on the disk is already the whole file
                raise
            raise FetchError(f"{self.describe()}: {rel}: HTTP {ex.code} {ex.reason}") from None
        except urllib.error.URLError as ex:
            raise FetchError(f"{self.describe()}: {rel}: {ex.reason}") from None

    def read_json(self, rel: str) -> dict:
        with self.open(rel) as r:
            return json.loads(r.read().decode())


def _fetch_parallel(source: Source, rel: str, part: Path, size: int,
                    progress: Optional[Callable[[int, Optional[int]], None]] = None,
                    streams: int = 12, retries: int = 3) -> bool:
    """Fast multi-stream HTTP/S3 Range download into pre-allocated ``part`` file. Returns False to fall back to sequential."""
    import concurrent.futures
    import threading

    if source.kind not in ("s3", "http") or size < (4 << 20) or streams <= 1:
        return False
    fd = os.open(str(part), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    lock = threading.Lock()
    done_bytes = [0]
    try:
        os.ftruncate(fd, size)

        def get_slice(idx: int) -> None:
            a = (size * idx) // streams
            b = (size * (idx + 1)) // streams - 1
            if b < a:
                return
            want = b - a + 1
            for att in range(retries + 1):
                got = 0
                try:
                    with source.open(rel, a, timeout=30.0, end=b) as r:
                        if getattr(r, "status", 200) != 206:
                            raise OSError("range request not honored")
                        while got < want:
                            chunk = r.read(min(CHUNK, want - got))
                            if not chunk:
                                break
                            os.pwrite(fd, chunk, a + got)
                            got += len(chunk)
                            if progress:
                                with lock:
                                    done_bytes[0] += len(chunk)
                                    progress(done_bytes[0], size)
                    if got == want:
                        return
                    raise OSError(f"short slice {got}/{want}")
                except Exception:
                    if progress and got:
                        with lock:
                            done_bytes[0] = max(0, done_bytes[0] - got)
                    if att >= retries:
                        raise
                    time.sleep(0.5 * (att + 1))

        with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as pool:
            futs = [pool.submit(get_slice, i) for i in range(streams)]
            for ft in futs:
                ft.result()
        return True
    except Exception:
        try:
            os.ftruncate(fd, 0)
        except OSError:
            pass
        return False
    finally:
        os.close(fd)


def fetch(source: Source, rel: str, dest: Path, size: Optional[int] = None, sha256: Optional[str] = None,
          progress: Optional[Callable[[int, Optional[int]], None]] = None, retries: int = 4, min_free_gb: float = 0.0) -> Path:
    """``dest`` holds ``rel`` of the source, whole and checked. Continues ``dest.part`` when one is there."""
    dest = Path(dest)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have > size:
        part.unlink()
        have = 0
    need = (size or 0) - have
    if min_free_gb and free_gb(dest.parent) - need / 1e9 < min_free_gb:
        raise FetchError(f"not enough disk for {rel}: {need / 1e6:.0f} MB needed, {free_gb(dest.parent):.1f} GB free, and {min_free_gb:.1f} GB must stay free "
                         "(MAMBANEST_MIN_FREE_GB changes the floor; /evict in the chat or `mambanest clean` frees cached experts)")
    # Transparent multi-part shard download for >1.9 GB weights hosted on GitHub Releases (2.0 GiB per-asset limit)
    if source.kind == "http" and getattr(source, "gh_release_base", "") and size is not None and size > GH_MAX_ASSET_BYTES:
        n_shards = (size + GH_MAX_ASSET_BYTES - 1) // GH_MAX_ASSET_BYTES
        shard_files: list[Path] = []
        done_prev = 0
        for s_idx in range(n_shards):
            s_off = s_idx * GH_MAX_ASSET_BYTES
            s_len = min(GH_MAX_ASSET_BYTES, size - s_off)
            sp = dest.with_name(f"{dest.name}.ghshard{s_idx}")
            s_prog = (lambda h, _sz, base=done_prev: progress(base + h, size)) if progress else None
            fetch(source, f"{rel}.part{s_idx}", sp, size=s_len, sha256=None, progress=s_prog, retries=retries, min_free_gb=0.0)
            shard_files.append(sp)
            done_prev += s_len
        with open(part, "wb") as out_f:
            for sp in shard_files:
                with open(sp, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=1 << 22)
                sp.unlink(missing_ok=True)
        if part.stat().st_size != size:
            raise FetchError(f"{rel}: {part.stat().st_size} bytes after shard stitch, manifest says {size}")
        if sha256 is not None:
            got = sha256_file(part)
            if got != sha256:
                part.unlink(missing_ok=True)
                raise FetchError(f"{rel}: checksum mismatch after shard stitch. Expected {sha256[:16]}..., got {got[:16]}...")
        os.replace(part, dest)
        return dest
    streams = int(os.environ.get("MAMBANEST_FETCH_STREAMS", "12") or 12)
    used_parallel = False
    if size is not None and have == 0 and streams > 1 and source.kind in ("s3", "http") and size >= (4 << 20):
        used_parallel = _fetch_parallel(source, rel, part, size, progress=progress, streams=streams)
        if used_parallel:
            have = part.stat().st_size if part.exists() else 0
    attempt = 0
    while not used_parallel and (size is None or have < size):
        try:
            with source.open(rel, have) as r, open(part, "ab" if have else "wb") as out:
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
            raise OSError(f"the connection closed at {have} of {size} bytes")
        except urllib.error.HTTPError as ex:                        # 416: nothing left to ask for
            if ex.code == 416:
                break
            raise
        except (OSError, FetchError) as ex:
            attempt += 1
            if attempt > retries or isinstance(ex, FetchError):
                raise FetchError(f"{rel}: download failed after {attempt} tries ({ex}); run again to continue from {have} bytes") from None
            time.sleep(min(2 ** attempt, 20))
            have = part.stat().st_size if part.exists() else 0
    if size is not None and part.stat().st_size != size:
        raise FetchError(f"{rel}: {part.stat().st_size} bytes on the disk, the manifest says {size}")
    if sha256 is not None:
        got = sha256_file(part)
        if got != sha256:
            part.unlink()
            raise FetchError(f"{rel}: checksum mismatch (the part was deleted; run again). Expected {sha256[:16]}..., got {got[:16]}...")
    os.replace(part, dest)
    return dest


class Library:
    """The release as the Mac sees it: a manifest, a cache folder, and files fetched when first asked for."""

    def __init__(self, source: Optional[str] = None, lib: str = "base64h", manifest: str = "v1", cache: Optional[Path] = None,
                 min_free_gb: Optional[float] = None, log: Callable[[str], None] = print) -> None:
        self.lib, self.manifest_name, self.log = lib, manifest, log
        self.dir = Path(cache or default_cache()) / lib
        self.dir.mkdir(parents=True, exist_ok=True)
        self.min_free_gb = float(os.environ.get("MAMBANEST_MIN_FREE_GB", "6")) if min_free_gb is None else float(min_free_gb)
        self.cache_gb = float(os.environ.get("MAMBANEST_CACHE_GB", "0") or 0)       # 0 = no cap on the experts kept on the disk
        self.in_use = lambda: ()                                                    # the experts that must not be evicted (set by the runtime)
        self.warned = False
        self._source_spec, self._source = source, None
        mf = self.dir / f"manifest_{manifest}.json"
        if not mf.exists():
            data = self.source.read_json(f"{lib}/manifest_{manifest}.json")
            tmp = mf.with_name(mf.name + ".part")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, mf)
        self.man = json.loads(mf.read_text())
        self.experts = {e["vertex"]: e for e in self.man["experts"]}
        self.order = [e["vertex"] for e in sorted(self.man["experts"], key=lambda e: e["position"])]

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

    def have(self, what: str) -> bool:
        i = self.info(what)
        f = self.dir / i["file"]
        return f.exists() and f.stat().st_size == i["bytes"]

    def path(self, what: str, quiet: bool = False) -> Path:
        """The local file of ``what`` ("head", "seed", "router:<kind>", or an expert's vertex), downloaded when missing."""
        i = self.info(what)
        f = self.dir / i["file"]
        if f.exists() and f.stat().st_size == i["bytes"]:
            return f
        if os.environ.get("MAMBANEST_OFFLINE", "") not in ("", "0"):
            raise FetchError(f"{what} is not on this disk and MAMBANEST_OFFLINE is set: nothing is downloaded")
        self.make_room(i["bytes"], keep=(what,))
        t0, last = time.time(), [0.0]

        def prog(have, size):
            if not quiet and sys.stdout.isatty() and time.time() - last[0] > 0.5:
                last[0] = time.time()
                print(f"\r  fetching {what}: {have / 1e6:6.0f} / {size / 1e6:.0f} MB", end="", flush=True)
        fetch(self.source, f"{self.lib}/{i['file']}", f, i["bytes"], i["sha256"], prog, min_free_gb=self.min_free_gb)
        if not quiet:
            print(("\r" if sys.stdout.isatty() else "") + f"  fetched {what}: {i['bytes'] / 1e6:.0f} MB in {time.time() - t0:.1f} s, checksum ok" + " " * 12, flush=True)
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
        """True when ``what`` is on the disk (fetched now if needed). False when it cannot be: no room, no network."""
        try:
            f = self.path(what, quiet=not sys.stdout.isatty())
            os.utime(f)                                              # the time of the last use: what make_room sorts by
            return True
        except (FetchError, OSError) as ex:
            if not self.warned and os.environ.get("MAMBANEST_OFFLINE", "") in ("", "0"):
                self.warned = True
                self.log(f"  [an expert could not be fetched ({ex}); the router chooses among the experts on this disk]")
            return False

    def cached(self) -> list[str]:
        return [v for v in self.order if self.have(v)]

    def cached_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.dir.rglob("*") if f.is_file())

    def evict(self, keep: tuple = ()) -> int:
        """Delete cached expert files (never the seed, the head or the router). Returns the bytes freed."""
        n = 0
        for v in self.cached():
            if v not in keep:
                f = self.dir / self.experts[v]["file"]
                n += f.stat().st_size
                f.unlink()
        return n
