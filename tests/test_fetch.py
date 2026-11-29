"""The downloader against a local server: flat names, Range resume, checksums, redirects, clear errors. No model, no GPU."""
import errno
import hashlib
import json
import os
import socket

import pytest

from mambanest_pi import WEIGHTS
from mambanest_pi import fetch as F

from conftest import load_script

DATA = bytes(range(256)) * 4096              # 1,048,576 bytes
SHA = hashlib.sha256(DATA).hexdigest()
nowait = lambda s: None                      # noqa: E731


def put(web, name="blob.bin", data=DATA):
    (web.root / name).write_bytes(data)
    return name


def manifest(root, experts=("0.967", "0.12")):
    """A small release in ``root``: head, seed, router and two experts, each a few bytes."""
    def entry(name, data, **more):
        (root / name).write_bytes(data)
        return {"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **more}
    man = {"format": 2, "name": WEIGHTS, "body_bits": 6, "head_bits": 8, "model": {"d_model": 8, "vocab_size": 64},
           "head": entry("head_int8.safetensors", b"head" * 100), "seed": entry("seed_int6.safetensors", b"seed" * 100),
           "experts": [entry(F.expert_file(e, 6), f"expert {e}".encode() * 50, id=e, position=i) for i, e in enumerate(experts)],
           "router": {"tfidf": entry("router_tfidf.npz", b"router" * 10, classes=["seed", *experts])}, "pi": {"tools": True}}
    (root / "manifest.json").write_text(json.dumps(man))
    return man


# ── names ──────────────────────────────────────────────────────────────────────────────────────────
def test_asset_names_are_flat_and_plain():
    assert F.expert_file("0.967", 6) == "expert_0-967_int6.safetensors"
    assert F.DEFAULT_SOURCE == "https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v1"
    for name in ("manifest.json", "seed_int6.safetensors", "head_int8.safetensors", "router_tfidf.npz", F.expert_file("0.1059", 6)):
        assert F.SAFE_NAME.match(name)
    for name in ("body/0-967_int6.safetensors", "../x", ".hidden", "a b.bin", "a%20b", "", "x/../y", "é.bin"):
        assert not F.SAFE_NAME.match(name)


def test_a_manifest_with_a_path_in_it_is_refused(tmp_path):
    man = manifest(tmp_path)
    assert F.check_manifest(man) is man
    for bad in ("body/seed.safetensors", "../../etc/passwd", "/abs/file"):
        m = json.loads(json.dumps(man))
        m["experts"][0]["file"] = bad
        with pytest.raises(F.FetchError, match="flat file name"):
            F.check_manifest(m)
    m = json.loads(json.dumps(man))
    m["seed"]["sha256"] = "abc"
    with pytest.raises(F.FetchError):
        F.check_manifest(m)
    with pytest.raises(F.FetchError, match="format 2"):
        F.check_manifest({"format": 1, "experts": []})


def test_make_release_writes_flat_names_and_keeps_sizes_and_checksums(tmp_path):
    mr = load_script("make_release")
    build = tmp_path / "build"
    (build / "body").mkdir(parents=True)
    (build / "router").mkdir()

    def entry(rel, data, **more):
        (build / rel).write_bytes(data)
        return {"file": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **more}
    src = {"body_bits": 6, "head_bits": 8, "group": 64, "model": {"d_model": 8, "vocab_size": 64, "unused": 1},
           "head": entry("head_int8.safetensors", b"H" * 300, source="some/folder/master.pt (a note)"),
           "seed": entry("body/seed_run-a_step_12_int6.safetensors", b"S" * 200, source="run-a/step_12"),
           "experts": [entry("body/0-967_int6.safetensors", b"A" * 100, vertex="0.967", id="0.967", position=1, source="a/long/internal/path"),
                       entry("body/0-12_int6.safetensors", b"B" * 100, vertex="0.12", id="0.12", position=0)],
           "router": {"tfidf": entry("router/tfidf_x.npz", b"R" * 50, n_buckets=16384, hidden=512, window=256, classes=["seed", "0.967", "0.12"], dev_loss={"x": 1})},
           "pi": {"tools": True, "tape": True, "window": 0, "sampler": {"temperature": 0.3}, "seed_run": "run-a/step_12"}}
    (tmp_path / "src.json").write_text(json.dumps(src))
    out = tmp_path / "staging"
    assert mr.main(["--manifest", str(tmp_path / "src.json"), "--from", str(tmp_path / "nothing"), "--from", str(build), "--out", str(out)]) == 0
    man = F.check_manifest(json.loads((out / "manifest.json").read_text()))
    assert sorted(p.name for p in out.iterdir()) == ["SHA256SUMS", "expert_0-12_int6.safetensors", "expert_0-967_int6.safetensors", "head_int8.safetensors", "manifest.json",
                                                    "router_tfidf.npz", "seed_int6.safetensors"]
    assert [e["id"] for e in man["experts"]] == ["0.12", "0.967"] and man["seed"]["run"] == "run-a/step_12"
    assert man["seed"]["sha256"] == src["seed"]["sha256"] and man["experts"][1]["bytes"] == 100
    text = (out / "manifest.json").read_text()
    assert "internal" not in text and "master.pt" not in text and "dev_loss" not in text and "unused" not in text
    assert os.stat(out / "seed_int6.safetensors").st_ino == os.stat(build / "body/seed_run-a_step_12_int6.safetensors").st_ino      # a hard link
    for line in (out / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ")
        assert F.sha256_file(out / name) == sha
    # a file that does not match its checksum stops the script; a missing one is named
    (build / "body/0-12_int6.safetensors").write_bytes(b"C" * 100)
    (out / "expert_0-12_int6.safetensors").unlink()
    assert mr.main(["--manifest", str(tmp_path / "src.json"), "--from", str(build), "--out", str(out)]) == 1
    (build / "body/0-12_int6.safetensors").unlink()
    assert mr.main(["--manifest", str(tmp_path / "src.json"), "--from", str(build), "--out", str(out)]) == 1


# ── the download ───────────────────────────────────────────────────────────────────────────────────
def test_a_whole_file_is_fetched_and_checked(web, tmp_path):
    url, h = web()
    dest = tmp_path / "cache" / put(web)
    seen = []
    assert F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA, progress=lambda a, b: seen.append((a, b))) == dest
    assert dest.read_bytes() == DATA and not dest.with_name("blob.bin.part").exists()
    assert seen[-1] == (len(DATA), len(DATA)) and h.seen[0][2] == ""
    n = len(h.seen)
    F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA)                # already whole: no request
    assert len(h.seen) == n


def test_a_broken_connection_is_continued_with_a_range_request(web, tmp_path):
    url, h = web(drop_after=300_000)
    dest = tmp_path / put(web)
    F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA, wait=nowait)
    assert dest.read_bytes() == DATA
    ranges = [r for _m, _p, r in h.seen]
    assert ranges == ["", "bytes=300000-"]                                   # the second request asks only for the rest


def test_a_part_left_by_an_earlier_run_is_continued(web, tmp_path):
    url, h = web()
    dest = tmp_path / put(web)
    dest.with_name("blob.bin.part").write_bytes(DATA[:123_456])
    F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA)
    assert dest.read_bytes() == DATA and [r for _m, _p, r in h.seen] == ["bytes=123456-"]


def test_a_part_that_is_already_whole_needs_no_bytes(web, tmp_path):
    url, h = web()
    dest = tmp_path / put(web)
    dest.with_name("blob.bin.part").write_bytes(DATA)
    F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA)
    assert dest.read_bytes() == DATA and h.seen == []


def test_a_server_that_ignores_range_starts_the_file_again(web, tmp_path):
    url, h = web(ignore_range=True)
    dest = tmp_path / put(web)
    dest.with_name("blob.bin.part").write_bytes(DATA[:5000])
    F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA)
    assert dest.read_bytes() == DATA


def test_a_wrong_checksum_is_tried_once_more_and_then_nothing_is_kept(web, tmp_path):
    url, h = web(corrupt=True)
    dest = tmp_path / put(web)
    with pytest.raises(F.FetchError, match="checksum mismatch"):
        F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA)
    assert not dest.exists() and not dest.with_name("blob.bin.part").exists()
    assert len(h.seen) == 2                                                  # downloaded twice, kept never


def test_a_damaged_part_is_thrown_away_and_the_file_downloaded_again(web, tmp_path):
    url, h = web()
    dest = tmp_path / put(web)
    dest.with_name("blob.bin.part").write_bytes(b"\0" * 500_000)            # the right length so far, the wrong bytes
    F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA)
    assert dest.read_bytes() == DATA and [r for _m, _p, r in h.seen] == ["bytes=500000-", ""]


def test_a_redirect_is_followed_and_the_range_goes_along(web, tmp_path):
    url, h = web(redirect=True, drop_after=400_000)
    dest = tmp_path / put(web)
    F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA, wait=nowait)
    assert dest.read_bytes() == DATA
    paths = [(p.split("?")[0], r) for _m, p, r in h.seen]
    assert paths == [("/Fchaubard/mambanest-pi/releases/download/weights-v1/blob.bin", ""), ("/_files/blob.bin", ""),
                     ("/Fchaubard/mambanest-pi/releases/download/weights-v1/blob.bin", "bytes=400000-"), ("/_files/blob.bin", "bytes=400000-")]


# ── errors a user can act on ───────────────────────────────────────────────────────────────────────
def test_404_says_the_release_may_not_be_published(web, tmp_path):
    url, _ = web()
    with pytest.raises(F.FetchError, match=r"was not found at .*HTTP 404.*MAMBANEST_SOURCE"):
        F.fetch(F.Source(url), "nothing.bin", tmp_path / "nothing.bin", 10, SHA)
    with pytest.raises(F.FetchError, match="404"):
        F.Library(url, cache=tmp_path / "cache")                             # no manifest there


def test_no_network_says_so(tmp_path):
    with socket.socket() as s:                                               # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    src = F.Source(f"http://127.0.0.1:{port}/x")
    with pytest.raises(F.FetchError, match="cannot reach 127.0.0.1.*network"):
        F.Library(src.spec, cache=tmp_path / "cache")
    with pytest.raises(F.FetchError, match=r"failed after 3 tries.*cannot reach.*run again"):
        F.fetch(src, "blob.bin", tmp_path / "blob.bin", 10, SHA, retries=2, wait=nowait)


def test_a_full_disk_says_so(web, tmp_path, monkeypatch):
    url, _ = web()
    dest = tmp_path / put(web)
    real = open

    def full(path, mode="r", *a, **kw):
        if str(path).endswith(".part") and "b" in mode and mode != "rb":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, mode, *a, **kw)
    monkeypatch.setattr(F, "open", full, raising=False)
    with pytest.raises(F.FetchError, match="the disk is full"):
        F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA, wait=nowait)


def test_the_disk_floor_is_checked_before_a_download(web, tmp_path):
    url, h = web()
    dest = tmp_path / put(web)
    with pytest.raises(F.FetchError, match="not enough disk"):
        F.fetch(F.Source(url), "blob.bin", dest, len(DATA), SHA, min_free_gb=1e9)
    assert h.seen == []


# ── the library ────────────────────────────────────────────────────────────────────────────────────
def test_first_start_downloads_only_the_base_and_experts_on_demand(web, tmp_path, monkeypatch):
    url, h = web()
    man = manifest(web.root)
    monkeypatch.setenv("MAMBANEST_SOURCE", url)
    monkeypatch.setenv("MAMBANEST_CACHE", str(tmp_path / "cache"))
    said = []
    lib = F.Library(log=said.append, out=open(os.devnull, "w"), min_free_gb=0)
    assert lib.dir == tmp_path / "cache" / WEIGHTS and lib.base() == ["head", "seed", "router:tfidf"]
    assert lib.missing_bytes(lib.base()) == 400 + 400 + 60
    for what in lib.base():
        lib.path(what)
    names = [p.rsplit("/", 1)[1] for _m, p, _r in h.seen]
    assert names == ["manifest.json", "head_int8.safetensors", "seed_int6.safetensors", "router_tfidf.npz"] and lib.cached() == []
    assert lib.ensure("0.967") and lib.cached() == ["0.967"] and lib.order == ["0.967", "0.12"]
    assert (lib.dir / "expert_0-967_int6.safetensors").read_bytes() == b"expert 0.967" * 50
    # offline: what is on the disk is used, nothing else is asked for
    n = len(h.seen)
    monkeypatch.setenv("MAMBANEST_OFFLINE", "1")
    lib2 = F.Library(log=said.append, min_free_gb=0)
    assert lib2.path("seed").exists() and not lib2.ensure("0.12") and len(h.seen) == n
    assert lib2.evict() == 600 and lib2.cached() == [] and lib2.have("seed")
    assert man["experts"][0]["file"] == "expert_0-967_int6.safetensors"


def test_a_local_folder_is_a_source_too(tmp_path):
    root = tmp_path / "copy"
    root.mkdir()
    manifest(root)
    lib = F.Library(str(root), cache=tmp_path / "cache", out=open(os.devnull, "w"), min_free_gb=0)
    assert lib.path("head").read_bytes() == b"head" * 100
    (root / "seed_int6.safetensors").unlink()
    with pytest.raises(F.FetchError, match="is not in the folder"):
        lib.path("seed")


def test_an_expert_that_cannot_be_downloaded_fails_fast_and_is_not_tried_again_at_once(web, tmp_path, monkeypatch):
    url, h = web()
    manifest(web.root, experts=("0.1", "0.2", "0.3"))
    said = []
    lib = F.Library(url, cache=tmp_path / "cache", log=said.append, out=open(os.devnull, "w"), min_free_gb=0)
    assert lib.ensure("0.1")
    with socket.socket() as s:                                               # the network goes away
        s.bind(("127.0.0.1", 0))
        lib._source = F.Source(f"http://127.0.0.1:{s.getsockname()[1]}/x")
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    tries = []
    real = F.Source.open
    monkeypatch.setattr(F.Source, "open", lambda self, name, start=0, timeout=30.0: (tries.append(name), real(self, name, start, timeout))[1])
    assert not lib.ensure("0.2") and len(tries) == 2                         # one try and one retry
    assert not lib.ensure("0.3") and len(tries) == 2                         # no new try for two minutes
    assert lib.ensure("0.1") and len(said) == 1 and "could not be downloaded" in said[0]      # what is on the disk still works; said once
    lib.retry_after = 0.0
    lib._source = F.Source(url)                                              # the network is back
    assert lib.ensure("0.3") and lib.cached() == ["0.1", "0.3"]
