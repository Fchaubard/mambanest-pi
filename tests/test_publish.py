"""scripts/publish_release.sh against a stand-in for the GitHub CLI: it can be stopped and run again."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

FAKE_GH = r'''#!/usr/bin/env python3
"""A stand-in for gh: the release is a JSON file. GH_FAIL_AT=N makes the Nth upload of a run fail (and every one after it)."""
import json, os, sys
state_file = os.environ["GH_STATE"]
st = json.load(open(state_file)) if os.path.exists(state_file) else None
a = sys.argv[1:]
log = open(os.environ["GH_LOG"], "a")
def save(): json.dump(st, open(state_file, "w"))
assert a[0] == "release", a
if a[1] == "view":
    if st is None:
        sys.exit(1)
    if "--json" in a:
        field = a[a.index("--json") + 1]
        if field == "assets":
            for n, (size, state) in st["assets"].items():
                print(f"{n}\t{size}\t{state}")
        elif field == "isDraft":
            print("true" if st["draft"] else "false")
    sys.exit(0)
if a[1] == "create":
    assert "--draft" in a and a[2] == os.environ["GH_TAG"]
    st = {"draft": True, "assets": {}}
    save(); log.write("create\n"); sys.exit(0)
if a[1] == "upload":
    name = a[3]
    n = int(os.environ.get("GH_COUNT_FILE") and open(os.environ["GH_COUNT_FILE"]).read() or 0) + 1
    open(os.environ["GH_COUNT_FILE"], "w").write(str(n))
    fail = int(os.environ.get("GH_FAIL_AT", 0))
    if fail and n >= fail:
        st["assets"][name] = [0, "starter"]            # a broken upload leaves a stub behind
        save(); sys.exit(1)
    assert "--clobber" in a
    st["assets"][name] = [os.path.getsize(name), "uploaded"]
    save(); log.write(f"upload {name}\n"); sys.exit(0)
if a[1] == "edit":
    assert "--draft=false" in a
    st["draft"] = False
    save(); log.write("publish\n"); sys.exit(0)
sys.exit(2)
'''


def test_publish_is_restartable_and_puts_the_manifest_last(tmp_path):
    stage = tmp_path / "staging"
    stage.mkdir()
    names = ["head_int8.safetensors", "seed_int6.safetensors", "router_tfidf.npz", "expert_0-1_int6.safetensors", "expert_0-2_int6.safetensors", "manifest.json"]
    for i, n in enumerate(names):
        (stage / n).write_bytes(bytes([i]) * (100 + i))
    (stage / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((stage / n).read_bytes()).hexdigest()}  {n}\n" for n in sorted(names)))
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "gh").write_text(FAKE_GH)
    (bin_ / "gh").chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", GH_STATE=str(tmp_path / "release.json"), GH_LOG=str(tmp_path / "gh.log"), GH_TAG="weights-v1",
               GH_COUNT_FILE=str(tmp_path / "count"), MAMBANEST_UPLOAD_TRIES="1")
    script = str(REPO / "scripts" / "publish_release.sh")

    def run(**more):
        (tmp_path / "count").write_text("0")
        return subprocess.run(["bash", script, "weights-v1", str(stage)], env=dict(env, **more), capture_output=True, text=True, timeout=120)
    r = run(GH_FAIL_AT="3")                                             # the third upload breaks
    assert r.returncode == 1 and "Run the script again" in r.stderr
    st = json.loads((tmp_path / "release.json").read_text())
    assert st["draft"] and sum(s == "uploaded" for _n, s in st["assets"].values()) == 2
    r = run()                                                           # again: the two that are there are skipped
    assert r.returncode == 0, r.stderr
    assert "5 uploaded, 2 already there, 7 assets" in r.stdout and "now public" in r.stdout
    log = (tmp_path / "gh.log").read_text().split("\n")
    uploads = [x.split(" ", 1)[1] for x in log if x.startswith("upload ")]
    assert len(uploads) == 7 and len(set(uploads)) == 7 and uploads[-1] == "manifest.json" and log.count("create") == 1 and log[-2] == "publish"
    st = json.loads((tmp_path / "release.json").read_text())
    assert not st["draft"] and {n: s for n, (s, _x) in st["assets"].items()} == {n: (stage / n).stat().st_size for n in names + ["SHA256SUMS"]}
    r = run()                                                           # a third time: nothing to do
    assert r.returncode == 0 and "0 uploaded, 7 already there" in r.stdout and (tmp_path / "gh.log").read_text().count("upload ") == 7
    # a damaged file in the staging folder: nothing is uploaded
    (stage / "seed_int6.safetensors").write_bytes(b"x")
    r = run()
    assert r.returncode == 1 and "does not match its checksum" in r.stderr
    # the tag must be the one the code downloads
    r = subprocess.run(["bash", script, "weights-v9", str(stage)], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and 'downloads the release "weights-v1"' in r.stderr
