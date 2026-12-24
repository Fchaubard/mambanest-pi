"""The self-grep pilot's node worker: runs shell scripts put on Wasabi, one after another.

The pilot has several steps that depend on each other's numbers (the baseline grid, the filter margin, the training, the
measures), so the node is not one batch job: it waits for scripts under ``tape/queue/<run>/`` and runs them in name order.

    <name>.sh        a script; it runs once, from the repository root, after the newest code tarball has been unpacked
    <name>.log       its output (the last lines every minute while it runs, everything at the end)
    <name>.rc        its exit code: written when it ends; a script with an .rc is never run again
    KILL             stops the running script (the key is removed)
    STOP             ends the worker (the job mode then pushes its artifacts and destroys the instance)
    heartbeat.json   time, running script, last lines
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def main(argv=None) -> int:
    from ..infra.s3ckpt import S3Checkpoints
    run = (argv or sys.argv[1:])[0]
    s3 = S3Checkpoints(os.environ["SOMA_S3_BUCKET"], os.environ.get("SOMA_S3_PREFIX", "mambanest"))
    q = f"tape/queue/{run}"
    work = Path("/workspace/tapeq")
    work.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd()
    t_start = time.time()

    def names() -> set:
        return {k.rsplit("/", 1)[-1] for k in s3.list_keys(q + "/")}

    def beat(job: str, tail: str = "") -> None:
        try:
            s3.write_json(f"{q}/heartbeat.json", {"ts": time.time(), "job": job, "up_minutes": round((time.time() - t_start) / 60, 1), "tail": tail[-1500:]})
        except Exception as ex:                                  # pragma: no cover - network
            print(f"[worker] heartbeat failed: {ex}", flush=True)

    def refresh_code() -> None:
        try:
            tar = work / "code.tar.gz"
            s3.download_file(f"code/{run}.tar.gz", tar)
            with tarfile.open(tar) as t:
                t.extractall(repo)
        except Exception as ex:
            print(f"[worker] code refresh failed ({ex}); running the code already here", flush=True)

    print(f"[worker] {run}: waiting for scripts under {q}/", flush=True)
    while True:
        try:
            have = names()
        except Exception as ex:                                  # pragma: no cover - network
            print(f"[worker] list failed: {ex}", flush=True)
            time.sleep(30)
            continue
        if "STOP" in have:
            print("[worker] STOP", flush=True)
            return 0
        if "KILL" in have:
            s3.delete(f"{q}/KILL")
        todo = sorted(n[:-3] for n in have if n.endswith(".sh") and n[:-3] + ".rc" not in have)
        if not todo:
            beat("")
            time.sleep(20)
            continue
        job = todo[0]
        script, log = work / f"{job}.sh", work / f"{job}.log"
        s3.download_file(f"{q}/{job}.sh", script)
        refresh_code()
        print(f"[worker] running {job}", flush=True)
        t0 = time.time()
        with open(log, "w") as lf:
            p = subprocess.Popen(["bash", str(script)], stdout=lf, stderr=subprocess.STDOUT, cwd=str(repo), start_new_session=True)
            last = 0.0
            while p.poll() is None:
                time.sleep(5)
                if time.time() - last >= 60:
                    last = time.time()
                    tail = "".join(open(log, errors="replace").readlines()[-200:])
                    try:
                        (work / f"{job}.tail").write_text(tail)
                        s3.upload_file(work / f"{job}.tail", f"{q}/{job}.log")
                        if "KILL" in names():
                            os.killpg(p.pid, signal.SIGTERM)
                            time.sleep(10)
                            if p.poll() is None:
                                os.killpg(p.pid, signal.SIGKILL)
                            s3.delete(f"{q}/KILL")
                            lf.write("\n[worker] killed on request\n")
                    except Exception as ex:                      # pragma: no cover - network
                        print(f"[worker] log push failed: {ex}", flush=True)
                    beat(job, tail)
        rc = p.returncode
        try:
            if log.stat().st_size > 8_000_000:                   # keep the two ends of a very long log
                data = open(log, errors="replace").read()
                log.write_text(data[:2_000_000] + "\n...\n" + data[-6_000_000:])
            s3.upload_file(log, f"{q}/{job}.log")
            s3.write_json(f"{q}/{job}.rc", {"rc": rc, "seconds": round(time.time() - t0, 1), "ts": time.time()})
        except Exception as ex:                                  # pragma: no cover - network
            print(f"[worker] result push failed: {ex}", flush=True)
            time.sleep(30)
            s3.upload_file(log, f"{q}/{job}.log")
            s3.write_json(f"{q}/{job}.rc", {"rc": rc, "seconds": round(time.time() - t0, 1), "ts": time.time()})
        print(f"[worker] {job} rc={rc} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
