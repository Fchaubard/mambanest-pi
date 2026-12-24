"""Where the pi harness keeps its things on Wasabi, and how it reads the research's.

Two stores, never mixed:

    mine()       bucket prefix ``pi_harness/``: data, teacher text, runs, checkpoints, evals, release weights. Read and write.
                 Nothing is overwritten (``put_new`` refuses an existing key) and nothing is deleted.
    research()   bucket prefix ``mambanest/``: the research's seed, experts, caches and dev sets. READ ONLY: every writing
                 method raises.

The nodes of the pi harness run with ``SOMA_S3_PREFIX=pi_harness`` in their environment, so a tool of ``soma_bptt`` that
writes "to the bucket" writes under ``pi_harness/`` there. A research object is pulled by naming the prefix on that one
command (``SOMA_S3_PREFIX=mambanest python -m soma_bptt.infra.s3ckpt pull_dir ...``) or with ``research()``.
"""
from __future__ import annotations

import os

MINE = "pi_harness"
RESEARCH = "mambanest"


class _ReadOnly:
    """The research store: reads pass through, writes raise."""

    _WRITES = ("write_json", "delete", "upload_file", "upload_dir", "push_checkpoint", "prune", "heartbeat", "acquire_lease",
               "renew_lease", "release_lease")

    def __init__(self, s3) -> None:
        self._s3 = s3

    def __getattr__(self, name):
        if name in self._WRITES:
            raise PermissionError(f"the research prefix is read-only for the pi harness ({name})")
        return getattr(self._s3, name)


def _s3(prefix: str):
    from soma_bptt.infra.s3ckpt import S3Checkpoints
    return S3Checkpoints(os.environ["SOMA_S3_BUCKET"], prefix)


def mine():
    return _s3(MINE)


def research():
    return _ReadOnly(_s3(RESEARCH))


def exists(s3, rel: str) -> bool:
    """True / False from the bucket's own answer. A failure that is not "no such key" (no network, DNS, a timeout) is tried again for
    about two minutes and then RAISED: 2026-11-30 a network drop on the Mac read as "the key is missing", and a keeper gave a finished
    job out again."""
    import time
    last = None
    for i in range(6):
        try:
            s3.client.head_object(Bucket=s3.bucket, Key=s3.key(rel))
            return True
        except Exception as e:  # noqa: BLE001
            code = str(getattr(e, "response", {}).get("Error", {}).get("Code", "")) if hasattr(e, "response") else ""
            if code in ("404", "NoSuchKey", "NotFound"):
                return False
            last = e
            time.sleep(5 * (i + 1))
    raise last


def put_new(s3, local, rel: str) -> bool:
    """Upload ``local`` to ``rel`` unless the key exists. True = uploaded."""
    if exists(s3, rel):
        return False
    s3.upload_file(local, rel)
    return True


def put_json_new(s3, rel: str, payload) -> bool:
    if exists(s3, rel):
        return False
    s3.write_json(rel, payload)
    return True


def get_text(s3, rel: str) -> str:
    return s3.client.get_object(Bucket=s3.bucket, Key=s3.key(rel))["Body"].read().decode(errors="replace")
