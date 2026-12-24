#!/bin/bash
# The measured state of self-grep on one seed: pi_harness/tape/grep_eval.py with the tool on and off, and the research's own
# needle grid (soma_bptt/tape/needle.py). Run on a rented node from the repo:
#   bash pi_harness/tape/grep_state.sh <label> <research run>/<step dir> [trials]
# Results: pi_harness/eval/grep_state/<label>_{on,off,grid}.json on Wasabi.
set -euo pipefail
LABEL=$1; CK=$2; TRIALS=${3:-100}
W=${PI_WORK:-/workspace/w0}; mkdir -p $W/runs/$(dirname $CK) $W/data/longdoc_v4 $W/out
R="env SOMA_S3_PREFIX=mambanest python -m soma_bptt.infra.s3ckpt"      # research objects: read only
M="python -m soma_bptt.infra.s3ckpt"                                    # ours: pi_harness/
[ -f $W/runs/$CK/master.pt ] || $R pull_dir $CK $W/runs/$CK > /dev/null
for f in index.json shard_0001.bin shard_0001.idx.npy shard_0001.json shard_0002.bin shard_0002.idx.npy shard_0002.json; do
  [ -f $W/data/longdoc_v4/$f ] || $R pull_file data_v4/longdoc_v4/$f $W/data/longdoc_v4/$f > /dev/null
done
for MODE in on off; do
  T=1; [ $MODE = off ] && T=0
  python -m pi_harness.tape.grep_eval --ckpt $W/runs/$CK --hay $W/data/longdoc_v4 --out $W/out/${LABEL}_$MODE.json --tool $T --flag 1 --trials $TRIALS --batch_tokens ${BT:-60000}
  $M push_file $W/out/${LABEL}_$MODE.json eval/grep_state/${LABEL}_$MODE.json
done
python -m soma_bptt.tape.needle run --ckpt $W/runs/$CK --hay $W/data/longdoc_v4 --out $W/out/${LABEL}_grid.json --tool 1 --flag 1 --trials 50 --lengths 1024,3800,7800,16000,64000 --batch_tokens ${BT:-60000}
$M push_file $W/out/${LABEL}_grid.json eval/grep_state/${LABEL}_grid.json
