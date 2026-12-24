#!/usr/bin/env bash
# Resumable, batched GitHub Release publisher for `weights-v2` (Mac `.safetensors`/`.npz` + iOS `.mbn` Metal weights).
# Passes batches of 6 assets per `gh release upload` call (Go concurrent upload) with per-file retry fallback,
# and extracts/uploads/deletes >1.9 GB shards (`4b/body_int6.safetensors`) one shard at a time.
#
# Usage:
#   ./scripts/publish_weights_v2.sh [weights-v2] [/path/to/staging_dir] [--core-only]
set -euo pipefail

TAG="${1:-weights-v2}"
DIR="${2:-/Users/francoischaubard/Downloads/.mambanest_weights_v2_staging}"
CORE_ONLY="${3:-}"
REPO="${MAMBANEST_REPO:-Fchaubard/mambanest-pi}"
TRIES="${MAMBANEST_UPLOAD_TRIES:-4}"
BATCH_SIZE="${MAMBANEST_UPLOAD_BATCH:-6}"

command -v gh >/dev/null 2>&1 || { echo "publish: GitHub CLI (gh) not found" >&2; exit 1; }
[ -f "$DIR/UPLOAD_ORDER.tsv" ] || { echo "publish: $DIR/UPLOAD_ORDER.tsv missing; run scripts/stage_weights_v2.py first." >&2; exit 1; }

if ! gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  echo "==> Creating GitHub Release $TAG in $REPO ..."
  gh release create "$TAG" --repo "$REPO" --title "MambaNest v2 Weights — Mac MLX + iOS Metal ($TAG)" \
    --notes "MambaNest v2 model weights for Apple Silicon Mac (MLX: 800m v7 GRPO seed + all T-shirt seeds + routed 81M pi-memgpt-4096 experts + 40m speculative drafter) and On-Device iOS (16 KB VM-page-aligned zero-copy Metal .mbn pack). Automatically fetched and SHA-256 verified by ./mambanest and the iOS app. License: Apache 2.0."
fi

listing() {
  gh release view "$TAG" --repo "$REPO" --json assets --jq '.assets[] | "\(.name)\t\(.size)\t\(.state)"' 2>/dev/null || true
}

HAVE="$(listing)"
TOTAL="$(wc -l < "$DIR/UPLOAD_ORDER.tsv" | tr -d ' ')"
IDX=0
UP=0
SKIP=0

BATCH_PATHS=()
BATCH_LABELS=()

flush_batch() {
  local count="${#BATCH_PATHS[@]}"
  [ "$count" -eq 0 ] && return 0
  echo "==> Uploading batch of $count assets: ${BATCH_LABELS[*]} ..."
  if gh release upload "$TAG" "${BATCH_PATHS[@]}" --repo "$REPO" --clobber >/dev/null 2>&1; then
    UP=$((UP + count))
  else
    echo "    Batch upload hit transient error; retrying individually..."
    for p in "${BATCH_PATHS[@]}"; do
      local bn
      bn="$(basename "$p")"
      local try=1
      until gh release upload "$TAG" "$p" --repo "$REPO" --clobber >/dev/null; do
        if [ "$try" -ge "$TRIES" ]; then
          echo "publish: failed uploading $bn after $try attempts." >&2
          exit 1
        fi
        try=$((try + 1))
        sleep $((try * 3))
      done
      UP=$((UP + 1))
    done
  fi
  BATCH_PATHS=()
  BATCH_LABELS=()
}

while IFS=$'\t' read -r KIND NAME ARG3 ARG4 ARG5; do
  [ -z "$KIND" ] && continue
  IDX=$((IDX + 1))

  if [ "$KIND" = "FILE" ]; then
    SIZE="$ARG3"
    if [ "$CORE_ONLY" = "--core-only" ] && [[ "$NAME" == pi-memgpt-4096__body__* ]] && [ "$IDX" -gt 95 ]; then
      continue
    fi
    if printf '%s\n' "$HAVE" | grep -q -x -F "${NAME}"$'\t'"${SIZE}"$'\t'"uploaded"; then
      SKIP=$((SKIP + 1))
      continue
    fi
    BATCH_PATHS+=("$DIR/$NAME")
    BATCH_LABELS+=("[$IDX/$TOTAL]$NAME($((SIZE / 1000000))MB)")
    # Flush immediately if a single file is >= 350 MB or batch reached BATCH_SIZE
    if [ "$SIZE" -ge 350000000 ] || [ "${#BATCH_PATHS[@]}" -ge "$BATCH_SIZE" ]; then
      flush_batch
    fi
  elif [ "$KIND" = "SHARD" ]; then
    [ "$CORE_ONLY" = "--core-only" ] && continue
    flush_batch
    SRC_FILE="$ARG3"
    OFFSET="$ARG4"
    SLEN="$ARG5"
    if printf '%s\n' "$HAVE" | grep -q -x -F "${NAME}"$'\t'"${SLEN}"$'\t'"uploaded"; then
      SKIP=$((SKIP + 1))
      continue
    fi
    TMP_SHARD="$DIR/$NAME"
    echo "[$IDX/$TOTAL] Extracting & uploading shard $NAME ($((SLEN / 1000000)) MB) ..."
    python3 -c '
import os, sys
src, dst, off, ln = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
fd_in = os.open(src, os.O_RDONLY)
with open(dst, "wb") as out:
    rem, cur = ln, off
    while rem > 0:
        b = os.pread(fd_in, min(1 << 22, rem), cur)
        if not b:
            break
        out.write(b)
        cur += len(b)
        rem -= len(b)
os.close(fd_in)
' "$SRC_FILE" "$TMP_SHARD" "$OFFSET" "$SLEN"
    try=1
    until gh release upload "$TAG" "$TMP_SHARD" --repo "$REPO" --clobber >/dev/null; do
      if [ "$try" -ge "$TRIES" ]; then
        rm -f "$TMP_SHARD"
        echo "publish: failed uploading shard $NAME after $try attempts." >&2
        exit 1
      fi
      try=$((try + 1))
      sleep $((try * 4))
    done
    rm -f "$TMP_SHARD"
    UP=$((UP + 1))
  fi
done < "$DIR/UPLOAD_ORDER.tsv"

flush_batch

if [ -f "$DIR/SHA256SUMS" ]; then
  gh release upload "$TAG" "$DIR/SHA256SUMS" --repo "$REPO" --clobber >/dev/null || true
fi

echo "==> Done! Uploaded=$UP, Skipped=$SKIP in https://github.com/$REPO/releases/tag/$TAG"
