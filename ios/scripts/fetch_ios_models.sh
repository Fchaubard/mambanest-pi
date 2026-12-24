#!/usr/bin/env bash
# Fetch pre-built 16 KB VM-page-aligned `.mbn` Metal weights from GitHub Release `weights-v2`
# into `MambaNestApp/Resources/Models/` for offline Xcode bundling (optional — if skipped, the iOS app
# automatically downloads the core pack over-the-air into Application Support on first launch!).
#
# Usage:
#   ./scripts/fetch_ios_models.sh          # Core 800m seed + 81M head + router/combiner + 8 routed experts (~1.43 GB)
#   ./scripts/fetch_ios_models.sh --all    # Core pack + 400m, 80m, 40m, and 8m T-shirt seeds (~2.29 GB)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${MAMBANEST_IOS_MODELS_DIR:-$HERE/../MambaNestApp/Resources/Models}"
TAG="${MAMBANEST_RELEASE_TAG:-weights-v2}"
REPO="${MAMBANEST_REPO:-Fchaubard/mambanest-pi}"
BASE_URL="https://github.com/$REPO/releases/download/$TAG"
FETCH_ALL=0
if [ "${1:-}" = "--all" ]; then
  FETCH_ALL=1
fi

mkdir -p "$OUT_DIR"

CORE_FILES=(
  "pack_manifest.json"
  "o200k_base.tiktoken"
  "combiner_gate.mbn"
  "router_aux.mbn"
  "router_body.mbn"
  "head_81m.mbn"
  "seed_800m_body.mbn"
  "seed_800m_head.mbn"
  "exp_pi81m-v2r11-human-chat-math.mbn"
  "exp_pi81m-v2r11-liveweb-grounding.mbn"
  "exp_pi81m-v2r11-memgpt-persona-recall.mbn"
  "exp_pi81m-v2r11-python-algorithms.mbn"
  "exp_pi81m-v2r11-workspace-refactor.mbn"
  "exp_pi81m-v6-tools-s00.mbn"
  "exp_pi81m-memgpt-prosecode.mbn"
  "exp_self1.mbn"
)

EXTRA_SEED_FILES=(
  "seed_400m_body.mbn"
  "seed_400m_head.mbn"
  "seed_80m_body.mbn"
  "seed_40m_body.mbn"
  "seed_40m_head.mbn"
  "seed_8m_body.mbn"
  "seed_8m_head.mbn"
)

FILES=("${CORE_FILES[@]}")
if [ "$FETCH_ALL" -eq 1 ]; then
  FILES+=("${EXTRA_SEED_FILES[@]}")
fi

echo "==> Fetching ${#FILES[@]} iOS Metal (.mbn) weight assets from $BASE_URL into $OUT_DIR ..."
idx=0
total="${#FILES[@]}"
for fn in "${FILES[@]}"; do
  idx=$((idx + 1))
  dest="$OUT_DIR/$fn"
  part="$dest.part"
  url="$BASE_URL/ios__$fn"
  if [ -s "$dest" ]; then
    echo "  [$idx/$total] $fn (already present)"
    continue
  fi
  echo "  [$idx/$total] Downloading $fn ..."
  curl -fL --retry 3 -C - -o "$part" "$url"
  mv "$part" "$dest"
done

echo "==> Done! iOS Metal model pack ready in $OUT_DIR."
