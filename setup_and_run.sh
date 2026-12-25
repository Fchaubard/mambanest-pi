#!/usr/bin/env bash
# MambaNest pi Harness v2 - Self-Contained One-Step Setup & Launch Script (Apple Silicon Mac)
# Usage:
#   ./setup_and_run.sh                      # setup (first run ~3s) and open interactive pi harness in current directory
#   ./setup_and_run.sh -- -p "2 + 2"        # run a single prompt in print mode
set -euo pipefail

SOURCE_PATH="${BASH_SOURCE[0]}"
while [ -L "$SOURCE_PATH" ]; do
  LINK_DIR="$(cd -P "$(dirname "$SOURCE_PATH")" && pwd)"
  SOURCE_PATH="$(readlink "$SOURCE_PATH")"
  [[ "$SOURCE_PATH" != /* ]] && SOURCE_PATH="$LINK_DIR/$SOURCE_PATH"
done
HERE="$(cd -P "$(dirname "$SOURCE_PATH")" && pwd)"
CALLER_CWD="$PWD"
CALLER_CWD_PHYS="$(cd -P "$PWD" 2>/dev/null && pwd || echo "$PWD")"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "MambaNest error: this release requires a Mac with Apple Silicon (arm64)." >&2
  exit 1
fi

# Clear macOS Gatekeeper quarantine attributes on bundled binaries/wheels if downloaded via browser
if command -v xattr >/dev/null 2>&1; then
  xattr -cr "$HERE/bin" "$HERE/runtime" "$HERE/.pi-local" "$HERE/mambanest" 2>/dev/null || true
fi

chmod +x "$HERE/mambanest" "$HERE/bin/rg" "$HERE/bin/fd" "$HERE/runtime/bin/uv" "$HERE/runtime/node/bin/node" "$HERE/runtime/node/bin/npm" 2>/dev/null || true
if [ -e "$HERE/.pi-local/node_modules/.bin/pi" ]; then
  chmod +x "$HERE/.pi-local/node_modules/.bin/pi" 2>/dev/null || true
fi

BUNDLED_PY="$(find "$HERE/runtime/python" -name "python3.12" -type f 2>/dev/null | head -n 1 || true)"
if [ -n "$BUNDLED_PY" ]; then
  chmod +x "$BUNDLED_PY" 2>/dev/null || true
fi

# Strip any ambient cloud credentials so the launcher uses local ./weights (if bundled) or the public GitHub Release
unset WASABI_ACCESS_KEY WASABI_SECRET_KEY AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY SOMA_S3_BUCKET WASABI_BUCKET

# If running from a fresh git clone without bundled ./runtime or ./weights, delegate directly to ./mambanest
# (which creates .venv-chat from system Python 3.10-3.14, installs pi if needed, and fetches weights from GitHub Releases)
if [ -z "$BUNDLED_PY" ] || { [ ! -d "$HERE/weights/pi-wholenest-v10" ] && [ ! -d "$HERE/weights/pi-memgpt-4096" ]; }; then
  if [ -z "${MAMBANEST_CWD:-}" ]; then
    if [ "$CALLER_CWD_PHYS" = "$HERE" ]; then
      mkdir -p "$HERE/workspace"
      export MAMBANEST_CWD="$HERE/workspace"
    else
      export MAMBANEST_CWD="$CALLER_CWD"
    fi
  fi
  exec "$HERE/mambanest" pi --reroute turn "$@"
fi

VENV="$HERE/.venv-chat"
REQ="$HERE/soma_bptt/chat/requirements.txt"
REQ_SUM="$(shasum "$REQ" | cut -c1-16)"

if [ ! -x "$VENV/bin/python" ] || [ ! -f "$VENV/.ok" ] || [ "$(cat "$VENV/.ok" 2>/dev/null || true)" != "$REQ_SUM" ]; then
  echo "MambaNest: initializing local MLX Python environment in .venv-chat (offline, ~3 seconds)..."
  rm -rf "$VENV"
  if [ -n "$BUNDLED_PY" ] && [ -x "$HERE/runtime/bin/uv" ]; then
    "$HERE/runtime/bin/uv" venv -q --python "$BUNDLED_PY" "$VENV"
    if ! "$HERE/runtime/bin/uv" pip install -q --no-index --find-links "$HERE/runtime/wheels" --python "$VENV/bin/python" -r "$REQ"; then
      echo "MambaNest: falling back to online wheel install..."
      "$HERE/runtime/bin/uv" pip install -q --python "$VENV/bin/python" -r "$REQ"
    fi
  else
    echo "MambaNest error: bundled standalone Python 3.12 or uv missing under $HERE/runtime." >&2
    exit 1
  fi
  echo "$REQ_SUM" > "$VENV/.ok"
  echo "MambaNest: local MLX environment ready."
fi

# Strip any ambient cloud credentials so the bundle always runs 100% self-contained from ./weights
unset WASABI_ACCESS_KEY WASABI_SECRET_KEY AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY SOMA_S3_BUCKET WASABI_BUCKET

DEFAULT_BUNDLED_LIB="pi-memgpt-4096"
if [ -d "$HERE/weights/pi-wholenest-v10" ]; then
  DEFAULT_BUNDLED_LIB="pi-wholenest-v10"
fi
DEFAULT_BUNDLED_TSHIRT="$HERE/weights/tshirt_seeds_grpo_v7"
if [ -d "$HERE/weights/tshirt_seeds_grpo_v10" ]; then
  DEFAULT_BUNDLED_TSHIRT="$HERE/weights/tshirt_seeds_grpo_v10"
fi

export PATH="$VENV/bin:$HERE/bin:$HERE/runtime/node/bin:$HERE/runtime/bin:$PATH"
export TIKTOKEN_CACHE_DIR="$HERE/runtime/tiktoken_cache"
export MAMBANEST_VENV="$VENV"
export MAMBANEST_CACHE="$HERE/weights"
export MAMBANEST_SOURCE="$HERE/weights"
export MAMBANEST_PI_SOURCE="$HERE/weights"
export MAMBANEST_TSHIRT_SOURCE="${MAMBANEST_TSHIRT_SOURCE:-$DEFAULT_BUNDLED_TSHIRT}"
export MAMBANEST_LIB="${MAMBANEST_LIB:-$DEFAULT_BUNDLED_LIB}"
export MAMBANEST_OFFLINE="1"
export MAMBANEST_PI="$HERE/.pi-local/node_modules/.bin/pi"

# When launched directly inside the MambaNest bundle folder itself, run pi in a clean ./workspace subfolder
# so `ls` does not expose internal engine directories (`soma_bptt/`, `pi_harness/`, `weights/`, `runtime/`).
# Launching from any external project directory preserves that project directory as the working folder.
if [ -z "${MAMBANEST_CWD:-}" ]; then
  if [ "$CALLER_CWD_PHYS" = "$HERE" ]; then
    mkdir -p "$HERE/workspace"
    export MAMBANEST_CWD="$HERE/workspace"
  else
    export MAMBANEST_CWD="$CALLER_CWD"
  fi
fi

if [ "$MAMBANEST_LIB" = "pi-wholenest-v10" ]; then
  echo "MambaNest Prof Edition (Whole-Nest v10): starting pi harness (v10 GRPO T-shirt seeds + 768 post-trained 81M experts, 1M+ context, offline weights)..."
else
  echo "MambaNest Prof Edition: launching pi harness (800m v7 GRPO seed + all 10 T-shirt seeds + Full AA-Exact 81M expert bank, 1M+ context, offline weights)..."
fi
exec "$HERE/mambanest" pi "$@"
