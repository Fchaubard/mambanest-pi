#!/usr/bin/env bash
# Publish the staged weights as a GitHub release:   scripts/publish_release.sh <tag> [staging folder]
#
#   scripts/publish_release.sh weights-v1
#
# What it does:
#   1. checks every file of the staging folder against SHA256SUMS, and that every name is a plain flat name;
#   2. creates the release <tag> as a draft when it does not exist (gh release create --draft): nobody can download
#      from a draft, so a half-uploaded release is never seen;
#   3. uploads every asset, one at a time. An asset that is already there with the same size is skipped, so the script
#      can be stopped and run again. An asset with another size (a broken upload) is replaced. manifest.json goes last;
#   4. lists the release again and checks every name and size;
#   5. publishes the draft (gh release edit --draft=false). From then on the download addresses work.
#
# Needs the GitHub CLI (gh), logged in with write access to the repository. The repository is MAMBANEST_REPO
# (default Fchaubard/mambanest-pi). The tag must match WEIGHTS in mambanest_pi/__init__.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${1:-}"
DIR="${2:-$HERE/../release_staging}"
REPO="${MAMBANEST_REPO:-Fchaubard/mambanest-pi}"
TRIES="${MAMBANEST_UPLOAD_TRIES:-4}"
if [ -z "$TAG" ]; then
  echo "usage: scripts/publish_release.sh <tag> [staging folder]" >&2; exit 2
fi
command -v gh >/dev/null 2>&1 || { echo "publish: the GitHub CLI (gh) is not installed: brew install gh" >&2; exit 1; }
[ -f "$DIR/manifest.json" ] && [ -f "$DIR/SHA256SUMS" ] || { echo "publish: $DIR has no manifest.json and SHA256SUMS. Run scripts/make_release.py first." >&2; exit 1; }
WANT="$(sed -n 's/^WEIGHTS = "\([^"]*\)".*/\1/p' "$HERE/../mambanest_pi/__init__.py")"
if [ "$TAG" != "$WANT" ] && [ -z "${MAMBANEST_ANY_TAG:-}" ]; then
  echo "publish: the code downloads the release \"$WANT\", not \"$TAG\". Change WEIGHTS in mambanest_pi/__init__.py first, or set MAMBANEST_ANY_TAG=1." >&2; exit 1
fi

cd "$DIR"
echo "publish: checking $(wc -l < SHA256SUMS | tr -d ' ') files against SHA256SUMS"
shasum -a 256 -c SHA256SUMS --quiet || { echo "publish: a file does not match its checksum. Nothing was uploaded." >&2; exit 1; }
FILES=()
while read -r _sum name; do
  case "$name" in
    *[!A-Za-z0-9._-]*|"") echo "publish: \"$name\" is not a plain asset name (letters, digits, . _ -)." >&2; exit 1 ;;
  esac
  [ "$name" != "manifest.json" ] && FILES+=("$name")
done < SHA256SUMS
FILES+=("SHA256SUMS" "manifest.json")                     # the manifest last

if ! gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  echo "publish: creating the draft release $TAG in $REPO"
  gh release create "$TAG" --repo "$REPO" --draft --title "MambaNest weights ($TAG)" \
    --notes "Weights for mambanest-pi: the seed body, the output layer, the router and the experts. The ./mambanest launcher downloads what it needs from here and checks every file against manifest.json. License: Apache 2.0."
fi

size_of() { stat -f %z "$1" 2>/dev/null || stat -c %s "$1"; }
listing() { gh release view "$TAG" --repo "$REPO" --json assets --jq '.assets[] | "\(.name)\t\(.size)\t\(.state)"'; }
HAVE="$(listing)"
n=0; up=0; skip=0; total=${#FILES[@]}
for name in "${FILES[@]}"; do
  n=$((n + 1))
  size="$(size_of "$name")"
  if printf '%s\n' "$HAVE" | grep -q -x -F "$name"$'\t'"$size"$'\t'"uploaded"; then
    skip=$((skip + 1)); continue
  fi
  try=1
  until gh release upload "$TAG" "$name" --repo "$REPO" --clobber >/dev/null; do
    if [ "$try" -ge "$TRIES" ]; then
      echo "publish: uploading $name failed $try times. Run the script again: it continues here ($((n - 1)) of $total done)." >&2; exit 1
    fi
    try=$((try + 1)); sleep $((try * 5))
  done
  up=$((up + 1))
  echo "publish: $n of $total  $name  ($((size / 1000000)) MB)"
done

HAVE="$(listing)"
bad=0
for name in "${FILES[@]}"; do
  printf '%s\n' "$HAVE" | grep -q -x -F "$name"$'\t'"$(size_of "$name")"$'\t'"uploaded" || { echo "publish: $name is not on the release with the right size" >&2; bad=$((bad + 1)); }
done
[ "$bad" -eq 0 ] || { echo "publish: $bad assets are wrong. Run the script again." >&2; exit 1; }
if [ "$(gh release view "$TAG" --repo "$REPO" --json isDraft --jq .isDraft)" = "true" ]; then
  gh release edit "$TAG" --repo "$REPO" --draft=false >/dev/null
  echo "publish: the release is now public"
fi
echo "publish: done. $up uploaded, $skip already there, $total assets in https://github.com/$REPO/releases/tag/$TAG"
echo "publish: check a download:  curl -sL https://github.com/$REPO/releases/download/$TAG/manifest.json | shasum -a 256   (compare with SHA256SUMS)"
