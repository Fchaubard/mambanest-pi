#!/usr/bin/env bash
# Build, sign, install, and launch MambaNest 100% on-device on a plugged-in iPhone.
#
# Usage:
#   ./run_on_iphone.sh            # Fast install (uses OTA first-launch weight streaming, or bundled Models/ if present)
#   ./run_on_iphone.sh --bundle   # Pre-download & bundle the 1.43 GB core .mbn Metal pack inside MambaNest.app (100% offline boot)
#   TEAM_ID=XXXXXXXXXX ./run_on_iphone.sh   # Explicit Apple Developer Team ID override
set -euo pipefail

cd "$(dirname "$0")"
DERIVED="${MAMBANEST_IOS_DERIVED:-/tmp/mambanest_ios_derived}"
BUNDLE_WEIGHTS=0
for arg in "$@"; do
  case "$arg" in
    --bundle) BUNDLE_WEIGHTS=1 ;;
  esac
done

if [[ "$BUNDLE_WEIGHTS" -eq 1 ]]; then
  LOCAL_DEV_MODELS="/Users/francoischaubard/Downloads/MambaNest-iOS/MambaNestApp/Resources/Models"
  if [[ -f "$LOCAL_DEV_MODELS/pack_manifest.json" && ! -f "MambaNestApp/Resources/Models/pack_manifest.json" ]]; then
    echo "==> Linking local .mbn Metal model pack into MambaNestApp/Resources/Models/ ..."
    mkdir -p MambaNestApp/Resources/Models
    cp -c "$LOCAL_DEV_MODELS"/* MambaNestApp/Resources/Models/ 2>/dev/null || cp "$LOCAL_DEV_MODELS"/* MambaNestApp/Resources/Models/
  else
    ./scripts/fetch_ios_models.sh
  fi
fi

# Auto-detect the local developer's Apple Team ID from Keychain so external repo users don't have to edit project.pbxproj
DEFAULT_TEAM="769V8J28TB"
DETECTED_TEAM="$(security find-certificate -c "Apple Development" -p 2>/dev/null \
  | sed -n '/-----BEGIN CERTIFICATE-----/,/-----END CERTIFICATE-----/p' \
  | openssl x509 -noout -subject -nameopt RFC2253 2>/dev/null \
  | sed -n 's/.*OU=\([A-Z0-9]\{10\}\).*/\1/p' | head -n 1 || true)"
TEAM_ID="${TEAM_ID:-${DETECTED_TEAM:-$DEFAULT_TEAM}}"

if [[ "$TEAM_ID" == "$DEFAULT_TEAM" ]]; then
  BUNDLE_ID="${BUNDLE_ID:-com.francoischaubard.mambanest}"
else
  TEAM_LOWER="$(echo "$TEAM_ID" | tr '[:upper:]' '[:lower:]')"
  BUNDLE_ID="${BUNDLE_ID:-com.mambanest.app.${TEAM_LOWER}}"
fi

echo "==> Signing Team: ${TEAM_ID} | Bundle ID: ${BUNDLE_ID}"
echo "==> Detecting connected physical iPhone..."
DEVICE_ID="$(xcrun devicectl list devices 2>/dev/null | awk '!/unavailable/ && /iPhone/ {for(i=1;i<=NF;i++) if ($i ~ /^[0-9A-F-]{36}$/) {print $i; exit}}')"

if [[ -z "${DEVICE_ID}" ]]; then
  echo ""
  echo "No active/unlocked physical iPhone detected on the USB data bus yet."
  echo "Checklist:"
  echo "  1. Unlock your iPhone screen while plugged in (iOS disables USB data when locked)."
  echo "  2. Click 'Allow' on your Mac if macOS asks 'Allow accessory to connect?', and tap 'Trust' on iPhone."
  echo "  3. Make sure your USB-C cable carries data (not a power-only charging cable)."
  echo "  4. Enable Developer Mode on iPhone if not already on: Settings -> Privacy & Security -> Developer Mode."
  echo "  5. Re-run: ./run_on_iphone.sh"
  exit 1
fi

echo "==> Found connected iPhone: ${DEVICE_ID}"
echo "==> Building Release On-Device MambaNest.app (Apple Metal)..."
XCODE_ARGS=(
  -project MambaNest.xcodeproj
  -scheme MambaNest
  -configuration Release
  -destination 'generic/platform=iOS'
  -derivedDataPath "${DERIVED}"
  "DEVELOPMENT_TEAM=${TEAM_ID}"
  "PRODUCT_BUNDLE_IDENTIFIER=${BUNDLE_ID}"
)

xcodebuild "${XCODE_ARGS[@]}" build || xcodebuild "${XCODE_ARGS[@]}" -allowProvisioningUpdates build

APP_PATH="${DERIVED}/Build/Products/Release-iphoneos/MambaNest.app"
echo "==> Installing ${APP_PATH} onto iPhone (${DEVICE_ID})..."
xcrun devicectl device install app --device "${DEVICE_ID}" "${APP_PATH}"

echo "==> Launching MambaNest (${BUNDLE_ID}) on iPhone..."
xcrun devicectl device process launch --device "${DEVICE_ID}" "${BUNDLE_ID}"

echo "==> Done! MambaNest is running 100% on-device on your iPhone."
