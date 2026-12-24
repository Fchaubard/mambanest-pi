#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
DERIVED="/tmp/mambanest_ios_derived"

echo "==> Detecting connected physical iPhone..."
DEVICE_ID="$(xcrun devicectl list devices 2>/dev/null | awk '!/unavailable/ && /iPhone/ {for(i=1;i<=NF;i++) if ($i ~ /^[0-9A-F-]{36}$/) {print $i; exit}}')"

if [[ -z "${DEVICE_ID}" ]]; then
  echo ""
  echo "No unlocked physical iPhone detected over USB/Wi-Fi yet."
  echo "1. Plug in your iPhone via USB-C and unlock the screen (tap 'Trust' if prompted)."
  echo "2. Re-run: ./run_on_iphone.sh"
  echo "   (Or open MambaNest.xcodeproj in Xcode, select your iPhone at the top, and press Cmd+R.)"
  exit 1
fi

echo "==> Found connected iPhone: ${DEVICE_ID}"
echo "==> Building Release On-Device MambaNest.app (Metal + 2.4 GB quantized model pack)..."
xcodebuild \
  -project MambaNest.xcodeproj \
  -scheme MambaNest \
  -configuration Release \
  -destination 'generic/platform=iOS' \
  -derivedDataPath "${DERIVED}" \
  build || xcodebuild \
  -project MambaNest.xcodeproj \
  -scheme MambaNest \
  -configuration Release \
  -destination 'generic/platform=iOS' \
  -derivedDataPath "${DERIVED}" \
  -allowProvisioningUpdates \
  build

APP_PATH="${DERIVED}/Build/Products/Release-iphoneos/MambaNest.app"
echo "==> Installing ${APP_PATH} onto iPhone (${DEVICE_ID})..."
xcrun devicectl device install app --device "${DEVICE_ID}" "${APP_PATH}"

echo "==> Launching MambaNest on iPhone..."
xcrun devicectl device process launch --device "${DEVICE_ID}" com.francoischaubard.mambanest

echo "==> Done! MambaNest is running 100% on-device on your iPhone."
