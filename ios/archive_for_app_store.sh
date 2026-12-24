#!/usr/bin/env bash
# Build & sign an App Store Connect / TestFlight `.xcarchive` (OTA weights mode so the App Store binary is ~3 MB
# and downloads the 1.43 GB `.mbn` Metal weights from GitHub Release `weights-v2` on first launch),
# then either open Xcode Organizer or upload directly if `--upload` is passed.
set -euo pipefail

cd "$(dirname "$0")"
ARCHIVE_PATH="${MAMBANEST_ARCHIVE_PATH:-$HOME/Downloads/MambaNest.xcarchive}"
EXPORT_DIR="/tmp/mambanest_appstore_upload"

echo "==> Archiving MambaNest for App Store Connect (com.francoischaubard.mambanest, Team 769V8J28TB)..."
rm -rf "$ARCHIVE_PATH"
xcodebuild \
  -project MambaNest.xcodeproj \
  -scheme MambaNest \
  -configuration Release \
  -destination 'generic/platform=iOS' \
  -archivePath "$ARCHIVE_PATH" \
  DEVELOPMENT_TEAM=769V8J28TB \
  PRODUCT_BUNDLE_IDENTIFIER=com.francoischaubard.mambanest \
  -allowProvisioningUpdates \
  archive

echo "==> Archive succeeded: $ARCHIVE_PATH"

if [[ "${1:-}" == "--upload" ]]; then
  echo "==> Uploading archive directly to App Store Connect / TestFlight..."
  rm -rf "$EXPORT_DIR"
  xcodebuild \
    -exportArchive \
    -archivePath "$ARCHIVE_PATH" \
    -exportOptionsPlist ExportOptions-AppStore.plist \
    -exportPath "$EXPORT_DIR" \
    -allowProvisioningUpdates
  echo "==> Uploaded to App Store Connect! It will appear under TestFlight / App Store builds in ~2-5 minutes."
else
  echo "==> Opening $ARCHIVE_PATH in Xcode Organizer (click 'Distribute App' -> 'App Store Connect' -> 'Upload')..."
  echo "    (Or run: ./archive_for_app_store.sh --upload after creating the app record in App Store Connect!)"
  open "$ARCHIVE_PATH"
fi
