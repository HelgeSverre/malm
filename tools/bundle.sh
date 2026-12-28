#!/bin/zsh
# Assemble dist/Malm.app from the Swift Malm executable and the Blood malm engine binary.
#   tools/bundle.sh debug
#   tools/bundle.sh release [install]
set -euo pipefail
cd "${0:A:h}/.."

CONFIG="${1:-debug}"
ACTION="${2:-}"
APP="dist/Malm.app"
VERSION="${MALM_VERSION:-$(sed -n 's/^[[:space:]]*version:[[:space:]]*"\([^"]*\)".*/\1/p' package.blood | head -n 1)}"
[[ -n "$VERSION" ]] || { print -u2 "could not read version from package.blood"; exit 1; }
IDENTIFIER="no.helgesverre.malm"

if [[ "$CONFIG" == "release" ]]; then
  SWIFT_BIN="app/.build/release/Malm"
  ENGINE_BIN="target/malm-release"
else
  SWIFT_BIN="app/.build/debug/Malm"
  ENGINE_BIN="target/malm"
fi

[[ -x "$SWIFT_BIN" ]] || { print -u2 "missing $SWIFT_BIN"; exit 1; }
[[ -x "$ENGINE_BIN" ]] || { print -u2 "missing $ENGINE_BIN"; exit 1; }

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$SWIFT_BIN" "$APP/Contents/MacOS/Malm"
cp "$ENGINE_BIN" "$APP/Contents/MacOS/malm-engine"
if [[ -f "target/malm.metallib" ]]; then
  cp "target/malm.metallib" "$APP/Contents/Resources/malm.metallib"
fi
chmod +x "$APP/Contents/MacOS/Malm" "$APP/Contents/MacOS/malm-engine"
if [[ -f assets/AppIcon.icns ]]; then
  cp assets/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
fi

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>Malm</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>${IDENTIFIER}</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Malm</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>15.0</string>
  <key>LSUIElement</key>
  <false/>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || true
print "==> Bundled $APP ($CONFIG)"

if [[ "$ACTION" == "install" ]]; then
  mkdir -p "$HOME/Applications"
  rm -rf "$HOME/Applications/Malm.app"
  ditto "$APP" "$HOME/Applications/Malm.app"
  print "==> Installed $HOME/Applications/Malm.app"
fi
