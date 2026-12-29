#!/bin/zsh
# Assemble dist/Malm.app from the Swift Malm executable and the Blood malm engine binary.
#   tools/bundle.sh debug [--version X.Y.Z]
#   tools/bundle.sh release [install] [--version X.Y.Z]
set -euo pipefail
cd "${0:A:h}/.."

CONFIG="debug"
ACTION=""
VERSION_OVERRIDE="${MALM_VERSION:-}"

while (( $# > 0 )); do
  case "$1" in
    debug|release) CONFIG="$1" ;;
    install) ACTION="install" ;;
    --version)
      shift
      [[ $# -gt 0 ]] || { print -u2 "error: --version requires a value"; exit 2; }
      VERSION_OVERRIDE="$1"
      ;;
    --version=*) VERSION_OVERRIDE="${1#*=}" ;;
    *)
      if [[ -z "$VERSION_OVERRIDE" ]]; then
        VERSION_OVERRIDE="$1"
      else
        print -u2 "Usage: tools/bundle.sh [debug|release] [install] [--version X.Y.Z]"
        exit 2
      fi
      ;;
  esac
  shift
done

APP="dist/Malm.app"
if [[ -n "$VERSION_OVERRIDE" ]]; then
  VERSION="${VERSION_OVERRIDE#v}"
elif [[ -f VERSION ]]; then
  VERSION="$(tr -d '[:space:]' < VERSION)"
else
  print -u2 "error: missing repo root VERSION file"
  exit 1
fi
[[ -n "$VERSION" ]] || { print -u2 "error: VERSION is empty"; exit 1; }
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
  <string>${VERSION}</string>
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
