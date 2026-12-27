#!/bin/zsh
# Sign dist/Malm.app with Liseth Solutions Developer ID, notarize, staple, and archive in dist/release/.
#   tools/release.sh                 sign, notarize, staple, validate, archive
#   tools/release.sh --no-notarize   sign and archive only
set -euo pipefail
cd "${0:A:h}/.."

IDENTIFIER=no.helgesverre.malm
TEAM=9Z2L5FBZS3
SOURCE=dist/Malm.app
OUT=dist/release
APP=$OUT/Malm.app

fail() { print -u2 "error: $*"; exit 1 }
value() { /usr/bin/plutil -extract "$1" raw -o - "$2" }

notarize=1
case "${1:-}" in
  "") ;;
  --no-notarize) notarize=0 ;;
  *) print -u2 "Usage: tools/release.sh [--no-notarize]"; exit 2 ;;
esac

[[ -d $SOURCE ]] || fail "$SOURCE is missing; run: just app-release-build"
[[ "$(value CFBundleIdentifier $SOURCE/Contents/Info.plist)" == $IDENTIFIER ]] || fail "$SOURCE is not $IDENTIFIER"
version=$(value CFBundleShortVersionString $SOURCE/Contents/Info.plist)
archs=$(lipo -archs $SOURCE/Contents/MacOS/Malm)
[[ $archs == *" "* ]] && archs=universal
zip=$OUT/Malm-v$version-$archs.zip

keychain=()
[[ -n "${APPLE_SIGNING_KEYCHAIN:-}" ]] && keychain=(--keychain "$APPLE_SIGNING_KEYCHAIN")

identity=${APPLE_APPLICATION_SIGNING_IDENTITY:-}
if [[ -z $identity ]]; then
  found=("${(@f)$(security find-identity -v -p codesigning ${APPLE_SIGNING_KEYCHAIN:-} \
    | sed -n 's/.*"\(Developer ID Application: .*\)"/\1/p' | sort -u)}")
  [[ ${#found} -eq 1 && -n ${found[1]} ]] \
    || fail "set APPLE_APPLICATION_SIGNING_IDENTITY (found ${#found} Developer ID Application identities)"
  identity=${found[1]}
fi

if (( notarize )); then
  profile=${APPLE_NOTARY_PROFILE:-}
  if [[ -z $profile && -f ~/.config/terminal/release.json ]]; then
    profile=$(value notaryProfile ~/.config/terminal/release.json 2>/dev/null || true)
  fi
  [[ -n $profile ]] || fail "no notary profile; set APPLE_NOTARY_PROFILE"
fi

rm -rf $OUT
mkdir -p $OUT
ditto $SOURCE $APP

print "==> Signing $version ($archs) as $identity"
codesign --force --timestamp --options runtime --sign "$identity" "${keychain[@]}" "$APP/Contents/MacOS/malm-engine"
codesign --force --timestamp --options runtime --sign "$identity" "${keychain[@]}" --identifier $IDENTIFIER "$APP"
codesign --verify --strict --deep --verbose=2 "$APP"
details=$(codesign --display --verbose=2 "$APP" 2>&1)
[[ $details == *"TeamIdentifier=$TEAM"* ]] || fail "signed by another team than $TEAM"
[[ $details == *"(runtime)"* ]] || fail "the hardened runtime is off"

if (( notarize )); then
  print "==> Notarizing with profile $profile"
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  ditto -c -k --keepParent "$APP" "$work/submit.zip"
  xcrun notarytool submit "$work/submit.zip" --keychain-profile "$profile" "${keychain[@]}" \
    --wait --timeout 30m --output-format json | tee $OUT/notarization.json
  print
  if [[ "$(value status $OUT/notarization.json)" != Accepted ]]; then
    xcrun notarytool log "$(value id $OUT/notarization.json)" --keychain-profile "$profile" "${keychain[@]}" >&2 || true
    fail "notarization was not accepted"
  fi
  xcrun stapler staple "$APP"
  xcrun stapler validate "$APP"
  spctl --assess --type execute --verbose=2 "$APP"
fi

ditto -c -k --keepParent "$APP" "$zip"
(cd $OUT && shasum -a 256 ${zip:t} > SHA256SUMS)
print "==> $zip"
cat $OUT/SHA256SUMS
