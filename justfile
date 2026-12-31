# Malm — M2 Max Qwen4-35B-A3B inference engine.
set shell := ["bash", "-euo", "pipefail", "-c"]
set positional-arguments

export MALM_ROOT := justfile_directory()

[private]
default:
    @just --list --unsorted

# ── models ────────────────────────────────────────────────────────────

# Download Qwen4-35B-A3B (2-shard GGUF with built-in blk.40 MTP), vision projector, and convert DFlash2 natively.
[group('models')]
fetch-model quant="UD-IQ4_XS" dir="models": release-build
    ./target/malm fetch --quant "{{quant}}" --dir "{{dir}}"

# ── install ───────────────────────────────────────────────────────────

# Install an optimized Malm.app to ~/Applications.
[group('install')]
@install: release-build
    swift build --package-path app -c release
    tools/bundle.sh release install

# Rebuild and replace ~/Applications/Malm.app.
[group('install')]
reinstall: install

# Remove ~/Applications/Malm.app.
[group('install')]
uninstall:
    rm -rf "$HOME/Applications/Malm.app"

# ── run ───────────────────────────────────────────────────────────────

# Start the local OpenAI-compatible HTTP server on 127.0.0.1:<port>.
[group('run')]
@serve port="7420": release-build
    ./target/malm serve --port "{{port}}"

# Launch the development Malm.app menubar & chat app.
[group('run')]
@dev: app-build
    open "$MALM_ROOT/dist/Malm.app"

# Run the Blood engine; extra args pass through.
[group('run')]
@run *args:
    blood run malm.main -- "$@"

# Inspect one or more GGUF files (metadata, quant breakdown, M2 Max slab plan).
[group('run')]
@inspect *paths: build
    ./target/debug/malm inspect "$@"

# Raise macOS Metal wired memory cap (default 26 GiB for 32 GB M2 Max).
[group('run')]
wired-limit mb="26624":
    sudo sysctl iogpu.wired_limit_mb={{mb}}

# ── build ─────────────────────────────────────────────────────────────

# Compile Metal 3 compute shaders to target/malm.metallib.
[group('build')]
@metal:
    mkdir -p target
    xcrun -sdk macosx metal -std=metal3.2 -O3 -c metal/kernels.metal -o target/kernels.air
    xcrun -sdk macosx metallib target/kernels.air -o target/malm.metallib

# Build the development Blood engine binary + Metal shader library.
[group('build')]
@build: metal
    mkdir -p target/debug
    blood build malm.main -o target/debug/malm

# Build the M2-native optimized Blood engine binary (opt 3 + thin LTO).
[group('build')]
@release-build: metal
    BLOOD_CPU="${BLOOD_CPU:-native}" blood build malm.main --opt 3 --lto thin -o target/malm

# Build the development Malm.app bundle (Swift menubar/chat + engine).
[group('build')]
@app-build: build
    swift build --package-path app
    tools/bundle.sh debug

# Build the optimized Malm.app bundle.
[group('build')]
@app-release-build: release-build
    swift build --package-path app -c release
    tools/bundle.sh release

# Remove build artifacts.
[group('build')]
clean:
    rm -rf target dist .build app/.build

# ── check ─────────────────────────────────────────────────────────────

# Typecheck, ownership-check, and lint.
[group('check')]
@check:
    blood check
    blood lint

# Run Blood soundness and style lints.
[group('check')]
@lint:
    blood lint

# ── test ──────────────────────────────────────────────────────────────

# Run the Blood test suite; extra args pass through (e.g. -k name).
[group('test')]
@test *args:
    blood test "$@"

# Run the native Malm.app Swift unit test suite.
[group('test')]
@app-test *args:
    swift test --package-path app "$@"

# Build the native white-box tests without requiring the Metal shader compiler.
[private]
@test-native-build:
    mkdir -p target
    xcrun clang -O3 -fobjc-arc -Imetal tests/qsa_test.m metal/engram.c metal/vision.m -framework Foundation -framework Metal -framework ImageIO -framework CoreGraphics -o target/test-qsa

# Run the native CPU regressions even on machines without a Metal GPU.
[group('test')]
@test-cpu: test-native-build
    ./target/test-qsa --cpu-only

# Compare Metal QSA paths with the per-head reference; fail if no GPU is available.
[group('test')]
@test-qsa: metal test-native-build
    ./target/test-qsa --require-gpu

# Verify selected regressions fail when the corresponding production behavior is broken.
[group('test')]
@test-mutations *args:
    uv run --no-project python tools/test_mutations.py "$@"

# ── bench ─────────────────────────────────────────────────────────────

# Run Blood microbenchmarks; extra args pass through.
[group('bench')]
@bench *args:
    BLOOD_CPU=native blood bench "$@"

# Compare attention GPU time against the 0492a78 metallib and split policy.
[group('bench')]
@bench-qsa baseline: metal
    xcrun clang -O3 -fobjc-arc -Imetal tools/bench-qsa.m -framework Foundation -framework Metal -o target/bench-qsa
    ./target/bench-qsa "$1" target/malm.metallib

# Profile an entry point with Blood's profiler.
[group('bench')]
@profile *args:
    blood profile malm.main "$@"

# Regenerate data-driven README SVGs from docs/benchmarks/benchmarks.json.
[group('bench')]
@visuals:
    python3 tools/generate_visuals.py

# ── release ───────────────────────────────────────────────────────────

# Bump Malm version across VERSION, package.blood, and server.blood.
[group('release')]
bump version:
    #!/usr/bin/env bash
    set -euo pipefail
    v="{{version}}"
    v="${v#v}"
    [[ "$v" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "error: expected SemVer X.Y.Z (got '$v')" >&2; exit 1; }
    printf '%s\n' "$v" > VERSION
    perl -pi -e "s/^(\s*version:\s*\")[^\"]+(\")/\${1}${v}\${2}/" package.blood
    perl -pi -e "s/^(pub const MALM_VERSION: str = \")[^\"]+(\")/\${1}${v}\${2}/" server.blood
    echo "Bumped Malm to $v (VERSION, package.blood, server.blood)"

# Check Developer ID signing identity and notary profile.
[group('release')]
@release-status:
    security find-identity -v -p codesigning | grep 'Developer ID Application' || echo 'no Developer ID Application identity'
    xcrun notarytool history --output-format json --keychain-profile "${APPLE_NOTARY_PROFILE:-$(plutil -extract notaryProfile raw -o - ~/.config/terminal/release.json)}" | head -c 200; echo

# Build and sign Malm.app with Developer ID without notarizing.
[group('release')]
@package: app-release-build
    tools/release.sh --no-notarize

# Build, sign, notarize, staple, and archive Malm.app.
[group('release')]
@release: app-release-build
    tools/release.sh
