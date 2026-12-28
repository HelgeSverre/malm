# Malm — M2 Max Qwen4-35B-A3B inference engine.
set shell := ["bash", "-euo", "pipefail", "-c"]
set positional-arguments

export MALM_ROOT := justfile_directory()

[private]
default:
    @just --list --unsorted

# ── build ─────────────────────────────────────────────────────────────

# Compile Metal 3 compute shaders to target/malm.metallib.
[group('build')]
@metal:
    mkdir -p target
    xcrun -sdk macosx metal -std=metal3.1 -O3 -c metal/kernels.metal -o target/kernels.air
    xcrun -sdk macosx metallib target/kernels.air -o target/malm.metallib

# Build the development Blood engine binary + Metal shader library.
[group('build')]
@build: metal
    blood build malm.main -o target/malm

# Build the M2-native optimized Blood engine binary (opt 3 + thin LTO).
[group('build')]
@release-build: metal
    BLOOD_CPU="${BLOOD_CPU:-native}" blood build malm.main --opt 3 --lto thin -o target/malm-release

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

# ── run ───────────────────────────────────────────────────────────────

# Run the Blood engine; extra args pass through.
[group('run')]
@run *args:
    blood run malm.main -- "$@"

# Start the local OpenAI-compatible HTTP server on 127.0.0.1:<port>.
[group('run')]
@serve port="7420": build
    ./target/malm serve --port "{{port}}"

# Launch the development Malm.app menubar & chat app.
[group('run')]
@dev: app-build
    open "$MALM_ROOT/dist/Malm.app"

# Inspect one or more GGUF files (metadata, quant breakdown, M2 Max slab plan).
[group('run')]
@inspect *paths: build
    ./target/malm inspect "$@"

# Raise macOS Metal wired memory cap (default 26 GiB for 32 GB M2 Max).
[group('run')]
wired-limit mb="26624":
    sudo sysctl iogpu.wired_limit_mb={{mb}}

# ── models ────────────────────────────────────────────────────────────

# Download Qwen4-35B-A3B split GGUF (backbone + engram) and MTP head into models/.
[group('models')]
fetch-model quant="UD-IQ4_XS":
    mkdir -p models/Qwen4-35B-A3B
    huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF \
      --include "{{quant}}/*.gguf" "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf" \
      --local-dir models/Qwen4-35B-A3B

# Download Qwen4-35B-A3B vision projector (mmproj-F16.gguf, 858 MiB) into models/.
[group('models')]
fetch-mmproj:
    mkdir -p models/Qwen4-35B-A3B
    huggingface-cli download unsloth/Qwen4-35B-A3B-GGUF \
      --include "mmproj-F16.gguf" \
      --local-dir models/Qwen4-35B-A3B

# Download Tencent Qwen4-35B-A3B-DSpine2-b8 drafter (BF16 safetensors) into models/.
[group('models')]
fetch-dspine2:
    mkdir -p models/Qwen4-35B-A3B-DSpine2
    huggingface-cli download tencent/Qwen4-35B-A3B-DSpine2-b8 \
      --include "config.json" "model.safetensors" \
      --local-dir models/Qwen4-35B-A3B-DSpine2

# Convert DSpine2-b8 BF16 safetensors to Q4_K/Q8_0/F32 Malm GGUF v3 and verify accuracy.
[group('models')]
convert-dspine2 quant="q4_k" min_mb="4.0":
    uv run --with numpy tools/convert_dspine2.py --self-test
    uv run --with numpy tools/convert_dspine2.py models/Qwen4-35B-A3B-DSpine2 \
      --quant "{{quant}}" --min-mb "{{min_mb}}"

# Download incoai Qwen4-35B-A3B-DFlash2 parallel block drafter (BF16 safetensors) into models/.
[group('models')]
fetch-dflash2:
    mkdir -p models/Qwen4-35B-A3B-DFlash2
    huggingface-cli download incoai/Qwen4-35B-A3B-DFlash2 \
      --include "config.json" "model.safetensors" \
      --local-dir models/Qwen4-35B-A3B-DFlash2

# Convert DFlash2 BF16 safetensors to compact 202 MiB Q4_K/Q8_0/F32 Malm GGUF v3.
[group('models')]
convert-dflash2:
    uv run --with numpy tools/convert_dflash2.py --self-test
    uv run --with numpy tools/convert_dflash2.py models/Qwen4-35B-A3B-DFlash2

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

# Compare Metal QSA paths with the per-head reference using synthetic weights.
[group('test')]
@test-qsa: metal
    xcrun clang -O3 -fobjc-arc -Imetal tests/qsa_test.m metal/engram.c metal/vision.m -framework Foundation -framework Metal -framework ImageIO -framework CoreGraphics -framework IOSurface -o target/test-qsa
    ./target/test-qsa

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

# ── release ───────────────────────────────────────────────────────────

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
