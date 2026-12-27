# Malm — M2 Max Qwen4-35B-A3B inference engine.
set shell := ["bash", "-euo", "pipefail", "-c"]
set positional-arguments

export MALM_ROOT := justfile_directory()

[private]
default:
    @just --list --unsorted

# ── build ─────────────────────────────────────────────────────────────

# Build the development binary.
[group('build')]
@build:
    mkdir -p target
    blood build malm.main -o target/malm

# Build the M2-native optimized binary (opt 3 + thin LTO).
[group('build')]
@release-build:
    mkdir -p target
    BLOOD_CPU=native blood build malm.main --opt 3 --lto thin -o target/malm-release

# Remove build artifacts.
[group('build')]
clean:
    rm -rf target dist .build app/.build

# ── run ───────────────────────────────────────────────────────────────

# Run the dev binary; extra args pass through.
[group('run')]
@run *args:
    blood run malm.main -- "$@"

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

# ── bench ─────────────────────────────────────────────────────────────

# Run Blood microbenchmarks; extra args pass through.
[group('bench')]
@bench *args:
    BLOOD_CPU=native blood bench "$@"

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
