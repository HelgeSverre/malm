#!/usr/bin/env python3
"""Generate data-driven README SVG graphics from docs/benchmarks/benchmarks.json.

Zero external dependencies (Python 3 stdlib only). Run via `just visuals`:
  - assets/banner.svg             (Swiss Monolith README header)
  - assets/benchmarks.svg         (Obsidian Hairline benchmark comparison)
  - assets/memory-residency.svg   (32 GB unified memory & 60 s idle unpin)
  - assets/pipeline.svg           (End-to-end inference pipeline schematic)
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_PATH = REPO / "docs" / "benchmarks" / "benchmarks.json"
ASSETS_DIR = REPO / "assets"

SANS = "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Inter', 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Monaco, Consolas, monospace"

# Exact malm brand tokens from assets/banner.svg & assets/icon.svg
BG = "#08080A"
SURFACE = "#0E0E12"
BORDER = "#1C1C22"
BORDER_SUBTLE = "#15151A"
TEXT = "#F4F4F5"
TEXT_MUTED = "#A1A1AA"
TEXT_DIM = "#63636E"
BASELINE = "#3F3F46"
BASELINE_LIGHT = "#52525B"
TRACK = "#16161C"
EMBER_DEEP = "#AA1B17"
EMBER_RED = "#C82814"
EMBER_ORANGE = "#E85312"
EMBER_BRIGHT = "#F88716"
EMBER_GOLD = "#FBBF24"
EMBER_SPARK = "#FDE047"


def svg_wrap(w: int, h: int, body: str, label: str, defs: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{escape(label)}">\n'
        f"{defs}"
        f"{body}\n"
        f"</svg>\n"
    )


def ember_defs(prefix: str) -> str:
    return f"""  <defs>
    <linearGradient id="{prefix}-ember" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{EMBER_DEEP}"/>
      <stop offset="45%" stop-color="{EMBER_ORANGE}"/>
      <stop offset="85%" stop-color="{EMBER_BRIGHT}"/>
      <stop offset="100%" stop-color="{EMBER_GOLD}"/>
    </linearGradient>
    <linearGradient id="{prefix}-ember-soft" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{EMBER_DEEP}" stop-opacity="0.72"/>
      <stop offset="65%" stop-color="{EMBER_ORANGE}" stop-opacity="0.88"/>
      <stop offset="100%" stop-color="{EMBER_BRIGHT}" stop-opacity="0.95"/>
    </linearGradient>
    <linearGradient id="{prefix}-ember-v" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0%" stop-color="{EMBER_DEEP}"/>
      <stop offset="55%" stop-color="{EMBER_ORANGE}"/>
      <stop offset="100%" stop-color="{EMBER_GOLD}"/>
    </linearGradient>
    <radialGradient id="{prefix}-glow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="{EMBER_SPARK}" stop-opacity="0.95"/>
      <stop offset="45%" stop-color="{EMBER_BRIGHT}" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="{EMBER_ORANGE}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="{prefix}-top-rule" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{EMBER_DEEP}" stop-opacity="0"/>
      <stop offset="18%" stop-color="{EMBER_ORANGE}" stop-opacity="0.55"/>
      <stop offset="50%" stop-color="{EMBER_GOLD}" stop-opacity="0.85"/>
      <stop offset="82%" stop-color="{EMBER_ORANGE}" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="{EMBER_DEEP}" stop-opacity="0"/>
    </linearGradient>
  </defs>
"""


def build_banner(data: dict) -> str:
    W, H = 960, 204
    meta = data["meta"]
    bn = data["banner"]
    defs = f"""  <defs>
    <clipPath id="bn-clip">
      <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12"/>
    </clipPath>
    <linearGradient id="bn-filament" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{EMBER_DEEP}" stop-opacity="0"/>
      <stop offset="28%" stop-color="{EMBER_RED}" stop-opacity="0.75"/>
      <stop offset="72%" stop-color="{EMBER_ORANGE}" stop-opacity="0.95"/>
      <stop offset="94%" stop-color="{EMBER_GOLD}" stop-opacity="1"/>
      <stop offset="100%" stop-color="{EMBER_SPARK}" stop-opacity="1"/>
    </linearGradient>
    <radialGradient id="bn-spark" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="{EMBER_SPARK}" stop-opacity="0.95"/>
      <stop offset="40%" stop-color="{EMBER_BRIGHT}" stop-opacity="0.38"/>
      <stop offset="100%" stop-color="{EMBER_ORANGE}" stop-opacity="0"/>
    </radialGradient>
  </defs>
"""
    p: list[str] = []
    p.append(f'  <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12" fill="{BG}" stroke="{BORDER}"/>')
    p.append('  <g clip-path="url(#bn-clip)">')

    # Whisper-quiet 48 px architectural grid
    for gx in range(48, W, 48):
        p.append(f'    <line x1="{gx}" y1="0" x2="{gx}" y2="{H}" stroke="#FFFFFF" stroke-opacity="0.024" stroke-width="1"/>')
    for gy in range(48, H, 48):
        p.append(f'    <line x1="0" y1="{gy}" x2="{W}" y2="{gy}" stroke="#FFFFFF" stroke-opacity="0.024" stroke-width="1"/>')

    # Subtle registration crosshairs at top corners
    for cx in (28, W - 28):
        p.append(f'    <line x1="{cx - 4}" y1="26" x2="{cx + 4}" y2="26" stroke="#2E2E38" stroke-width="1"/>')
        p.append(f'    <line x1="{cx}" y1="22" x2="{cx}" y2="30" stroke="#2E2E38" stroke-width="1"/>')

    # Centered monumental wordmark
    p.append(f'    <text x="{W/2:.0f}" y="106" text-anchor="middle" fill="{TEXT}" font-family="{SANS}" font-size="68" font-weight="700" letter-spacing="-2.8">{escape(meta["brand"])}</text>')

    # Horizontal molten filament ending in a glowing spark tip
    fx1, fx2, fy = 260, 700, 130
    p.append(f'    <rect x="{fx1}" y="{fy - 1}" width="{fx2 - fx1}" height="2" rx="1" fill="url(#bn-filament)"/>')
    p.append(f'    <circle cx="{fx2}" cy="{fy}" r="11" fill="url(#bn-spark)"/>')
    p.append(f'    <circle cx="{fx2}" cy="{fy}" r="2.8" fill="{EMBER_SPARK}"/>')

    # Centered descriptor and corner technical marks
    p.append(f'    <text x="{W/2:.0f}" y="156" text-anchor="middle" fill="{TEXT_MUTED}" font-family="{SANS}" font-size="13">{escape(bn["subtitle"])}</text>')
    p.append(f'    <text x="28" y="184" fill="{TEXT_DIM}" font-family="{MONO}" font-size="9.5">{escape(bn["footer_left"])}</text>')
    p.append(f'    <text x="{W - 28}" y="184" text-anchor="end" fill="{TEXT_DIM}" font-family="{MONO}" font-size="9.5">{escape(bn["footer_right"])}</text>')
    p.append('  </g>')

    return svg_wrap(W, H, "\n".join(p), f'{meta["brand"]} — {bn["subtitle"]}', defs)


def build_benchmarks(data: dict) -> str:
    W, H = 960, 456
    meta = data["meta"]
    p: list[str] = []

    p.append(f'  <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12" fill="{BG}" stroke="{BORDER}"/>')
    p.append(f'  <rect x="1" y="1" width="{W-2}" height="1.5" fill="url(#mb-top-rule)"/>')

    # Header + inline hairline KPI strip
    p.append(f'  <text x="32" y="42" fill="{TEXT}" font-family="{SANS}" font-size="20" font-weight="700" letter-spacing="-0.4">{escape(meta["brand"])}</text>')
    p.append(f'  <text x="92" y="42" fill="{TEXT_DIM}" font-family="{MONO}" font-size="11.5">{escape(meta["version"])} · {escape(meta["model"])} ({escape(meta["quant"])})</text>')
    p.append(f'  <text x="32" y="61" fill="{TEXT_DIM}" font-family="{MONO}" font-size="10.5">{escape(meta["hardware"])} · {escape(meta["os"])} · {escape(meta["ctx"])}</text>')

    kx = 626
    for idx, kpi in enumerate(data["headlines"]):
        if idx > 0:
            p.append(f'  <line x1="{kx - 16}" y1="26" x2="{kx - 16}" y2="62" stroke="{BORDER}" stroke-width="1"/>')
        vcol = EMBER_GOLD if kpi["accent"] else TEXT
        p.append(f'  <text x="{kx}" y="44" fill="{vcol}" font-family="{MONO}" font-size="18" font-weight="700">{escape(kpi["value"])}</text>')
        p.append(f'  <text x="{kx}" y="60" fill="{TEXT_DIM}" font-family="{SANS}" font-size="10.5">{escape(kpi["label"])}</text>')
        kx += 110

    p.append(f'  <line x1="32" y1="80" x2="{W-32}" y2="80" stroke="{BORDER_SUBTLE}" stroke-width="1"/>')
    p.append(f'  <line x1="480" y1="98" x2="480" y2="412" stroke="{BORDER_SUBTLE}" stroke-width="1"/>')

    # Left column: Gorilla-6 Decode
    p.append(f'  <text x="32" y="110" fill="{TEXT}" font-family="{SANS}" font-size="12" font-weight="600" letter-spacing="0.4">GORILLA-6 DECODE</text>')
    p.append(f'  <text x="448" y="110" text-anchor="end" fill="{TEXT_DIM}" font-family="{MONO}" font-size="10.5">tok/s · 6-prompt mean</text>')

    max_dec = max(r["value"] for r in data["gorilla_decode"]) * 1.08
    bar_x, bar_w = 32, 316
    y = 136
    for row in data["gorilla_decode"]:
        bw = (row["value"] / max_dec) * bar_w
        is_p, is_m = row["primary"], row["malm"]
        lcol = TEXT if is_p else (TEXT_MUTED if is_m else TEXT_DIM)
        vcol = EMBER_GOLD if is_p else (TEXT if is_m else TEXT_DIM)
        p.append(f'  <text x="{bar_x}" y="{y}" fill="{lcol}" font-family="{SANS}" font-size="12" font-weight="{600 if is_p else 400}">{escape(row["name"])} <tspan fill="{TEXT_DIM}" font-size="10.5">· {escape(row["sub"])}</tspan></text>')
        p.append(f'  <text x="404" y="{y + 15}" text-anchor="end" fill="{vcol}" font-family="{MONO}" font-size="12.5" font-weight="{700 if is_p else 500}">{row["value"]:.1f}</text>')
        p.append(f'  <text x="448" y="{y + 15}" text-anchor="end" fill="{EMBER_BRIGHT if is_p else TEXT_DIM}" font-family="{MONO}" font-size="10.5">{escape(row["mult"])}</text>')
        by = y + 8
        p.append(f'  <rect x="{bar_x}" y="{by}" width="{bar_w}" height="6" rx="3" fill="{TRACK}"/>')
        fill = "url(#mb-ember)" if is_p else ("url(#mb-ember-soft)" if is_m else BASELINE)
        p.append(f'  <rect x="{bar_x}" y="{by}" width="{bw:.1f}" height="6" rx="3" fill="{fill}"/>')
        if is_p:
            tip = bar_x + bw
            p.append(f'  <circle cx="{tip:.1f}" cy="{by + 3}" r="9" fill="url(#mb-glow)"/>')
            p.append(f'  <circle cx="{tip:.1f}" cy="{by + 3}" r="3" fill="{EMBER_SPARK}"/>')
        y += 52

    # Right column top: Cold Prompt Prefill
    rx, rbw = 512, 304
    p.append(f'  <text x="{rx}" y="110" fill="{TEXT}" font-family="{SANS}" font-size="12" font-weight="600" letter-spacing="0.4">COLD PROMPT PREFILL</text>')
    p.append(f'  <text x="{W-32}" y="110" text-anchor="end" fill="{TEXT_DIM}" font-family="{MONO}" font-size="10.5">tok/s · B=1024</text>')

    max_pre = max(r["value"] for r in data["cold_prefill"]) * 1.09
    py = 134
    for row in data["cold_prefill"]:
        bw = (row["value"] / max_pre) * rbw
        is_p, is_m = row["primary"], row["malm"]
        lcol = TEXT if is_p else (TEXT_MUTED if is_m else TEXT_DIM)
        vcol = EMBER_GOLD if is_p else (TEXT if is_m else TEXT_DIM)
        p.append(f'  <text x="{rx}" y="{py}" fill="{lcol}" font-family="{SANS}" font-size="11.5" font-weight="{600 if is_p else 400}">{escape(row["name"])} <tspan fill="{TEXT_DIM}" font-size="10">· {escape(row["sub"])}</tspan></text>')
        p.append(f'  <text x="884" y="{py + 14}" text-anchor="end" fill="{vcol}" font-family="{MONO}" font-size="12" font-weight="{700 if is_p else 500}">{row["value"]:,}</text>')
        p.append(f'  <text x="{W-32}" y="{py + 14}" text-anchor="end" fill="{EMBER_BRIGHT if is_p else TEXT_DIM}" font-family="{MONO}" font-size="10.5">{escape(row["mult"])}</text>')
        by = py + 7
        p.append(f'  <rect x="{rx}" y="{by}" width="{rbw}" height="5" rx="2.5" fill="{TRACK}"/>')
        fill = "url(#mb-ember)" if is_p else ("url(#mb-ember-soft)" if is_m else BASELINE)
        p.append(f'  <rect x="{rx}" y="{by}" width="{bw:.1f}" height="5" rx="2.5" fill="{fill}"/>')
        if is_p:
            tip = rx + bw
            p.append(f'  <circle cx="{tip:.1f}" cy="{by + 2.5}" r="8" fill="url(#mb-glow)"/>')
            p.append(f'  <circle cx="{tip:.1f}" cy="{by + 2.5}" r="2.6" fill="{EMBER_SPARK}"/>')
        py += 40

    # Right column bottom: Per-Prompt Decode
    p.append(f'  <line x1="{rx}" y1="298" x2="{W-32}" y2="298" stroke="{BORDER_SUBTLE}" stroke-width="1"/>')
    p.append(f'  <text x="{rx}" y="318" fill="{TEXT}" font-family="{SANS}" font-size="11.5" font-weight="600" letter-spacing="0.4">PER-PROMPT DECODE</text>')
    p.append(f'  <circle cx="806" cy="314" r="3" fill="{EMBER_BRIGHT}"/>')
    p.append(f'  <text x="814" y="318" fill="{TEXT_MUTED}" font-family="{SANS}" font-size="10">Malm</text>')
    p.append(f'  <circle cx="860" cy="314" r="3" fill="{BASELINE_LIGHT}"/>')
    p.append(f'  <text x="868" y="318" fill="{TEXT_DIM}" font-family="{SANS}" font-size="10">llama.cpp</text>')

    base_y, max_h = 394, 56.0
    max_p = max(pr["malm"] for pr in data["per_prompt"]) * 1.08
    col_step = 70
    for idx, pr in enumerate(data["per_prompt"]):
        cx = rx + 26 + idx * col_step
        hm = (pr["malm"] / max_p) * max_h
        hl = (pr["llama"] / max_p) * max_h
        p.append(f'  <rect x="{cx - 9}" y="{base_y - hm:.1f}" width="8" height="{hm:.1f}" rx="3" fill="url(#mb-ember-v)"/>')
        p.append(f'  <rect x="{cx + 2}" y="{base_y - hl:.1f}" width="6" height="{hl:.1f}" rx="2.5" fill="{BASELINE}"/>')
        p.append(f'  <text x="{cx - 5}" y="{base_y - hm - 6:.1f}" text-anchor="middle" fill="{EMBER_GOLD if idx < 2 else TEXT_MUTED}" font-family="{MONO}" font-size="9.5" font-weight="600">{round(pr["malm"])}</text>')
        p.append(f'  <text x="{cx}" y="{base_y + 15}" text-anchor="middle" fill="{TEXT_DIM}" font-family="{MONO}" font-size="10">{escape(pr["name"])}</text>')

    # Footer
    p.append(f'  <line x1="32" y1="424" x2="{W-32}" y2="424" stroke="{BORDER_SUBTLE}" stroke-width="1"/>')
    p.append(f'  <text x="32" y="443" fill="{TEXT_DIM}" font-family="{MONO}" font-size="10">Same Mac &amp; GGUF shards · temp=0 · {data["memory"]["active_total_mib"]:,} MiB active / 0 MiB wired idle · {meta["kernels"]} Metal 3.1 kernels</text>')
    p.append(f'  <text x="{W-32}" y="443" text-anchor="end" fill="{TEXT_DIM}" font-family="{MONO}" font-size="10">{escape(meta["source_doc"])}</text>')

    return svg_wrap(W, H, "\n".join(p), f'Malm {meta["version"]} Benchmarks — Apple M2 Max 32 GB', ember_defs("mb"))


def build_memory_residency(data: dict) -> str:
    W, H = 960, 214
    m = data["memory"]
    p: list[str] = []
    p.append(f'  <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12" fill="{BG}" stroke="{BORDER}"/>')
    p.append(f'  <rect x="1" y="1" width="{W-2}" height="1.2" fill="url(#im-top-rule)"/>')

    p.append(f'  <text x="28" y="34" fill="{TEXT}" font-family="{SANS}" font-size="12.5" font-weight="600" letter-spacing="0.4">32 GB UNIFIED MEMORY · DYNAMIC RESIDENCY</text>')
    p.append(f'  <text x="{W-28}" y="34" text-anchor="end" fill="{TEXT_DIM}" font-family="{MONO}" font-size="10.5">stock macOS wired cap: {m["wired_cap_mib"]:,} MiB ({m["wired_cap_gib"]:.2f} GiB) · 0 WindowServer OOMs</text>')

    bar_x, bar_w = 136, 650
    max_mib = 24576.0
    cap_x = bar_x + (m["wired_cap_mib"] / max_mib) * bar_w

    p.append(f'  <line x1="{cap_x:.1f}" y1="50" x2="{cap_x:.1f}" y2="152" stroke="{EMBER_RED}" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.85"/>')
    p.append(f'  <text x="{cap_x + 6:.1f}" y="60" fill="{EMBER_BRIGHT}" font-family="{MONO}" font-size="9.5">{m["wired_cap_mib"]:,} MiB cap</text>')

    # Row 1: Active
    y1 = 70
    p.append(f'  <text x="28" y="{y1 + 13}" fill="{TEXT}" font-family="{SANS}" font-size="12" font-weight="600">Active</text>')
    p.append(f'  <text x="28" y="{y1 + 27}" fill="{TEXT_DIM}" font-family="{MONO}" font-size="9.5">4K → 64K ctx</text>')
    p.append(f'  <rect x="{bar_x}" y="{y1}" width="{bar_w}" height="24" rx="5" fill="{TRACK}"/>')

    cx = float(bar_x)
    for idx, seg in enumerate(m["segments"]):
        sw = max(4.5, (seg["mib"] / max_mib) * bar_w)
        rad = 5 if idx == 0 else 2
        p.append(f'  <rect x="{cx:.1f}" y="{y1}" width="{sw - 1.2:.1f}" height="24" rx="{rad}" fill="{seg["color"]}"/>')
        cx += sw
    p.append(f'  <text x="{W - 28}" y="{y1 + 12}" text-anchor="end" fill="{EMBER_GOLD}" font-family="{MONO}" font-size="12.5" font-weight="700">{m["active_total_mib"]:,} MiB</text>')
    p.append(f'  <text x="{W - 28}" y="{y1 + 26}" text-anchor="end" fill="{TEXT_DIM}" font-family="{MONO}" font-size="9.5">{m["headroom_mib"]:,} MiB headroom</text>')

    # Row 2: Idle
    y2 = 118
    p.append(f'  <text x="28" y="{y2 + 13}" fill="{TEXT_MUTED}" font-family="{SANS}" font-size="12" font-weight="600">Idle ({m["idle_unpin_sec"]} s)</text>')
    p.append(f'  <text x="28" y="{y2 + 27}" fill="{TEXT_DIM}" font-family="{MONO}" font-size="9.5">unpinned</text>')
    p.append(f'  <rect x="{bar_x}" y="{y2}" width="{bar_w}" height="24" rx="5" fill="{TRACK}" stroke="{BORDER_SUBTLE}"/>')
    p.append(f'  <rect x="{bar_x + 2}" y="{y2 + 2}" width="6" height="20" rx="3" fill="{EMBER_GOLD}" opacity="0.65"/>')
    p.append(f'  <text x="{bar_x + 18}" y="{y2 + 16}" fill="{TEXT_MUTED}" font-family="{MONO}" font-size="10.5">{m["idle_wired_mib"]} MiB wired GPU RAM · ~{m["freed_gib"]} GiB released to macOS · {escape(m["wake_ms"])} ms warm wake</text>')
    p.append(f'  <text x="{W - 28}" y="{y2 + 12}" text-anchor="end" fill="{TEXT}" font-family="{MONO}" font-size="12.5" font-weight="700">{m["idle_wired_mib"]} MiB</text>')
    p.append(f'  <text x="{W - 28}" y="{y2 + 26}" text-anchor="end" fill="{TEXT_DIM}" font-family="{MONO}" font-size="9.5">wired</text>')

    # Legend
    p.append(f'  <line x1="28" y1="168" x2="{W - 28}" y2="168" stroke="{BORDER_SUBTLE}" stroke-width="1"/>')
    lx = 28.0
    for seg in m["segments"]:
        p.append(f'  <rect x="{lx:.1f}" y="182" width="8" height="8" rx="2" fill="{seg["color"]}"/>')
        label_txt = f'{seg["label"]} ({seg["mib"]:,} MiB)' if seg["mib"] < 1000 else f'{seg["label"]} ({seg["mib"]/1024:.2f} GiB)'
        p.append(f'  <text x="{lx + 13:.1f}" y="190" fill="{TEXT_DIM}" font-family="{MONO}" font-size="9.5">{escape(label_txt)}</text>')
        lx += len(label_txt) * 5.8 + 26

    return svg_wrap(W, H, "\n".join(p), "Malm 32 GB Memory Budget and 60 s Idle Unpin", ember_defs("im"))


def build_pipeline(data: dict) -> str:
    W, H = 960, 206
    pl = data["pipeline"]
    p: list[str] = []
    p.append(f'  <rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12" fill="{BG}" stroke="{BORDER}"/>')
    p.append(f'  <rect x="1" y="1" width="{W-2}" height="1.2" fill="url(#ip-top-rule)"/>')

    p.append(f'  <text x="28" y="34" fill="{TEXT}" font-family="{SANS}" font-size="12.5" font-weight="600" letter-spacing="0.4">INFERENCE PIPELINE · END-TO-END ARCHITECTURE</text>')
    p.append(f'  <text x="{W-28}" y="34" text-anchor="end" fill="{TEXT_DIM}" font-family="{MONO}" font-size="10.5">{escape(pl["subtitle"])}</text>')

    coords = [(28, 206), (264, 206), (500, 206), (736, 196)]
    ny, nh = 56, 114
    for idx, ((nx, nw), nd) in enumerate(zip(coords, pl["nodes"])):
        accent = nd["accent"]
        stroke = "#3F2117" if accent else BORDER
        p.append(f'  <rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="9" fill="{SURFACE}" stroke="{stroke}"/>')
        if accent:
            p.append(f'  <rect x="{nx + 12}" y="{ny}" width="{nw - 24}" height="1.5" fill="url(#ip-ember)"/>')
        p.append(f'  <text x="{nx + 14}" y="{ny + 22}" fill="{EMBER_BRIGHT if accent else TEXT_DIM}" font-family="{MONO}" font-size="9.5" font-weight="600">0{idx + 1}</text>')
        p.append(f'  <text x="{nx + 14}" y="{ny + 42}" fill="{TEXT}" font-family="{SANS}" font-size="12.5" font-weight="600">{escape(nd["title"])}</text>')
        p.append(f'  <text x="{nx + 14}" y="{ny + 60}" fill="{TEXT_DIM}" font-family="{SANS}" font-size="10.2">{escape(nd["sub"])}</text>')
        p.append(f'  <line x1="{nx + 14}" y1="{ny + 78}" x2="{nx + nw - 14}" y2="{ny + 78}" stroke="{BORDER_SUBTLE}"/>')
        p.append(f'  <text x="{nx + 14}" y="{ny + 98}" fill="{EMBER_GOLD if accent else TEXT_MUTED}" font-family="{MONO}" font-size="10">{escape(nd["stat"])}</text>')

        if idx < len(coords) - 1:
            ax1 = nx + nw + 3
            ax2 = coords[idx + 1][0] - 4
            ay = ny + nh / 2
            p.append(f'  <line x1="{ax1}" y1="{ay:.1f}" x2="{ax2 - 4}" y2="{ay:.1f}" stroke="{EMBER_ORANGE if idx >= 1 else BASELINE_LIGHT}" stroke-width="1.4"/>')
            p.append(f'  <polygon points="{ax2},{ay:.1f} {ax2-6},{ay-3.5:.1f} {ax2-6},{ay+3.5:.1f}" fill="{EMBER_BRIGHT if idx >= 1 else BASELINE_LIGHT}"/>')

    eng = pl["engram"]
    p.append(f'  <circle cx="34" cy="187" r="2.8" fill="{EMBER_BRIGHT}"/>')
    p.append(f'  <text x="44" y="191" fill="{TEXT_DIM}" font-family="{MONO}" font-size="9.8">Overlapped async with Layer 0: <tspan fill="{TEXT_MUTED}">{escape(eng["title"])}</tspan> · {escape(eng["sub"])} · <tspan fill="{EMBER_GOLD}">{escape(eng["stat"])}</tspan></text>')

    return svg_wrap(W, H, "\n".join(p), "Malm End-to-End Inference Pipeline", ember_defs("ip"))


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    outputs = {
        ASSETS_DIR / "banner.svg": build_banner(data),
        ASSETS_DIR / "benchmarks.svg": build_benchmarks(data),
        ASSETS_DIR / "memory-residency.svg": build_memory_residency(data),
        ASSETS_DIR / "pipeline.svg": build_pipeline(data),
    }
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path.relative_to(REPO)} ({len(content):,} B)")


if __name__ == "__main__":
    main()
