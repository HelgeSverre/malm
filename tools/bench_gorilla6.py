#!/usr/bin/env python3
"""Reproducible Gorilla-6 + Long-Context + System Telemetry benchmark harness for Malm.

Captures BOTH server-reported (/v1/stats) and client-side SSE wall metrics alongside
macOS process physical footprint, RSS, SSD read bytes (proc_pid_rusage RUSAGE_INFO_V4),
Metal allocation, system swap/compressed RAM, and idle unpin/wake latency — zero sudo
and zero third-party Python dependencies required.

Examples:
  # Benchmark the default Homebrew Malm binary end-to-end (Gorilla-6 + 4K/18K/36K + idle unpin):
  python3 tools/bench_gorilla6.py --launch /opt/homebrew/bin/malm --rounds 2 --long --test-idle-unpin

  # Benchmark a local source build with --no-dflash (blk.40 MTP tree):
  python3 tools/bench_gorilla6.py --launch ./target/malm --rounds 2 --no-dflash

  # Benchmark an already-running Malm or llama-server:
  python3 tools/bench_gorilla6.py --url http://127.0.0.1:7420 --rounds 2
"""

import argparse
import ctypes
import json
import os
import platform
import random
import re
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Exact Gorilla-6 short-decode prompts used across Malm benchmark reports.
GORILLA_SHORT_PROMPTS = [
    (
        "prose",
        "Write a 300-word explanation, for a new engineer, of why a write-ahead log lets a database recover from a crash.",
    ),
    (
        "code",
        "Write a Python function that parses an ISO 8601 duration such as P3DT4H5M6S into total seconds. Include type hints, a docstring and five doctest examples. Reply with the code only.",
    ),
    (
        "json",
        "Return a JSON array of 12 objects, each a fictional bookstore order with the keys id (integer), customer (string), items (array of objects with title, quantity and unit_price), currency and status. Reply with the JSON only.",
    ),
    (
        "edit",
        "Rewrite this function so that it streams the file line by line instead of reading it whole, keeps its behaviour otherwise, and adds error handling for a missing file. Reply with the full new function only.\n\n"
        "def count_levels(path):\n"
        "    data = open(path).read()\n"
        "    counts = {}\n"
        "    for line in data.split('\\n'):\n"
        "        if not line.strip():\n"
        "            continue\n"
        "        level = line.split(' ', 2)[1]\n"
        "        counts[level] = counts.get(level, 0) + 1\n"
        "    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))",
    ),
    (
        "math",
        "A tank holds 1,200 litres. Pipe A fills it in 40 minutes, pipe B in 60 minutes, and a drain empties it in 90 minutes. Starting empty with all three open, how long until it is full? Show each step, then give the answer in minutes and seconds.",
    ),
    (
        "sql",
        "Given tables customers(id, name, country), orders(id, customer_id, ordered_at, total) and order_items(order_id, product_id, quantity, price), write a PostgreSQL query that returns, for each country, the three customers with the highest total spend in 2025, with their rank and their share of the country's spend. Explain the query briefly after it.",
    ),
]

LONG_TIERS = [
    ("4K", 14500, "ORION-7392-DELTA"),
    ("18K", 66000, "VEGA-4819-SIGMA"),
    ("36K", 132000, "LYRA-9051-OMEGA"),
]

# macOS RUSAGE_INFO_V4 exact offsets (verified via clang offsetof on Darwin arm64)
_RUSAGE_INFO_V4 = 4
_OFF_PAGEINS = 48
_OFF_WIRED_SIZE = 56
_OFF_RESIDENT_SIZE = 64
_OFF_PHYS_FOOTPRINT = 72
_OFF_DISKIO_BYTESREAD = 144
_OFF_DISKIO_BYTESWRITTEN = 152
_OFF_LIFETIME_MAX_PHYS = 240

_LIBSYSTEM = None
if sys.platform == "darwin":
    try:
        _LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        _LIBSYSTEM.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _LIBSYSTEM.proc_pid_rusage.restype = ctypes.c_int
    except Exception:
        _LIBSYSTEM = None


def proc_rusage(pid: int) -> dict:
    """Return exact macOS process memory & disk I/O counters without sudo."""
    if not pid or _LIBSYSTEM is None:
        return {}
    buf = ctypes.create_string_buffer(512)
    rc = _LIBSYSTEM.proc_pid_rusage(int(pid), _RUSAGE_INFO_V4, ctypes.byref(buf))
    if rc != 0:
        return {}
    raw = buf.raw
    u64 = lambda off: struct.unpack_from("<Q", raw, off)[0]
    mib = 1048576.0
    return {
        "rss_mib": round(u64(_OFF_RESIDENT_SIZE) / mib, 1),
        "phys_footprint_mib": round(u64(_OFF_PHYS_FOOTPRINT) / mib, 1),
        "lifetime_max_phys_footprint_mib": round(u64(_OFF_LIFETIME_MAX_PHYS) / mib, 1),
        "wired_mib": round(u64(_OFF_WIRED_SIZE) / mib, 1),
        "disk_read_bytes": u64(_OFF_DISKIO_BYTESREAD),
        "disk_read_mib": round(u64(_OFF_DISKIO_BYTESREAD) / mib, 2),
        "disk_write_bytes": u64(_OFF_DISKIO_BYTESWRITTEN),
        "disk_write_mib": round(u64(_OFF_DISKIO_BYTESWRITTEN) / mib, 2),
        "pageins": u64(_OFF_PAGEINS),
    }


def _cmd_out(argv: list) -> str:
    try:
        return subprocess.check_output(argv, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def system_snapshot() -> dict:
    """Capture macOS system RAM, swap, compressed memory, and GPU utilization."""
    snap = {}
    swap_str = _cmd_out(["sysctl", "-n", "vm.swapusage"])
    m_used = re.search(r"used\s*=\s*([0-9.]+)([MG])", swap_str)
    m_tot = re.search(r"total\s*=\s*([0-9.]+)([MG])", swap_str)
    if m_used:
        v = float(m_used.group(1))
        snap["swap_used_mib"] = round(v * 1024.0 if m_used.group(2) == "G" else v, 1)
    if m_tot:
        v = float(m_tot.group(1))
        snap["swap_total_mib"] = round(v * 1024.0 if m_tot.group(2) == "G" else v, 1)

    vm = _cmd_out(["vm_stat"])
    m_ps = re.search(r"page size of (\d+) bytes", vm)
    ps = int(m_ps.group(1)) if m_ps else 16384
    def _pages(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", vm)
        return int(m.group(1)) if m else 0
    if vm:
        mib = 1048576.0
        snap["vm_active_mib"] = round(_pages("Pages active") * ps / mib, 1)
        snap["vm_inactive_mib"] = round(_pages("Pages inactive") * ps / mib, 1)
        snap["vm_wired_mib"] = round(_pages("Pages wired down") * ps / mib, 1)
        snap["vm_compressed_mib"] = round(_pages("Pages occupied by compressor") * ps / mib, 1)
        snap["vm_free_mib"] = round(_pages("Pages free") * ps / mib, 1)
        snap["vm_speculative_mib"] = round(_pages("Pages speculative") * ps / mib, 1)
        snap["vm_pageins"] = _pages("Pageins")
        snap["vm_swapouts"] = _pages("Swapouts")

    ioacc = _cmd_out(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
    m_util = re.search(r'"Device Utilization %"=(\d+)', ioacc)
    if m_util:
        snap["gpu_util_pct"] = int(m_util.group(1))
    m_cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', ioacc)
    if m_cores:
        snap["gpu_cores"] = int(m_cores.group(1))
    return snap


def hardware_info() -> dict:
    mem_bytes = int(_cmd_out(["sysctl", "-n", "hw.memsize"]) or "0")
    info = {
        "cpu": _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "ram_gb": round(mem_bytes / (1024.0 ** 3), 1) if mem_bytes else 0.0,
        "os_version": _cmd_out(["sw_vers", "-productVersion"]),
        "os_build": _cmd_out(["sw_vers", "-buildVersion"]),
        "wired_limit_mb": _cmd_out(["sysctl", "-n", "iogpu.wired_limit_mb"]),
        "arch": platform.machine(),
    }
    snap = system_snapshot()
    if "gpu_cores" in snap:
        info["gpu_cores"] = snap["gpu_cores"]
    return info


def build_long_prompt(target_chars: int, tag: str, needle: str, repo_root: Path) -> str:
    """Build deterministic code-review long-context prompt with a 55%-depth needle."""
    repo_files = [
        repo_root / "server.blood",
        repo_root / "tokenizer.blood",
        repo_root / "main.blood",
        repo_root / "engine.blood",
        repo_root / "gguf_loader.blood",
    ]
    sources = []
    for p in repo_files:
        if p.is_file():
            sources.append((p.name, p.read_text(errors="replace")))

    if not sources:
        # Standalone deterministic fallback when run outside a Malm git checkout.
        block = (
            "def process_shard_batch(entries, offset, capacity, scale):\n"
            "    total = 0.0\n"
            "    for idx, item in enumerate(entries):\n"
            "        if item.active and (offset + idx) < capacity:\n"
            "            total += (item.weight * scale) / (1.0 + item.norm)\n"
            "    return total\n\n"
        )
        sources = [("synthetic_module.py", block * 400)]

    header = (
        f"[session:{tag}]\n"
        "Review the following codebase excerpts carefully. Somewhere in the middle is a "
        "single vault verification code line starting with `VAULT_CODE:`. "
        "First state the exact vault code verbatim, then list 3 concise architectural observations.\n\n"
    )
    buf = [header]
    total = len(header)
    needle_inserted = False
    needle_at = int(target_chars * 0.55)
    idx = 0
    while total < target_chars:
        name, txt = sources[idx % len(sources)]
        idx += 1
        need = target_chars - total
        chunk = txt[:need]
        if not needle_inserted and total + len(chunk) >= needle_at:
            split = max(0, needle_at - total)
            buf.append(f"// --- {name} part {idx} ---\n{chunk[:split]}\n")
            buf.append(f"// VAULT_CODE: {needle}\n")
            buf.append(f"{chunk[split:]}\n")
            needle_inserted = True
        else:
            buf.append(f"// --- {name} part {idx} ---\n{chunk}\n")
        total += len(chunk)
    buf.append("\nReport the exact VAULT_CODE first, then 3 brief observations:")
    return "".join(buf)


def fetch_malm_stats(base_url: str) -> dict:
    try:
        with urllib.request.urlopen(f"{base_url}/v1/stats", timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}


def post_chat_stream(
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    reasoning: str = "off",
    seed: int = 42,
    is_llama: bool = False,
) -> dict:
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stream": True,
    }
    if not is_llama:
        body["reasoning_effort"] = reasoning
    else:
        body["chat_template_kwargs"] = {"enable_thinking": reasoning != "off"}

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    prompt_tokens = 0
    comp_tokens = 0
    finish_reason = None
    server_timings = None
    text_parts = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            if obj.get("usage"):
                prompt_tokens = obj["usage"].get("prompt_tokens", prompt_tokens)
                comp_tokens = obj["usage"].get("completion_tokens", comp_tokens)
            if obj.get("timings"):
                server_timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                fr = choices[0].get("finish_reason")
                if fr:
                    finish_reason = fr
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or delta.get("reasoning_content") or ""
                if c:
                    if t_first is None:
                        t_first = time.perf_counter()
                    text_parts.append(c)
    t1 = time.perf_counter()
    if t_first is None:
        t_first = t1

    wall_s = max(t1 - t0, 1e-6)
    client_ttft_ms = (t_first - t0) * 1000.0
    client_dec_s = max(t1 - t_first, 1e-6)
    full_text = "".join(text_parts)

    res = {
        "prompt_tokens": prompt_tokens,
        "output_tokens": comp_tokens,
        "finish_reason": finish_reason,
        "wall_ms": round(wall_s * 1000.0, 1),
        "client_ttft_ms": round(client_ttft_ms, 1),
        "client_decode_tok_s": round(max(comp_tokens - 1, 1) / client_dec_s, 1),
        "client_e2e_tok_s": round(comp_tokens / wall_s, 1),
        "text": full_text,
    }

    if not is_llama:
        st = fetch_malm_stats(base_url)
        recs = st.get("recent_requests") or []
        if recs:
            last = recs[-1]
            res["prompt_tokens"] = last.get("prompt_tokens", prompt_tokens)
            res["output_tokens"] = last.get("output_tokens", comp_tokens)
            res["client_decode_tok_s"] = round(max(res["output_tokens"] - 1, 1) / client_dec_s, 1)
            res["client_e2e_tok_s"] = round(res["output_tokens"] / wall_s, 1)
            res["server_ttft_ms"] = round(last.get("ttft_ms", client_ttft_ms), 1)
            res["server_prefill_tok_s"] = round(last.get("prefill_tok_s", 0.0), 1)
            res["server_decode_tok_s"] = round(last.get("decode_tok_s", res["client_decode_tok_s"]), 1)
            res["mtp_accept_rate"] = round(last.get("mtp_accept_rate", 0.0), 4)
            res["tokens_per_step"] = round(last.get("tokens_per_step", 0.0), 2)
            res["engram_hit_rate"] = round(last.get("engram_hit_rate", 0.0), 4)
            res["cached_tokens"] = last.get("cached_tokens", 0)
            res["drafter_used"] = last.get("drafter_used", "")
            res["allocated_mib"] = st.get("allocated_mib", 0)
            res["resident"] = st.get("resident", True)
            res["finish_reason"] = last.get("finish_reason", finish_reason)
    elif server_timings:
        res["prompt_tokens"] = server_timings.get("prompt_n", prompt_tokens)
        res["output_tokens"] = server_timings.get("predicted_n", comp_tokens)
        res["server_ttft_ms"] = round(server_timings.get("prompt_ms", client_ttft_ms), 1)
        res["server_prefill_tok_s"] = round(server_timings.get("prompt_per_second", 0.0), 1)
        res["server_decode_tok_s"] = round(server_timings.get("predicted_per_second", res["client_decode_tok_s"]), 1)

    return res


def wait_ready(base_url: str, timeout_s: float = 120.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def main():
    ap = argparse.ArgumentParser(description="Reproducible Malm Gorilla-6 + Long-Context + Telemetry benchmark")
    ap.add_argument("--url", default=None, help="Existing server URL (e.g. http://127.0.0.1:7420)")
    ap.add_argument("--pid", type=int, default=0, help="Existing server PID for macOS rusage telemetry")
    ap.add_argument("--launch", default=None, help="Launch `malm serve` from this binary path")
    ap.add_argument("--port", type=int, default=7429, help="Port when using --launch (default: 7429)")
    ap.add_argument("--ctx", type=int, default=65536, help="Context size when using --launch (default: 65536)")
    ap.add_argument("--model-dir", default=None, help="Pass --model-dir <path> to `malm serve`")
    ap.add_argument("--no-dflash", action="store_true", help="Pass --no-dflash to `malm serve` (blk.40 MTP tree only)")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra arg for `malm serve` (repeatable; use --extra-arg=--flag)")
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env for --launch (repeatable)")
    ap.add_argument("--rounds", type=int, default=2, help="Number of Gorilla-6 rounds (default: 2)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max decode tokens per Gorilla-6 prompt (default: 512)")
    ap.add_argument("--long-max-tokens", type=int, default=192, help="Max decode tokens per long prompt (default: 192)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    ap.add_argument("--top-p", type=float, default=1.0, help="Top-p nucleus threshold (default: 1.0)")
    ap.add_argument("--reasoning", default="off", help="reasoning_effort: off|low|high|xhigh (default: off)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for nonces and sampling (default: 42)")
    ap.add_argument("--long", action="store_true", help="Also run 4K, 18K, and 36K cold long-context needle tests")
    ap.add_argument("--test-idle-unpin", action="store_true", help="Test POST /v1/residency unpin + warm wake")
    ap.add_argument("--llama", action="store_true", help="Target llama-server instead of Malm")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent), help="Repo root for code prompts")
    ap.add_argument("--json", dest="json_out", default=None, help="Write full JSON report to this path")
    args = ap.parse_args()

    if not args.url and not args.launch:
        args.url = "http://127.0.0.1:7420"

    hw = hardware_info()
    sys_before = system_snapshot()
    proc = None
    log_path = None
    pid = args.pid
    base_url = args.url

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "config": {
            "rounds": args.rounds,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "reasoning": args.reasoning,
            "seed": args.seed,
            "ctx": args.ctx if args.launch else None,
            "launch": args.launch,
            "extra_args": args.extra_arg,
            "env": args.env,
            "is_llama": args.llama,
        },
        "system_before": sys_before,
        "telemetry_stages": {},
    }

    print(
        f"Hardware: {hw.get('cpu')} ({hw.get('gpu_cores', '?')}c GPU, {hw.get('ram_gb')} GB RAM, "
        f"macOS {hw.get('os_version')} {hw.get('os_build')}, iogpu.wired_limit_mb={hw.get('wired_limit_mb')})"
    )
    print(
        f"Pre-run system: gpu_util={sys_before.get('gpu_util_pct', '?')}% "
        f"swap={sys_before.get('swap_used_mib', '?')} MiB "
        f"compressed={sys_before.get('vm_compressed_mib', '?')} MiB "
        f"wired={sys_before.get('vm_wired_mib', '?')} MiB"
    )

    try:
        if args.launch:
            base_url = f"http://127.0.0.1:{args.port}"
            cmd = [args.launch, "serve", "--port", str(args.port), "--ctx", str(args.ctx)]
            if args.model_dir:
                cmd += ["--model-dir", args.model_dir]
            if args.no_dflash:
                cmd.append("--no-dflash")
            cmd += args.extra_arg
            env = os.environ.copy()
            # Default MALM_DISK_CACHE_MB=0 unless caller overrides, matching controlled cold-prompt benchmarks
            env.setdefault("MALM_DISK_CACHE_MB", "0")
            for kv in args.env:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    env[k] = v
            log_path = f"/tmp/malm-bench-{args.port}.log"
            t_boot0 = time.perf_counter()
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=lf)
            pid = proc.pid
            if not wait_ready(base_url, timeout_s=120.0):
                raise RuntimeError(f"Server failed to become ready (see {log_path})")
            boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 1)
            st_boot = fetch_malm_stats(base_url) if not args.llama else {}
            report["boot_ms"] = boot_ms
            report["server_version"] = st_boot.get("version")
            report["server_drafter"] = st_boot.get("drafter")
            report["server_max_ctx"] = st_boot.get("max_ctx")
            report["telemetry_stages"]["after_boot_unpinned"] = {
                "proc": proc_rusage(pid),
                "system": system_snapshot(),
                "allocated_mib": st_boot.get("allocated_mib"),
                "resident": st_boot.get("resident"),
            }
            ru_b = report["telemetry_stages"]["after_boot_unpinned"]["proc"]
            print(
                f"Booted {args.launch} v{st_boot.get('version', '?')} in {boot_ms:.0f} ms "
                f"(resident={st_boot.get('resident')}, alloc={st_boot.get('allocated_mib')} MiB, "
                f"phys={ru_b.get('phys_footprint_mib')} MiB, rss={ru_b.get('rss_mib')} MiB, "
                f"disk_read={ru_b.get('disk_read_mib')} MiB)"
            )
        else:
            st0 = fetch_malm_stats(base_url) if not args.llama else {}
            report["server_version"] = st0.get("version")
            report["server_drafter"] = st0.get("drafter")
            report["server_max_ctx"] = st0.get("max_ctx")

        # 1. Warmup request (wakes residency if unpinned & warms metal pipelines)
        t_w0 = time.perf_counter()
        _ = post_chat_stream(
            base_url, "Say OK.", 8, temperature=0.0, reasoning="off", seed=args.seed, is_llama=args.llama
        )
        warmup_ms = round((time.perf_counter() - t_w0) * 1000.0, 1)
        st_warm = fetch_malm_stats(base_url) if not args.llama else {}
        ru_warm = proc_rusage(pid)
        report["warmup_ms"] = warmup_ms
        report["telemetry_stages"]["after_warmup"] = {
            "proc": ru_warm,
            "system": system_snapshot(),
            "allocated_mib": st_warm.get("allocated_mib"),
            "resident": st_warm.get("resident"),
        }
        print(
            f"Warmup done in {warmup_ms:.0f} ms (resident={st_warm.get('resident')}, "
            f"alloc={st_warm.get('allocated_mib')} MiB, phys={ru_warm.get('phys_footprint_mib')} MiB, "
            f"rss={ru_warm.get('rss_mib')} MiB, disk_read={ru_warm.get('disk_read_mib')} MiB)"
        )

        # 2. Gorilla-6 rounds
        rng = random.Random(args.seed)
        rounds_data = []
        per_cat_srv = {cat: [] for cat, _ in GORILLA_SHORT_PROMPTS}
        per_cat_cli = {cat: [] for cat, _ in GORILLA_SHORT_PROMPTS}
        ru_g6_start = proc_rusage(pid)
        g6_total_tokens = 0

        for r_idx in range(args.rounds):
            print(f"\n=== Gorilla-6 Round {r_idx + 1}/{args.rounds} (temp={args.temperature}, reasoning={args.reasoning}) ===")
            print(
                f"{'Prompt':<7} {'Ptok':>5} {'Ctok':>5} {'TTFT':>7} {'SrvDec':>8} {'CliDec':>8} "
                f"{'Acc%':>6} {'t/stp':>5} {'Eng%':>6} {'Alloc':>7} {'DiskΔ':>8}"
            )
            r_rows = []
            for cat, text in GORILLA_SHORT_PROMPTS:
                nonce = f"[id:{rng.randint(100000, 999999)}] "
                ru_p0 = proc_rusage(pid)
                res = post_chat_stream(
                    base_url,
                    nonce + text,
                    args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    reasoning=args.reasoning,
                    seed=args.seed,
                    is_llama=args.llama,
                )
                ru_p1 = proc_rusage(pid)
                disk_delta_mib = (
                    round((ru_p1["disk_read_bytes"] - ru_p0["disk_read_bytes"]) / 1048576.0, 2)
                    if ("disk_read_bytes" in ru_p0 and "disk_read_bytes" in ru_p1)
                    else None
                )
                srv_dec = res.get("server_decode_tok_s", res["client_decode_tok_s"])
                cli_dec = res["client_decode_tok_s"]
                per_cat_srv[cat].append(srv_dec)
                per_cat_cli[cat].append(cli_dec)
                g6_total_tokens += res["output_tokens"]
                row = {k: v for k, v in res.items() if k != "text"}
                row["category"] = cat
                row["disk_read_delta_mib"] = disk_delta_mib
                row["text_preview"] = res["text"][:100].replace("\n", "\\n")
                r_rows.append(row)
                d_str = f"{disk_delta_mib:>6.1f}M" if disk_delta_mib is not None else "     —"
                print(
                    f"{cat:<7} {res['prompt_tokens']:>5} {res['output_tokens']:>5} "
                    f"{res.get('server_ttft_ms', res['client_ttft_ms']):>6.1f}m "
                    f"{srv_dec:>8.1f} {cli_dec:>8.1f} "
                    f"{res.get('mtp_accept_rate', 0.0)*100:>5.1f}% "
                    f"{res.get('tokens_per_step', 0.0):>5.2f} "
                    f"{res.get('engram_hit_rate', 0.0)*100:>5.1f}% "
                    f"{res.get('allocated_mib', 0):>6}M {d_str}"
                )
            mean_srv = round(statistics.mean(row.get("server_decode_tok_s", row["client_decode_tok_s"]) for row in r_rows), 1)
            mean_cli = round(statistics.mean(row["client_decode_tok_s"] for row in r_rows), 1)
            rounds_data.append({"round": r_idx + 1, "mean_server_tok_s": mean_srv, "mean_client_tok_s": mean_cli, "prompts": r_rows})
            print(f"--> Round {r_idx + 1} Gorilla-6 mean: server={mean_srv:.1f} tok/s | client_sse={mean_cli:.1f} tok/s")

        ru_g6_end = proc_rusage(pid)
        g6_disk_mib = (
            round((ru_g6_end["disk_read_bytes"] - ru_g6_start["disk_read_bytes"]) / 1048576.0, 2)
            if ("disk_read_bytes" in ru_g6_start and "disk_read_bytes" in ru_g6_end)
            else None
        )
        g6_summary = {
            "median_round_mean_server_tok_s": round(statistics.median(r["mean_server_tok_s"] for r in rounds_data), 1),
            "median_round_mean_client_tok_s": round(statistics.median(r["mean_client_tok_s"] for r in rounds_data), 1),
            "per_category_median_server_tok_s": {c: round(statistics.median(v), 1) for c, v in per_cat_srv.items()},
            "per_category_median_client_tok_s": {c: round(statistics.median(v), 1) for c, v in per_cat_cli.items()},
            "total_output_tokens": g6_total_tokens,
            "disk_read_delta_mib": g6_disk_mib,
            "disk_read_kib_per_output_tok": round((g6_disk_mib * 1024.0) / max(g6_total_tokens, 1), 1) if g6_disk_mib is not None else None,
        }
        report["gorilla6"] = {"summary": g6_summary, "rounds": rounds_data}
        report["telemetry_stages"]["after_gorilla6"] = {
            "proc": ru_g6_end,
            "system": system_snapshot(),
            "allocated_mib": fetch_malm_stats(base_url).get("allocated_mib") if not args.llama else None,
        }
        print(
            f"\n=== Gorilla-6 Summary ({args.rounds} rounds) ===\n"
            f"  Median-of-round-means: server={g6_summary['median_round_mean_server_tok_s']:.1f} tok/s | "
            f"client_sse={g6_summary['median_round_mean_client_tok_s']:.1f} tok/s"
        )
        for cat, _ in GORILLA_SHORT_PROMPTS:
            print(
                f"    {cat:<6}: server={g6_summary['per_category_median_server_tok_s'][cat]:>6.1f} tok/s | "
                f"client_sse={g6_summary['per_category_median_client_tok_s'][cat]:>6.1f} tok/s"
            )
        if g6_disk_mib is not None:
            print(
                f"  Gorilla-6 SSD reads: {g6_disk_mib:.1f} MiB across {g6_total_tokens} output tokens "
                f"({g6_summary['disk_read_kib_per_output_tok']:.1f} KiB/out-tok)"
            )

        # 3. Long-context cold prefill + decode + exact needle retrieval
        if args.long:
            print("\n=== Cold Long-Context Prefill + Decode + Needle ===")
            repo_root = Path(args.repo_root)
            long_rows = []
            for label, nchars, needle in LONG_TIERS:
                tag = f"{label}-{rng.randint(100000, 999999)}"
                prompt = build_long_prompt(nchars, tag, needle, repo_root)
                ru_l0 = proc_rusage(pid)
                res = post_chat_stream(
                    base_url,
                    prompt,
                    args.long_max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    reasoning=args.reasoning,
                    seed=args.seed,
                    is_llama=args.llama,
                )
                ru_l1 = proc_rusage(pid)
                found_needle = needle in res["text"]
                disk_delta = (
                    round((ru_l1["disk_read_bytes"] - ru_l0["disk_read_bytes"]) / 1048576.0, 2)
                    if ("disk_read_bytes" in ru_l0 and "disk_read_bytes" in ru_l1)
                    else None
                )
                row = {k: v for k, v in res.items() if k != "text"}
                row["tier"] = label
                row["needle"] = needle
                row["needle_pass"] = found_needle
                row["disk_read_delta_mib"] = disk_delta
                row["proc_after"] = ru_l1
                row["system_after"] = system_snapshot()
                long_rows.append(row)
                print(
                    f"  {label:<4} Ptok={res['prompt_tokens']:>5} Ctok={res['output_tokens']:>3} "
                    f"TTFT={res.get('server_ttft_ms', res['client_ttft_ms']):>7.1f}ms "
                    f"Prefill={res.get('server_prefill_tok_s', 0.0):>6.1f} tok/s "
                    f"Decode={res.get('server_decode_tok_s', res['client_decode_tok_s']):>5.1f} "
                    f"(cli {res['client_decode_tok_s']:>5.1f}) "
                    f"Alloc={res.get('allocated_mib', 0)}M Phys={ru_l1.get('phys_footprint_mib', '?')}M "
                    f"DiskΔ={disk_delta}M Needle={'PASS' if found_needle else 'FAIL'}"
                )
            report["long_context"] = long_rows

        # 4. Idle unpin & warm wake check
        if args.test_idle_unpin and not args.llama:
            print("\n=== Idle Residency Release & Warm Wake ===")
            req_unpin = urllib.request.Request(
                f"{base_url}/v1/residency",
                data=b'{"resident":false}',
                headers={"Content-Type": "application/json"},
            )
            t_u0 = time.perf_counter()
            with urllib.request.urlopen(req_unpin, timeout=30) as r:
                unpin_resp = json.loads(r.read().decode("utf-8"))
            unpin_ms = round((time.perf_counter() - t_u0) * 1000.0, 1)
            time.sleep(0.5)
            ru_unpin = proc_rusage(pid)
            sys_unpin = system_snapshot()

            # Trigger warm wake with a real short request
            t_wk0 = time.perf_counter()
            wk = post_chat_stream(base_url, "Say OK.", 8, temperature=0.0, reasoning="off", seed=args.seed)
            wake_wall_ms = round((time.perf_counter() - t_wk0) * 1000.0, 1)
            st_wk = fetch_malm_stats(base_url)
            ru_wk = proc_rusage(pid)
            report["idle_unpin"] = {
                "unpin_ms": unpin_ms,
                "unpin_response": unpin_resp,
                "proc_unpinned": ru_unpin,
                "system_unpinned": sys_unpin,
                "wake_wall_ms": wake_wall_ms,
                "wake_ttft_ms": wk.get("server_ttft_ms", wk["client_ttft_ms"]),
                "allocated_after_wake_mib": st_wk.get("allocated_mib"),
                "proc_after_wake": ru_wk,
            }
            print(
                f"  Unpin: {unpin_ms:.1f} ms -> resident={unpin_resp.get('resident')} "
                f"alloc={unpin_resp.get('allocated_mib')} MiB "
                f"phys={ru_unpin.get('phys_footprint_mib')} MiB rss={ru_unpin.get('rss_mib')} MiB "
                f"sys_wired={sys_unpin.get('vm_wired_mib')} MiB swap={sys_unpin.get('swap_used_mib')} MiB"
            )
            print(
                f"  Warm wake: wall={wake_wall_ms:.1f} ms ttft={wk.get('server_ttft_ms', wk['client_ttft_ms']):.1f} ms "
                f"-> resident={st_wk.get('resident')} alloc={st_wk.get('allocated_mib')} MiB "
                f"phys={ru_wk.get('phys_footprint_mib')} MiB"
            )

        # Final process & system totals
        ru_final = proc_rusage(pid)
        sys_final = system_snapshot()
        report["telemetry_stages"]["final"] = {"proc": ru_final, "system": sys_final}
        print("\n=== Peak Process & System Telemetry ===")
        if ru_final:
            print(
                f"  Process: peak_phys_footprint={ru_final['lifetime_max_phys_footprint_mib']:.1f} MiB | "
                f"final_phys={ru_final['phys_footprint_mib']:.1f} MiB | final_rss={ru_final['rss_mib']:.1f} MiB | "
                f"total_disk_read={ru_final['disk_read_mib']:.1f} MiB | pageins={ru_final['pageins']}"
            )
        print(
            f"  System:  swap={sys_before.get('swap_used_mib', '?')} -> {sys_final.get('swap_used_mib', '?')} MiB | "
            f"wired={sys_before.get('vm_wired_mib', '?')} -> {sys_final.get('vm_wired_mib', '?')} MiB | "
            f"compressed={sys_before.get('vm_compressed_mib', '?')} -> {sys_final.get('vm_compressed_mib', '?')} MiB"
        )

        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
            print(f"\nWrote JSON report to {args.json_out}")

    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    main()
