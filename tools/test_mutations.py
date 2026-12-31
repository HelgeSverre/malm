#!/usr/bin/env -S uv run --script
"""Check regression sensitivity in an isolated copy under probes/ (stdlib only).

Run with `just test-mutations`, optionally `--case production-tool-choice`.
Only assertion failures count as detected mutations. Compiler refusals, crashes,
timeouts, and empty selections are errors, never successful detections.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Mutation:
    name: str
    path: str
    before: str
    after: str
    test: str
    occurrences: int = 1


MUTATIONS = (
    Mutation(
        "production-tool-choice",
        "server.blood",
        """            if reject_mandatory_tool_choice(conn, parsed.requires_tool_call, PROTO_OPENAI, frame.cors_origin) {
                std.sys.Net.close_quiet(move conn)
                return
            }
""",
        "",
        "production HTTP rejects mandatory tool choices",
        occurrences=2,  # Replace the first occurrence: production, not the stub.
    ),
    Mutation(
        "tool-cache-budget",
        "server.blood",
        "let cache_tools = tools_miss && tools_bytes <= PROMPT_CACHE_MAX_BYTES",
        "let cache_tools = tools_miss",
        "prompt cache skips oversized tools",
    ),
    Mutation(
        "prompt-bpe-boundary",
        "server.blood",
        'tokenizer_encode_into(tok, "$t\\n", false, mut tools_prompt_ids)',
        "tokenizer_encode_into(tok, t, false, mut tools_prompt_ids)\n"
        '            tokenizer_encode_into(tok, "\\n", false, mut tools_prompt_ids)',
        "cached prompt tokens match full formatting",
    ),
    Mutation(
        "chunked-cumulative-limit",
        "server.blood",
        "chunk_len > dec.max_body_bytes || dec.out.len() > dec.max_body_bytes - chunk_len",
        "chunk_len > dec.max_body_bytes",
        "chunked framing rejects malformed and over-budget bodies",
    ),
    Mutation(
        "stop-holdback",
        "server.blood",
        "max_stop_len: max_len,",
        "max_stop_len: 0u64,",
        "stop holdback preserves multilingual content",
    ),
    Mutation(
        "utf8-maximal-subpart",
        "tokenizer.blood",
        "i += if ok1 { 2 } else { 1 }",
        "i += 1",
        "stream UTF8 decoding is invariant across byte splits",
    ),
)

SUMMARY = re.compile(
    r"listed=\d+ picked=\d+ executed=(\d+) passed=(\d+) "
    r"failed=(\d+) skipped=(\d+) refused=(\d+)"
)


def run_tests(workspace: Path, tests: list[str], log: Path, timeout: int) -> dict:
    command = ["blood", "test", "--show-output"]
    for test in dict.fromkeys(tests):
        command.extend(["-k", test])
    env = dict(os.environ)
    env.pop("TOOLCHAINS", None)
    start = time.monotonic()
    with (
        log.open("w") as output,
        subprocess.Popen(
            command,
            cwd=workspace,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process,
    ):
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            returncode = 124
    text = log.read_text()
    summaries = list(SUMMARY.finditer(text))
    counts = summaries[-1].groups() if summaries else (0, 0, 0, 0, 1)
    executed, passed, failed, skipped, refused = map(int, counts)
    return {
        "returncode": returncode,
        "executed": executed,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "refused": refused,
        "assertion_failure": "assert failed" in text,
        "seconds": round(time.monotonic() - start, 2),
        "log": str(log),
    }


def show_log_tail(log: str) -> None:
    print("\n".join(Path(log).read_text().splitlines()[-40:]), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=[m.name for m in MUTATIONS])
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    selected = [m for m in MUTATIONS if not args.case or m.name in args.case]
    root = Path(__file__).resolve().parent.parent
    scratch = root / "probes"
    scratch.mkdir(exist_ok=True)
    result_dir = Path(tempfile.mkdtemp(prefix="test-mutations-", dir=scratch))
    workspace = result_dir / "workspace"
    workspace.mkdir()
    for source in root.glob("*.blood"):
        shutil.copy2(source, workspace / source.name)
    for name in ("VERSION", "package.lock"):
        shutil.copy2(root / name, workspace / name)
    shutil.copytree(root / "metal", workspace / "metal")
    originals = {m.path: (workspace / m.path).read_text() for m in selected}
    for mutation in selected:
        count = originals[mutation.path].count(mutation.before)
        if count != mutation.occurrences:
            raise RuntimeError(
                f"{mutation.name}: expected {mutation.occurrences} mutation sites, found {count}; "
                "update the mutation for the current implementation"
            )

    print(f"Artifacts: {result_dir.relative_to(root)}", flush=True)
    print("Checking the unchanged baseline...", flush=True)
    baseline = run_tests(
        workspace, [m.test for m in selected], result_dir / "baseline.log", args.timeout
    )
    report = {"baseline": baseline, "mutations": []}
    baseline_ok = (
        baseline["returncode"] == 0
        and baseline["executed"] > 0
        and baseline["executed"] == baseline["passed"]
        and baseline["failed"] == baseline["skipped"] == baseline["refused"] == 0
    )
    if not baseline_ok:
        print(f"ERROR: unchanged baseline did not pass; see {baseline['log']}")
        show_log_tail(baseline["log"])
        (result_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        return 1

    for mutation in selected:
        print(f"Checking {mutation.name}...", flush=True)
        original = originals[mutation.path]
        changed = original.replace(mutation.before, mutation.after, 1)
        target = workspace / mutation.path
        (result_dir / f"{mutation.name}.diff").write_text(
            "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    changed.splitlines(keepends=True),
                    fromfile=f"a/{mutation.path}",
                    tofile=f"b/{mutation.path}",
                )
            )
        )
        target.write_text(changed)
        try:
            result = run_tests(
                workspace,
                [mutation.test],
                result_dir / f"{mutation.name}.log",
                args.timeout,
            )
        finally:
            target.write_text(original)
        detected = (
            result["returncode"] == 1
            and result["executed"] > 0
            and result["failed"] > 0
            and result["refused"] == result["skipped"] == 0
            and result["assertion_failure"]
        )
        result.update(name=mutation.name, detected=detected)
        report["mutations"].append(result)
        verdict = "DETECTED" if detected else "ERROR / UNDETECTED"
        print(f"{verdict}: {mutation.name} ({result['seconds']}s)", flush=True)
        if not detected:
            show_log_tail(result["log"])

    detected_count = sum(result["detected"] for result in report["mutations"])
    print(f"Detected {detected_count}/{len(selected)} selected regressions", flush=True)
    (result_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if detected_count == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
