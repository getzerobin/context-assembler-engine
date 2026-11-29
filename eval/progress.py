"""One-line progress of the detached F1 run (cheap: reads the log and file times only).

    .venv/Scripts/python -m eval.progress [results/<run prefix>]

Prints answered/total calls (overall and per budget, from the last ``[llm]`` log line),
calls per minute over the last 15 minutes (new answers in the LLM cache), counts of
timeout / failed / deadline / abort / lowram lines, free RAM, nonpaged pool, and whether
the run's process is alive.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from eval.sysmem import free_ram_gb, nonpaged_pool_gb

RUN = "results/m8_f1_run"  # default run; pass another prefix, e.g. results/m9_order_run
CACHE = Path(".cache/llm/ollama_qwen2.5_3b-instruct")
WINDOW_MIN = 15


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> int:
    run = sys.argv[1] if len(sys.argv) > 1 else RUN
    LOG, PID = Path(f"{run}.log"), Path(f"{run}.pid")
    text = LOG.read_text(encoding="utf-8", errors="replace") if LOG.exists() else ""
    last = [ln for ln in text.splitlines() if ln.startswith("[llm]")]
    counts = {k: len(re.findall(rf"^\[{k}\]", text, re.M)) for k in
              ("timeout", "error", "failed", "deadline", "abort", "lowram")}  # fmt: skip
    now = time.time()
    recent = sum(1 for f in CACHE.glob("*.json") if now - f.stat().st_mtime < WINDOW_MIN * 60)
    pid = int(PID.read_text().strip()) if PID.exists() else None
    ram = free_ram_gb()
    pool = nonpaged_pool_gb()
    print(last[-1] if last else "[llm] no progress line yet (assembling, or < 20 calls)")
    print(
        f"rate: {recent / WINDOW_MIN:.1f} new answers/min (last {WINDOW_MIN} min) | "
        f"free RAM: {f'{ram:.1f} GB' if ram is not None else 'n/a'} | "
        f"nonpaged pool: {f'{pool:.1f} GB' if pool is not None else 'n/a'} | "
        f"process {pid}: {'alive' if pid and alive(pid) else 'NOT running'} | "
        + " ".join(f"{k}={v}" for k, v in counts.items())
    )
    status = [ln for ln in text.splitlines() if ln.startswith("run status:")]
    if status:
        print(status[-1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
