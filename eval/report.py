"""Build RESULTS.md (tables, bootstrap CIs, slices) and the quality-vs-budget plots from
the run_eval outputs.

    python -m eval.report                       # recall run + F1 run (if present)

Inputs: ``results/m8_recall/rows.csv`` (context quality, all TEST questions, no LLM) and
``results/m8_f1/rows.csv`` (EM/F1 on the stratified subset; may be missing or partial while
the run is going). The narrative is ``results/m8_findings.md``, included verbatim.

Confidence intervals: percentile bootstrap over QUESTIONS (2,000 resamples,
``np.random.default_rng(42)``). Method differences are paired: the same resampled questions
for both methods.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval.plots import quality_vs_budget

BUDGETS = (1000, 2000, 4000, 8000)
RECALL_METHODS = ("adaptive", "static", "global", "truncate_oldest", "arrival_order_fill")
F1_METHODS = ("adaptive", "static", "truncate_oldest", "arrival_order_fill")
ANCHORS = ("oracle", "no_context")
BASELINE = "truncate_oldest"  # today's behaviour: the reference for paired differences
REPS = 2000
SEED = 42
MIN_SLICE_N = 15  # below this a slice cell is not reported


Row = dict[str, Any]


def load(path: Path) -> list[Row]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["budget"] = int(r["budget"])
        for k in ("paragraph_recall", "sentence_recall", "memory_recall", "em", "f1",
                  "latency_ms", "used_tokens", "hyp_usd"):  # fmt: skip
            if r.get(k) not in (None, ""):
                r[k] = float(r[k])
    return rows


def bootstrap_ci(
    values: Sequence[float], reps: int = REPS, seed: int = SEED
) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    idx = np.random.default_rng(seed).integers(0, len(v), size=(reps, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, float, int]:
    """Mean of (a - b) over the questions both have, with a paired bootstrap CI."""
    keys = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in keys]
    if not d:
        return (float("nan"),) * 3 + (0,)  # type: ignore[return-value]
    lo, hi = bootstrap_ci(d)
    return statistics.mean(d), lo, hi, len(d)


def cell(rows: list[Row], method: str, budget: int) -> list[Row]:
    return [r for r in rows if r["method"] == method and r["budget"] == budget]


def fmt_ci(mean: float, lo: float, hi: float, d: int = 3) -> str:
    return f"{mean:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def percentile(v: Sequence[float], q: float) -> float:
    return float(np.percentile(v, q)) if v else float("nan")


SLICES: dict[str, Callable[[Row], bool]] = {
    "bridge": lambda r: r["qtype"] == "bridge",
    "comparison": lambda r: r["qtype"] == "comparison",
    "follow_up": lambda r: r["session_type"] == "follow_up",
    "standard": lambda r: r["session_type"] == "standard",
}


# tables


def recall_table(rows: list[Row], price_note: str) -> tuple[str, dict[str, dict[int, tuple]]]:
    lines = [
        "| method | budget | n | gold-paragraph recall [95% CI] | supporting-sentence recall | "
        "relevant-memory recall | mean prompt tokens | hyp. $ per 1k requests if hosted* | "
        "assembly p50 / p95 ms |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    series: dict[str, dict[int, tuple]] = defaultdict(dict)
    for m in RECALL_METHODS + ANCHORS:
        for b in BUDGETS:
            rs = cell(rows, m, b)
            if not rs:
                continue
            pr = [r["paragraph_recall"] for r in rs]
            mean = statistics.mean(pr)
            lo, hi = bootstrap_ci(pr)
            if m in RECALL_METHODS:
                series[m][b] = (mean, lo, hi)
            lat = [r["latency_ms"] for r in rs]
            tok = statistics.mean(r["used_tokens"] for r in rs)
            usd = 1000 * (tok * 0.15 + 12 * 0.60) / 1e6
            lines.append(
                f"| {m} | {b // 1000}k | {len(rs)} | {fmt_ci(mean, lo, hi)} | "
                f"{statistics.mean(r['sentence_recall'] for r in rs):.3f} | "
                f"{statistics.mean(r['memory_recall'] for r in rs):.3f} | {tok:.0f} | "
                f"{usd:.3f} | {percentile(lat, 50):.1f} / {percentile(lat, 95):.1f} |"
            )
    lines.append("")
    lines.append(price_note)
    return "\n".join(lines), series


def f1_table(rows: list[Row]) -> tuple[str, dict[str, dict[int, tuple]], dict[str, tuple]]:
    lines = [
        "| method | budget | n | EM [95% CI] | F1 [95% CI] | "
        "F1 − truncate_oldest (paired) [95% CI] |",
        "|---|---:|---:|---|---|---|",
    ]
    series: dict[str, dict[int, tuple]] = defaultdict(dict)
    refs: dict[str, tuple] = {}
    for m in F1_METHODS + ANCHORS:
        for b in BUDGETS:
            rs = cell(rows, m, b)
            if not rs:
                continue
            f = [r["f1"] for r in rs]
            e = [r["em"] for r in rs]
            fm, (flo, fhi) = statistics.mean(f), bootstrap_ci(f)
            em, (elo, ehi) = statistics.mean(e), bootstrap_ci(e)
            if m in ANCHORS:
                refs[m] = (b, fm, flo, fhi)
            else:
                series[m][b] = (fm, flo, fhi)
            base = {r["hotpot_id"]: r["f1"] for r in cell(rows, BASELINE, b)}
            if m == BASELINE or not base:
                diff = "–"
            else:
                d, lo, hi, _ = paired_diff({r["hotpot_id"]: r["f1"] for r in rs}, base)
                diff = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            lines.append(
                f"| {m} | {b // 1000}k | {len(rs)} | {fmt_ci(em, elo, ehi)} | "
                f"{fmt_ci(fm, flo, fhi)} | {diff} |"
            )
    return "\n".join(lines), series, refs


def slice_table(
    rows: list[Row], metric: str, methods: Sequence[str], budgets: Sequence[int]
) -> str:
    cols = [(m, b) for b in budgets for m in methods]
    head = "| slice | n | " + " | ".join(f"{m} @{b // 1000}k" for m, b in cols) + " |"
    lines = [head, "|---|---:|" + "---:|" * len(cols)]
    for name, pred in SLICES.items():
        srows = [r for r in rows if pred(r)]
        n = len({r["hotpot_id"] for r in srows})
        if n == 0:
            continue
        vals = []
        for m, b in cols:
            v = [r[metric] for r in cell(srows, m, b)]
            vals.append(
                f"{statistics.mean(v):.3f}" if len(v) >= MIN_SLICE_N else f"n<{MIN_SLICE_N}"
            )
        lines.append(f"| {name} | {n} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


CONSTRAINTS = """\
## Constraints

- **Local inference on a laptop.** No paid API was used. Answers come from
  `qwen2.5:3b-instruct` (Q4_K_M) served by Ollama on an Intel Core Ultra 5 235U with 15.5 GB
  RAM. CPU-only, one answer took 11–146 s depending on prompt length. Enabling Ollama's
  Vulkan backend on the integrated Intel GPU (`OLLAMA_IGPU_ENABLE=1`, see PROGRESS.md M8)
  made it 3.5× faster, at 4–35 s per answer, with identical answers on the timing question.
  Even so, the full grid (500 questions × 4 budgets × 5 methods = 10,000 calls) would take
  about 35 hours on the iGPU and about 125 hours on the CPU.
- **Memory limits on long runs.** On this laptop Ollama's `llama-server` grows by about
  0.1 GB per answer (the model itself is 2.3 GB). Under memory pressure, local inference
  slows to a crawl instead of failing. The runs therefore check free RAM after every call
  and unload the model between calls (`ollama stop`, logged as `[reset]` with free RAM before
  and after): after each phase, every 100 new calls, and whenever free RAM drops below
  1.0 GB. A run stops cleanly only if RAM stays low after a reset, and re-running resumes
  from the answer cache. Answers are unaffected (temperature 0, fixed seed, cached).
- **The evaluation is therefore split.** Context-quality metrics (recall, tokens, cost,
  latency) need no LLM and are reported on **all 500 TEST questions**. Answer EM/F1 is
  reported on a **stratified subset** of TEST (question type × standard/follow-up, seed 42;
  see `--sample` in `eval/run_eval.py`), for 4 methods (`global` dropped) plus the oracle and
  no-context anchors at 4k. Its confidence intervals are correspondingly wide; differences
  whose paired CI includes 0 are not claimed.
- **Budgets are exact for the answering model.** The assembler counts tokens with Qwen's own
  tokenizer (`hf:Qwen/Qwen2.5-3B-Instruct`) and Ollama receives the assembler's ChatML render
  in raw mode; Ollama's reported `prompt_eval_count` equals the assembler's `used_tokens` on
  every call checked.
- **A 3B model is a weak reader.** Absolute F1 is far below what a frontier model would reach;
  the comparison between methods (same model, same prompts' format) is the point, and the
  oracle row shows the ceiling this model reaches with perfect evidence.
- **The cost column is hypothetical.** The local model is free; the column prices the same
  prompt tokens (plus 12 expected output tokens) at gpt-4o-mini list prices
  ($0.15 / $0.60 per million input / output tokens, as hard-coded in `eval/llm.py`; check
  current pricing before relying on it).
"""


def merge_f1(main_rows: list[Row], extras: list[list[Row]]) -> list[Row]:
    """Rows of each extra file replace the main file's rows at the budgets the extra covers."""
    rows = main_rows
    for extra in extras:
        covered = {r["budget"] for r in extra}
        rows = [r for r in rows if r["budget"] not in covered] + extra
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recall", type=Path, default=Path("results/m8_recall/rows.csv"))
    ap.add_argument("--f1", type=Path, default=Path("results/m8_f1/rows.csv"))
    ap.add_argument("--findings", type=Path, default=Path("results/m8_findings.md"))
    ap.add_argument("--out", type=Path, default=Path("RESULTS.md"))
    ap.add_argument(
        "--f1-budgets",
        type=int,
        nargs="+",
        default=list(BUDGETS),
        help="budgets reported for F1; the others are labelled recall-only (fallback rule)",
    )
    ap.add_argument(
        "--f1-extra",
        type=Path,
        nargs="*",
        default=[],
        help="more EM/F1 rows files (e.g. a smaller run at one budget); their budgets replace "
        "the main file's rows at those budgets",
    )
    ap.add_argument("--f1-note", default="", help="extra sentence under Table 2")
    args = ap.parse_args(argv)

    rec = load(args.recall)
    f1r = [
        r
        for r in merge_f1(load(args.f1), [load(p) for p in args.f1_extra])
        if r.get("f1") not in (None, "") and r["budget"] in set(args.f1_budgets)
    ]
    n_rec = len({r["hotpot_id"] for r in rec})
    n_f1 = len({r["hotpot_id"] for r in f1r})

    md = ["# Results (M8): quality versus token budget", ""]
    md.append(
        "Generated by `python -m eval.report` from `results/m8_recall/rows.csv` and "
        "`results/m8_f1/rows.csv`"
        + "".join(f" + `{p.as_posix()}`" for p in args.f1_extra)
        + ". TEST split only (the DEV split was used for all tuning)."
    )
    md.append("")
    md.append(CONSTRAINTS)

    md.append(f"## Table 1. Context quality on all {n_rec} TEST questions (no LLM)")
    md.append("")
    tbl, rseries = recall_table(
        rec,
        "\\* Hypothetical: the local model is free; this is the cost of 1,000 requests with "
        "these prompt tokens and 12 output tokens at gpt-4o-mini list prices. Assembly latency "
        "is time inside the assembler only (warm embedding cache, Qwen HF tokenizer), "
        "excluding the LLM call. Oracle = pinned items + exactly the gold paragraphs; "
        "no_context = pinned items only (both rendered with the same template).",
    )
    md.append(tbl)
    md.append("")
    if rseries:
        quality_vs_budget(
            rseries,
            Path("results/recall_vs_budget.png"),
            ylabel="gold-paragraph recall",
            title=f"Gold supporting paragraphs kept in the prompt (TEST, n={n_rec}, 95% CI)",
        )
        md.append("![Gold-paragraph recall vs budget](results/recall_vs_budget.png)")
        md.append("")

    md.append(f"## Table 2. Answer quality, qwen2.5:3b-instruct (stratified TEST subset, n={n_f1})")
    md.append("")
    if f1r:
        ftbl, fseries, refs = f1_table(f1r)
        md.append(ftbl)
        md.append("")
        cells = defaultdict(set)
        for r in f1r:
            cells[(r["method"], r["budget"])].add(r["hotpot_id"])
        if len({len(v) for v in cells.values()}) > 1:
            md.append(
                "_Cells have different n (a smaller subset at some budget, or a run that "
                "stopped early); the n column is per cell and paired differences use the "
                "questions both methods share._"
            )
            md.append("")
        missing = [b for b in BUDGETS if b not in args.f1_budgets]
        if missing:
            md.append(
                f"_F1 is not reported at {', '.join(f'{b // 1000}k' for b in missing)}: "
                "recall only (Table 1)._ " + args.f1_note
            )
            md.append("")
        elif args.f1_note:
            md.append(args.f1_note)
            md.append("")
        quality_vs_budget(
            fseries,
            Path("results/f1_vs_budget.png"),
            ylabel="answer F1 (HotpotQA)",
            title=f"Answer F1 vs budget, qwen2.5:3b (TEST subset, n={n_f1}, 95% CI)",
            refs=refs,
        )
        md.append("![Answer F1 vs budget](results/f1_vs_budget.png)")
    else:
        md.append("_Pending: the EM/F1 run on the subset has not finished yet._")
    md.append("")

    md.append("## Slices")
    md.append("")
    md.append(
        f"Gold-paragraph recall by slice (TEST, n={n_rec}). `follow_up` overlaps the two "
        "question types; `standard` is its complement."
    )
    md.append("")
    md.append(
        slice_table(rec, "paragraph_recall", RECALL_METHODS[:2] + RECALL_METHODS[3:], (1000, 2000))
    )
    md.append("")
    if f1r:
        md.append(f"Answer F1 by slice (subset, n={n_f1}; cells with fewer than {MIN_SLICE_N} "
                  "questions are not reported).")  # fmt: skip
        md.append("")
        md.append(slice_table(f1r, "f1", F1_METHODS, (1000, 4000)))
        md.append("")

    if args.findings.exists():
        md.append(args.findings.read_text(encoding="utf-8").strip())
        md.append("")
    args.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {args.out} (recall n={n_rec}, F1 n={n_f1})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
