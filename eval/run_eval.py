"""Run the assembler and the baselines across token budgets and record every metric.

    python -m eval.run_eval --split dev --n 20 --llm dry --estimate   # no LLM calls
    python -m eval.run_eval --split dev --n 20 --estimate             # pilot: real local LLM
    python -m eval.run_eval --split test                              # the final M8 run

The answering model is LOCAL by default: ``ollama:qwen2.5:3b-instruct`` at temperature 0, and
the assembler counts tokens with the matching ``hf:Qwen/Qwen2.5-3B-Instruct`` tokenizer, so
budgets are exact (see eval/llm.py). Each request's ``model_window`` is set to Ollama's fixed
``num_ctx``, so the assembler's window guarantee is also Ollama's truncation limit.

For every (question, budget, method): assemble the prompt, measure context quality
(gold-paragraph recall, supporting-sentence recall, relevant-memory recall), tokens and
assembly latency, then (unless ``--llm dry``) ask the answering LLM and score HotpotQA EM/F1.
All methods use the same tokenizer, template, output reserve and answering LLM.

Cost: the local model is free, so ``hyp_usd_per_1k_if_hosted`` is HYPOTHETICAL: the cost of
1,000 such requests if the same tokens were billed at gpt-4o-mini list prices.

Answer format: every request gets the same extra pinned system item asking for a short
answer, identical for all methods, so EM/F1 measure the context and not the verbosity.

Outputs (``--out``): ``rows.csv`` (one row per question x budget x method), ``summary.csv`` and
``summary.md`` (method x budget means), and, with ``--estimate``, a time and hypothetical
cost estimate for a full run on the TEST split.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from assembler.assemble import assemble
from assembler.baselines import arrival_order_fill, truncate_oldest
from assembler.budget import get_policy
from assembler.compress import default_compressors
from assembler.config import get_settings
from assembler.order import get_ordering
from assembler.schema import Action, AssemblyRequest, AssemblyResult, Priority, Source, make_item
from assembler.scoring import ScoringParams, UtilityScorer
from assembler.tokenizer import Tokenizer, get_tokenizer
from eval.llm import CALL_LABEL, HYPOTHETICAL_PRICE_MODEL, PRICES, CachedLLM, make_llm
from eval.make_sessions import DATA_DIR, Session, load_sessions, load_splits
from eval.metrics import (
    cost_usd,
    exact_match,
    f1,
    memory_recall,
    paragraph_recall,
    percentile,
    sentence_recall,
)
from eval.sysmem import free_ram_gb

BUDGETS = (1000, 2000, 4000, 8000)
METHODS = ("adaptive", "static", "global", "truncate_oldest", "arrival_order_fill")
# Reference points, built from the GOLD labels, so they live here and never in assembler/:
# * oracle: the pinned items plus exactly the gold supporting paragraphs (HotpotQA's
#   "gold context" setting), an upper bound for evidence selection;
# * no_context: the pinned items only (system prompt, answer format, question), a lower
#   bound that shows how much the model answers from its own parametric knowledge.
# Both are rendered by arrival_order_fill: same tokenizer, template, labels and reserve.
ANCHORS = ("oracle", "no_context")
ALL_METHODS = METHODS + ANCHORS
ANSWER_FORMAT = (
    "When the user asks a factual question, answer with only the answer itself: a name, "
    "date, number or short phrase (yes or no for yes/no questions). Do not explain."
)
EXPECTED_OUTPUT_TOKENS = 12  # short answers; the reserve is only the ceiling
DEFAULT_LLM = "ollama:qwen2.5:3b-instruct"
DEFAULT_TOKENIZER = "hf:Qwen/Qwen2.5-3B-Instruct"
DEFAULT_NUM_CTX = 10_240  # >= max budget (8000) + output reserve; fixed so Ollama never reloads


def stratified_subsample(
    ids: Sequence[str], n: int, key: Callable[[str], str], seed: int
) -> list[str]:
    """``n`` ids keeping each stratum's share (largest remainder), chosen with
    ``Random(seed)``; the result keeps the split's own order."""
    if n >= len(ids):
        return list(ids)
    strata: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        strata[key(i)].append(i)
    quota = {k: n * len(v) / len(ids) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - take[k]), k))[: n - sum(take.values())]:
        take[k] += 1
    rng = random.Random(seed)
    chosen = {i for k in sorted(strata) for i in rng.sample(strata[k], take[k])}
    return [i for i in ids if i in chosen]


def with_answer_format(req: AssemblyRequest, tok: Tokenizer) -> AssemblyRequest:
    item = make_item(
        tok,
        id="sys-answer-format",
        source=Source.system,
        content=ANSWER_FORMAT,
        created_at=0,
        priority=Priority.pinned,
    )
    return req.model_copy(update={"items": [item, *req.items]})


Assembler = Callable[[AssemblyRequest], AssemblyResult]


def anchor_request(req: AssemblyRequest, gold_doc_ids: Sequence[str], kind: str) -> AssemblyRequest:
    """Restrict ``req`` to the pinned items (+ the gold paragraphs for ``oracle``)."""
    keep = set(gold_doc_ids) if kind == "oracle" else set()
    items = [it for it in req.items if it.priority is Priority.pinned or it.id in keep]
    return req.model_copy(update={"items": items})


def make_methods(
    tok: Tokenizer, scorer: UtilityScorer, ordering: str, compress: bool
) -> dict[str, Assembler]:
    comps = default_compressors(scorer.relevance, llm_fn=None) if compress else {}
    order = get_ordering(ordering)

    def ours(policy: str) -> Assembler:
        return lambda req: assemble(
            req,
            tok,
            get_policy(policy),
            scorer=scorer,
            compressors=comps,
            ordering=order,
            trace_store=None,
        )

    return {
        "adaptive": ours("adaptive"),
        "static": ours("static"),
        "global": ours("global"),
        "truncate_oldest": lambda req: truncate_oldest(req, tok, trace_store=None),
        "arrival_order_fill": lambda req: arrival_order_fill(req, tok, trace_store=None),
        # anchors receive a request already restricted by anchor_request()
        "oracle": lambda req: arrival_order_fill(req, tok, trace_store=None),
        "no_context": lambda req: arrival_order_fill(req, tok, trace_store=None),
    }


def evaluate(
    sessions: Sequence[Session],
    budgets: Sequence[int],
    methods: Sequence[str],
    tok: Tokenizer,
    assemblers: dict[str, Assembler],
    llm: CachedLLM,
    workers: int,
    model_window: int | None = None,
    anchor_budgets: Sequence[int] | None = None,
    log_every: int = 0,
    *,
    by_budget: bool = True,
    checkpoint: Path | None = None,
    stop_at: datetime | None = None,
    deadline_budgets: Sequence[int] = (),
    max_consecutive_failures: int = 3,
    min_free_gb: float | None = None,
    low_ram_calls: int = 3,
    free_ram: Callable[[], float | None] = free_ram_gb,
    reset_every: int | None = None,
    reset_on_low_ram: bool = False,
    status: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Assemble everything, then ask the LLM.

    * ``anchor_budgets``: run the oracle / no_context anchors only at these budgets.
    * ``by_budget``: LLM calls go budget by budget (all of 1k, then 2k, ...), so a run that
      stops early has complete small-budget cells instead of a few complete questions.
    * ``checkpoint``: rewrite this rows.csv every ``log_every`` calls and at the end, so a
      stopped run leaves usable results (rows without an answer simply have no ``f1``).
    * ``stop_at`` + ``deadline_budgets``: once the clock passes ``stop_at``, stop if the
      next call is still at one of those budgets (the agreed fallback rule).
    * ``max_consecutive_failures``: stop after this many calls in a row fail even after
      their retries (e.g. the machine is out of memory), instead of burning through the
      remaining questions as failures. Failed calls are not cached, so a re-run retries them.
    * ``min_free_gb``: after each call read the available RAM; once it has been below this
      for ``low_ram_calls`` calls in a row, stop before the next call (clean: no call is in
      flight, so no half-written cache file). Under memory pressure local inference crawls
      instead of failing, so the failure rule alone would not catch it.
    * ``reset_every``: after every this many NEW (uncached) LLM calls, between calls, ask the
      client for a preventive server reset (Ollama: unload the model; see
      :func:`eval.llm.reset_ollama`). Cache hits do not count.
    * ``reset_on_low_ram`` (with ``min_free_gb``): the first time free RAM reads below
      ``min_free_gb``, reset the server (between calls) instead of counting it; stop only if
      RAM then stays low for ``low_ram_calls`` calls. Once RAM recovers, a later dip gets a
      fresh reset. (Ollama's server grows ~0.1 GB per answer on this laptop.)
    * ``status`` (out): ``stopped`` = "complete" | "deadline" | "failures" | "low_ram", and
      counts.
    """
    rows: list[dict[str, Any]] = []
    jobs = []
    num_ctx = getattr(llm.llm, "num_ctx", None)
    for s in sessions:
        base = with_answer_format(s.request, tok)
        if model_window is not None:
            base = base.model_copy(update={"model_window": model_window})
        for budget in budgets:
            req = base.model_copy(update={"budget": budget})
            for m in methods:
                if m in ANCHORS and anchor_budgets is not None and budget not in anchor_budgets:
                    continue
                mreq = anchor_request(req, s.gold.gold_doc_ids, m) if m in ANCHORS else req
                t0 = time.perf_counter()
                r = assemblers[m](mreq)
                wall = (time.perf_counter() - t0) * 1000
                g = s.gold
                rows.append(
                    {
                        "hotpot_id": g.hotpot_id,
                        "qtype": g.type,
                        "session_type": g.session_type,
                        "budget": budget,
                        "method": m,
                        "used_tokens": r.used_tokens,
                        "reserved_output": r.reserved_output,
                        "paragraph_recall": paragraph_recall(r, g.gold_doc_ids),
                        "sentence_recall": sentence_recall(r, g.supporting_sentences),
                        "memory_recall": memory_recall(r, g.relevant_memory_ids),
                        "n_compressed": sum(d.action is Action.compressed for d in r.decisions),
                        "latency_ms": r.latency_ms,
                        "wall_ms": wall,
                        **{f"tok_{src.value}": n for src, n in r.per_source_tokens.items()},
                        "answer": g.answer,
                    }
                )
                jobs.append((len(rows) - 1, r))

    for _i, r in jobs:  # checked up front: never send a prompt Ollama would truncate
        if num_ctx is not None and r.used_tokens + r.reserved_output > num_ctx:
            raise RuntimeError(f"prompt + reserve exceeds num_ctx={num_ctx}: Ollama would truncate")
    if by_budget:
        jobs.sort(key=lambda j: (rows[j[0]]["budget"], j[0]))  # stable: question order kept

    def label(i: int) -> str:
        row = rows[i]
        return f"{row['hotpot_id']} budget={row['budget']} method={row['method']}"

    def ask(job: tuple[int, AssemblyResult]) -> tuple[int, Any]:
        i, r = job
        CALL_LABEL.set(label(i))
        try:
            return i, llm.complete(r.messages, r.reserved_output)
        except Exception as exc:  # retries exhausted (already logged per attempt)
            print(f"[failed] {label(i)}: {type(exc).__name__}: {exc}", flush=True)
            return i, None

    def record(i: int, out: Any) -> None:
        row = rows[i]
        row["prediction"] = out.text.strip()
        row["prompt_tokens_billed"] = out.prompt_tokens
        row["output_tokens"] = out.output_tokens
        row["llm_ms"] = out.llm_ms
        if llm.name != "dry":
            row["em"] = exact_match(row["prediction"], row["answer"])
            row["f1"] = f1(row["prediction"], row["answer"])

    total = Counter(rows[i]["budget"] for i, _ in jobs)
    answered: Counter[int] = Counter()

    def progress(done: int) -> None:
        el = time.perf_counter() - t_llm
        eta = el / done * (len(jobs) - done) if done else float("nan")
        per = " ".join(f"{b // 1000}k {answered[b]}/{total[b]}" for b in sorted(total))
        print(
            f"[llm] {done}/{len(jobs)} calls, {el / 60:.1f} min elapsed, ETA {eta / 3600:.1f} h "
            f"(calls={llm.calls} cache_hits={llm.hits}) | {per}",
            flush=True,
        )
        if checkpoint is not None:
            write_csv(rows, checkpoint)

    stopped, failures, n_failed, low = "complete", 0, 0, 0
    next_reset = llm.calls + reset_every if reset_every else None
    reset_armed = reset_on_low_ram
    deadline = set(deadline_budgets)
    t_llm = time.perf_counter()
    done = 0
    if workers <= 1:
        for job in jobs:
            if stop_at is not None and datetime.now() >= stop_at:
                if rows[job[0]]["budget"] in deadline:
                    stopped = "deadline"
                    print(f"[deadline] {stop_at:%Y-%m-%d %H:%M} passed with budgets "
                          f"{sorted(deadline)} unfinished: stopping", flush=True)  # fmt: skip
                    break
            i, out = ask(job)
            done += 1
            if out is None:
                failures += 1
                n_failed += 1
                if failures >= max_consecutive_failures:
                    stopped = "failures"
                    print(f"[abort] {failures} consecutive failed calls: stopping "
                          "(re-run the same command to resume)", flush=True)  # fmt: skip
                    break
            else:
                failures = 0
                answered[rows[i]["budget"]] += 1
                record(i, out)
            if log_every and done % log_every == 0:
                progress(done)
            if next_reset is not None and llm.calls >= next_reset and done < len(jobs):
                llm.reset(f"every {reset_every} new calls (at {llm.calls})")
                next_reset = llm.calls + reset_every
            if min_free_gb is not None and done < len(jobs):
                ram = free_ram()
                is_low = ram is not None and ram < min_free_gb
                if is_low and reset_armed:
                    reset_armed = False
                    if llm.reset(f"free RAM {ram:.2f} GB < {min_free_gb} GB"):
                        if next_reset is not None:
                            next_reset = llm.calls + (reset_every or 0)
                        continue
                if not is_low:
                    reset_armed = reset_on_low_ram
                low = low + 1 if is_low else 0
                if low >= low_ram_calls:
                    stopped = "low_ram"
                    print(f"[lowram] free RAM {ram:.2f} GB < {min_free_gb} GB for {low} calls in "
                          "a row: stopping cleanly (free memory, then re-run the same command "
                          "to resume)", flush=True)  # fmt: skip
                    break
    else:  # parallel (hosted APIs): no deadline / failure / low-RAM stop
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, out in pool.map(ask, jobs):
                done += 1
                if out is None:
                    n_failed += 1
                    continue
                answered[rows[i]["budget"]] += 1
                record(i, out)
                if log_every and done % log_every == 0:
                    progress(done)
    if log_every:
        progress(done)
    elif checkpoint is not None:
        write_csv(rows, checkpoint)
    if status is not None:
        status.update(stopped=stopped, calls_done=done, calls_total=len(jobs), failed=n_failed)
    return rows


def summarize(rows: list[dict[str, Any]], price: tuple[float, float]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["budget"])].append(r)
    out = []
    for (m, b), rs in sorted(
        groups.items(), key=lambda kv: (ALL_METHODS.index(kv[0][0]), kv[0][1])
    ):
        lat = [r["latency_ms"] for r in rs]
        prompt = statistics.mean(r["used_tokens"] for r in rs)
        row = {
            "method": m,
            "budget": b,
            "n": len(rs),
            "paragraph_recall": round(statistics.mean(r["paragraph_recall"] for r in rs), 3),
            "sentence_recall": round(statistics.mean(r["sentence_recall"] for r in rs), 3),
            "memory_recall": round(statistics.mean(r["memory_recall"] for r in rs), 3),
            "prompt_tokens": round(prompt),
            "latency_p50_ms": round(percentile(lat, 50), 1),
            "latency_p95_ms": round(percentile(lat, 95), 1),
            # HYPOTHETICAL: the local model is free; this prices the same tokens at the list
            # prices of a hosted model (gpt-4o-mini by default)
            "hyp_usd_per_1k_if_hosted": round(
                1000 * cost_usd(int(prompt), EXPECTED_OUTPUT_TOKENS, *price), 3
            ),
        }
        scored = [r for r in rs if "f1" in r]  # a stopped run answers only part of a cell
        if scored:
            row["n_answered"] = len(scored)
            row["em"] = round(statistics.mean(r["em"] for r in scored), 3)
            row["f1"] = round(statistics.mean(r["f1"] for r in scored), 3)
        llm_ms = [r["llm_ms"] for r in rs if r.get("llm_ms") is not None]
        if llm_ms:
            row["llm_mean_ms"] = round(statistics.mean(llm_ms))
            row["llm_p95_ms"] = round(percentile(llm_ms, 95))
        out.append(row)
    return out


def to_markdown(rows: list[dict[str, Any]]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def estimate_full_run(
    summary: list[dict[str, Any]],
    n_questions: int,
    price: tuple[float, float],
    reserve_mean: float,
    workers: int = 1,
) -> dict[str, Any]:
    """Scale the measured mean prompt size (and, if measured, mean LLM time) per
    (method, budget) to ``n_questions``. Costs are hypothetical hosted prices."""
    calls = n_questions * len(summary)
    prompt_tokens = sum(r["prompt_tokens"] for r in summary) * n_questions
    expected = cost_usd(prompt_tokens, calls * EXPECTED_OUTPUT_TOKENS, *price)
    ceiling = cost_usd(prompt_tokens, int(calls * reserve_mean), *price)
    est: dict[str, Any] = {
        "questions": n_questions,
        "llm_calls": calls,
        "prompt_tokens": prompt_tokens,
        "hyp_usd_if_hosted": round(expected, 2),
        "hyp_usd_ceiling_if_every_answer_hits_the_reserve": round(ceiling, 2),
        "hyp_price_per_mtok_in_out": price,
    }
    if all("llm_mean_ms" in r for r in summary):
        ms = sum(r["llm_mean_ms"] for r in summary) * n_questions / max(1, workers)
        est["llm_hours_wall"] = round(ms / 3.6e6, 2)
    return est


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--n", type=int, default=None, help="first n questions of the split")
    ap.add_argument(
        "--sample",
        type=int,
        default=None,
        help="seeded subsample of n questions, stratified by question type x session type",
    )
    ap.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=ALL_METHODS)
    ap.add_argument(
        "--anchor-budgets",
        type=int,
        nargs="+",
        default=None,
        help="budgets at which oracle / no_context run (default: all)",
    )
    ap.add_argument("--llm-cache", type=Path, default=None, help="default: CACHE_DIR/llm")
    ap.add_argument("--log-every", type=int, default=20, help="LLM progress line every k calls")
    ap.add_argument(
        "--stop-at",
        type=datetime.fromisoformat,
        default=None,
        help="e.g. 2026-11-26T21:00: after this, stop if --deadline-budgets are unfinished",
    )
    ap.add_argument("--deadline-budgets", type=int, nargs="+", default=[])
    ap.add_argument(
        "--min-free-gb",
        type=float,
        default=None,
        help="stop cleanly if free RAM stays below this for 3 calls in a row (e.g. 1.0)",
    )
    ap.add_argument(
        "--reset-every",
        type=int,
        default=None,
        help="unload the Ollama model every N new calls, between calls (e.g. 100)",
    )
    ap.add_argument(
        "--reset-on-low-ram",
        action="store_true",
        help="with --min-free-gb: unload the Ollama model before stopping for low RAM",
    )
    ap.add_argument(
        "--ids-file", type=Path, default=None, help="JSON list of hotpot ids to run (after split)"
    )
    ap.add_argument(
        "--llm", default=DEFAULT_LLM, help="dry | ollama:<model> | openai:<m> | anthropic:<m>"
    )
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="must match the LLM")
    ap.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="Ollama context")
    ap.add_argument("--ordering", default="edges")
    ap.add_argument("--no-compression", action="store_true")
    ap.add_argument(
        "--price-in", type=float, default=None, help="hypothetical USD per M input tokens"
    )
    ap.add_argument("--price-out", type=float, default=None)
    ap.add_argument("--estimate", action="store_true", help="also estimate a full TEST run")
    ap.add_argument("--workers", type=int, default=1, help="parallel LLM calls (1 for local)")
    ap.add_argument("--sessions", type=Path, default=DATA_DIR / "sessions.jsonl")
    ap.add_argument("--out", type=Path, default=Path("results/eval"))
    args = ap.parse_args(argv)

    settings = get_settings()
    tok = get_tokenizer(args.tokenizer)
    by_id = {s.gold.hotpot_id: s for s in load_sessions(args.sessions, tok)}
    split = load_splits()
    ids = split[args.split][: args.n] if args.n else split[args.split]
    (args.out).mkdir(parents=True, exist_ok=True)
    if args.sample:
        g = {i: by_id[i].gold for i in ids}
        ids = stratified_subsample(
            ids, args.sample, lambda i: f"{g[i].type}/{g[i].session_type}", settings.SEED
        )
    if args.ids_file:
        keep = set(json.loads(args.ids_file.read_text(encoding="utf-8")))
        ids = [i for i in ids if i in keep]
    sessions = [by_id[i] for i in ids]
    scorer = ScoringParams().build(settings.CACHE_DIR)
    llm = make_llm(args.llm, args.llm_cache or settings.CACHE_DIR / "llm", num_ctx=args.num_ctx)
    window = args.num_ctx if args.llm.startswith("ollama:") else None
    price = PRICES[HYPOTHETICAL_PRICE_MODEL]
    price = (args.price_in or price[0], args.price_out or price[1])

    assemblers = make_methods(tok, scorer, args.ordering, not args.no_compression)
    t0 = time.perf_counter()
    status: dict[str, Any] = {}
    rows = evaluate(
        sessions,
        args.budgets,
        args.methods,
        tok,
        assemblers,
        llm,
        args.workers,
        window,
        anchor_budgets=args.anchor_budgets,
        log_every=args.log_every if llm.name != "dry" else 0,
        checkpoint=args.out / "rows.csv" if llm.name != "dry" else None,
        stop_at=args.stop_at,
        deadline_budgets=args.deadline_budgets,
        min_free_gb=args.min_free_gb,
        reset_every=args.reset_every,
        reset_on_low_ram=args.reset_on_low_ram,
        status=status,
    )
    summary = summarize(rows, price)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "rows.csv")
    write_csv(summary, args.out / "summary.csv")
    md = to_markdown(summary)
    (args.out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(
        f"{len(rows)} assemblies in {time.perf_counter() - t0:.1f}s; llm={llm.name} "
        f"tokenizer={tok.name} calls={llm.calls} cache_hits={llm.hits}"
    )
    timed = [r["llm_ms"] for r in rows if r.get("llm_ms") is not None]
    if timed:
        print(
            f"LLM time per call: mean {statistics.mean(timed) / 1000:.2f}s, "
            f"p50 {percentile(timed, 50) / 1000:.2f}s, p95 {percentile(timed, 95) / 1000:.2f}s"
        )
    billed = [r for r in rows if r.get("prompt_tokens_billed")]
    if billed:
        same = sum(r["prompt_tokens_billed"] == r["used_tokens"] for r in billed)
        print(f"Ollama prompt_eval_count == assembler used_tokens: {same}/{len(billed)} calls")
    if status:
        print(f"run status: {status}")
    if args.estimate:
        reserve = statistics.mean(r["reserved_output"] for r in rows)
        lines = []
        for n in sorted({len(split["test"]), 300}, reverse=True):
            est = estimate_full_run(summary, n, price, reserve, args.workers)
            lines.append(str(est))
            print(f"TEST estimate ({n} questions):", est)
        (args.out / "estimate.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if status.get("stopped", "complete") == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
