"""M9 ablations: where the evidence sits (4k) and how items are compressed (1k).

    python -m eval.ablations run --min-free-gb 1.0     # LLM part, 2 x 30 questions (cached)
    python -m eval.ablations recall                     # no LLM, all 500 TEST questions
    python -m eval.ablations report                     # -> results/ablations.md

Both experiments use the shipped default policy (``adaptive``) and everything else exactly
as in the M8 F1 run (tokenizer, scorer, template, answer format, num_ctx), so the reference
condition of each is a cache hit on the M8 answers. LLM calls go through
:func:`eval.run_eval.evaluate`: the same disk cache, 180 s timeout, 2 retries, stop after 3
failed calls in a row, and the free-RAM guard. The Ollama model is unloaded (preventive
reset, :func:`eval.llm.reset_ollama`) after each phase and whenever free RAM drops below
the guard's threshold; the run stops only if RAM stays low after a reset.

**Ordering probe (4k).** 30 TEST questions from the M8 F1 subset (seed 42, stratified by
question type x session type) whose two gold paragraphs are both kept by ``adaptive`` at 4k.
Only the order *inside the evidence block* changes. The non-gold paragraphs keep one fixed
order (best first); the gold pair (best first) is put at the start, in the middle or at the
end of it. ``edges`` is the shipped order (best first, second best last). The set of kept
items is checked to be identical across conditions. The gold labels are used here, in
eval/, never in assembler/.

**Compression ablation (1k).** 30 TEST questions from the same subset (seed 42, stratified).
Conditions (only the compressor registry changes):
* ``drop_only``: no compression at all; an item that does not fit is dropped;
* ``truncate``: every mode is served by head-keeping truncation at sentence boundaries;
* ``extractive``: the shipped default (JSON for tools, extractive sentences otherwise,
  truncation as the fallback);
* ``extractive_summary``: the default plus LLM summarisation of history older than 10 turns
  (qwen2.5:3b, the answering model, 256 output tokens, cached).

**Recall-only versions (all 500 TEST questions, no LLM).** Compression: gold-paragraph,
supporting-sentence and memory recall at 1k for ``drop_only``, ``truncate`` and
``extractive`` (summaries need the LLM, so ``extractive_summary`` is on the 30 only).
Ordering cannot change recall (the same items are kept), so its 500-question version
reports where the shipped ``edges`` order actually puts the gold paragraphs.

**Paired tests.** Every comparison is paired by question: mean difference with a percentile
bootstrap 95% CI (2,000 resamples, seed 42) and an exact two-sided sign test on the
questions whose scores differ. No multiple-comparison correction; with n=30, only large
effects can be detected.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

from assembler.assemble import assemble
from assembler.budget import get_policy
from assembler.compress import Compressor, TruncateCompressor, default_compressors
from assembler.config import get_settings
from assembler.order import EdgesOrdering, Entry, _best_first
from assembler.schema import Action, AssemblyRequest, AssemblyResult, CompressionMode, Source
from assembler.scoring import ScoringParams, UtilityScorer
from assembler.tokenizer import Tokenizer, get_tokenizer
from eval.llm import CALL_LABEL, CachedLLM, make_llm, summarizer_fn
from eval.make_sessions import DATA_DIR, Session, load_sessions, load_splits
from eval.metrics import included_ids, paragraph_recall
from eval.report import bootstrap_ci, fmt_ci
from eval.run_eval import (
    DEFAULT_LLM,
    DEFAULT_NUM_CTX,
    DEFAULT_TOKENIZER,
    Assembler,
    evaluate,
    stratified_subsample,
    with_answer_format,
    write_csv,
)
from eval.sysmem import free_ram_gb

POLICY = "adaptive"
ORDER_BUDGET = 4000
COMPRESS_BUDGET = 1000
SUMMARY_BUDGET = 2000
SUMMARY_CONDITIONS = ("extractive", "extractive_summary")
DIFF_CONDITIONS = ("truncate", "extractive")
SOURCES = ("system", "memory", "tool", "retrieval", "history", "user_turn")
N_QUESTIONS = 30
F1_SUBSET = 100  # the M8 F1 subset these questions come from
ORDER_CONDITIONS = ("edges", "gold_start", "gold_middle", "gold_end")
COMPRESS_CONDITIONS = ("drop_only", "truncate", "extractive", "extractive_summary")
RECALL_COMPRESS_CONDITIONS = ("drop_only", "truncate", "extractive")
OUT = Path("results/m9")


# --- ordering -------------------------------------------------------------------------


class GoldPlacement(EdgesOrdering):
    """The shipped layout, except inside the evidence block: the gold paragraphs (best
    first) go to the start, the middle or the end of the non-gold ones (best first)."""

    name: ClassVar[str] = "gold_placement"

    def __init__(self, where: str, gold_ids: Sequence[str]) -> None:
        assert where in ("start", "middle", "end")
        self.where = where
        self.gold = set(gold_ids)

    def within(self, source: Source, entries: Sequence[Entry]) -> list[Entry]:
        if source is not Source.retrieval:
            return super().within(source, entries)
        gold = _best_first([e for e in entries if e.original_id in self.gold])
        rest = _best_first([e for e in entries if e.original_id not in self.gold])
        k = {"start": 0, "middle": len(rest) // 2, "end": len(rest)}[self.where]
        return rest[:k] + gold + rest[k:]


def evidence_positions(result: AssemblyResult, gold_ids: Sequence[str]) -> tuple[int, list[int]]:
    """(size of the evidence block, 0-based positions of the gold paragraphs inside it)."""
    ev = sorted(
        (
            d
            for d in result.decisions
            if d.source is Source.retrieval
            and d.action is not Action.dropped
            and d.position is not None
        ),
        key=lambda d: d.position or 0,
    )
    gold = set(gold_ids)
    return len(ev), [k for k, d in enumerate(ev) if d.item_id in gold]


def position_class(n: int, pos: Sequence[int]) -> str:
    """How the gold pair sits in an evidence block of n items."""
    if len(pos) < 2:
        return "not both kept"
    ends = sum(p in (0, n - 1) for p in pos)
    return {2: "both at the edges", 1: "one edge, one inside", 0: "both inside"}[ends]


# --- compression ----------------------------------------------------------------------


class LowRamStop(RuntimeError):
    """Raised between summary calls when free RAM stays low after a reset (clean stop:
    no call is in flight; finished summaries are cached)."""


def guarded_summarizer(
    llm: CachedLLM,
    min_free_gb: float | None,
    low_calls: int = 3,
    free_ram: Callable[[], float | None] = free_ram_gb,
) -> Callable[[str], str]:
    """``summarizer_fn(llm)`` with the eval's free-RAM rule applied BEFORE every summary
    call that reaches the model (the summary disk cache answers repeats before this runs):
    the first low reading resets the server; ``low_calls`` low readings in a row after that
    raise :class:`LowRamStop`. Same ``.name`` (cache key) as the unguarded function."""
    inner = summarizer_fn(llm)
    state = {"armed": True, "low": 0}

    def fn(prompt: str) -> str:
        if min_free_gb is not None:
            ram = free_ram()
            is_low = ram is not None and ram < min_free_gb
            if is_low and state["armed"]:
                state["armed"] = False
                if llm.reset(f"before a summary call: free RAM {ram:.2f} GB < {min_free_gb} GB"):
                    ram = free_ram()
                    is_low = ram is not None and ram < min_free_gb
            if is_low:
                state["low"] += 1
                if state["low"] >= low_calls:
                    raise LowRamStop(
                        f"free RAM {ram:.2f} GB < {min_free_gb} GB before "
                        f"{state['low']} summary calls in a row"
                    )
            else:
                state["armed"], state["low"] = True, 0
        return inner(prompt)

    fn.name = inner.name  # type: ignore[attr-defined]
    return fn


def compressor_sets(
    scorer: UtilityScorer, llm: CachedLLM | None, min_free_gb: float | None = None
) -> dict[str, dict]:
    head = TruncateCompressor("head")
    trunc: dict[CompressionMode, Compressor] = {m: head for m in CompressionMode}
    trunc.pop(CompressionMode.summarize)  # single turns are truncated by the packer anyway
    out: dict[str, dict] = {
        "drop_only": {},
        "truncate": trunc,
        "extractive": default_compressors(scorer.relevance, llm_fn=None),
    }
    if llm is not None:
        out["extractive_summary"] = default_compressors(
            scorer.relevance, llm_fn=guarded_summarizer(llm, min_free_gb)
        )
    return out


# --- shared ---------------------------------------------------------------------------


Stash = dict[tuple[str, str], AssemblyResult]  # (request_id, condition) -> result


def stashing(name: str, fn: Assembler, stash: Stash) -> Assembler:
    def run(req: AssemblyRequest) -> AssemblyResult:
        CALL_LABEL.set(f"assemble {req.request_id} {name}")  # labels summary calls
        r = fn(req)
        stash[(req.request_id, name)] = r
        return r

    return run


def ours(tok: Tokenizer, scorer: UtilityScorer, **kw: Any) -> Assembler:
    return lambda req: assemble(req, tok, get_policy(POLICY), scorer=scorer, trace_store=None, **kw)


def pick(sessions: dict[str, Session], ids: Sequence[str], n: int, seed: int) -> list[str]:
    def key(i: str) -> str:
        return f"{sessions[i].gold.type}/{sessions[i].gold.session_type}"

    return stratified_subsample(ids, n, key, seed)


def setup(
    llm_spec: str,
) -> tuple[Any, Tokenizer, dict[str, Session], list[str], UtilityScorer, CachedLLM]:  # noqa: E501
    settings = get_settings()
    tok = get_tokenizer(DEFAULT_TOKENIZER)
    by_id = {s.gold.hotpot_id: s for s in load_sessions(DATA_DIR / "sessions.jsonl", tok)}
    test = load_splits()["test"]
    scorer = ScoringParams().build(settings.CACHE_DIR)
    llm = make_llm(llm_spec, settings.CACHE_DIR / "llm", num_ctx=DEFAULT_NUM_CTX)
    return settings, tok, by_id, test, scorer, llm


def both_gold_kept_at_4k(
    tok: Tokenizer, scorer: UtilityScorer, sessions: Sequence[Session]
) -> list[str]:
    fn = ours(
        tok, scorer, compressors=default_compressors(scorer.relevance), ordering=EdgesOrdering()
    )
    keep = []
    for s in sessions:
        req = with_answer_format(s.request, tok).model_copy(
            update={"budget": ORDER_BUDGET, "model_window": DEFAULT_NUM_CTX}
        )
        if paragraph_recall(fn(req), s.gold.gold_doc_ids) == 1.0:
            keep.append(s.gold.hotpot_id)
    return keep


def add_extras(
    rows: list[dict[str, Any]], stash: Stash, sessions: dict[str, Session], budget: int
) -> None:
    """Attach gold positions and the kept-id set to each row (rows follow evaluate's order:
    session, then condition)."""
    by_hid = {s.gold.hotpot_id: s for s in sessions.values()}
    for r in rows:
        s = by_hid[r["hotpot_id"]]
        res = stash[(s.request.request_id, r["method"])]
        n, pos = evidence_positions(res, s.gold.gold_doc_ids)
        r["evidence_n"] = n
        r["gold_pos"] = " ".join(map(str, pos))
        r["kept_ids"] = " ".join(
            sorted(d.item_id for d in res.decisions if d.action is not Action.dropped)
        )
        r["n_summaries"] = res.prompt_text.count("Conversation summary:")
        g = s.gold
        if g.session_type == "follow_up":
            inc = included_ids(res)
            r["setup_turns_kept"] = sum(t in inc for t in g.follow_up_turn_ids)
            ent = (g.follow_up_entity or "").lower()
            r["entity_in_prompt"] = int(bool(ent) and ent in res.prompt_text.lower())
        r["budget"] = budget


# --- commands -------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    settings, tok, by_id, test, scorer, llm = setup(args.llm)
    subset = pick(by_id, test, F1_SUBSET, settings.SEED)  # == the M8 F1 subset
    args.out.mkdir(parents=True, exist_ok=True)
    common = dict(
        log_every=10,
        min_free_gb=args.min_free_gb,
        reset_on_low_ram=True,
    )
    status_all: dict[str, Any] = {}

    if "order" in args.which:
        pool = both_gold_kept_at_4k(tok, scorer, [by_id[i] for i in subset])
        ids = pick(by_id, pool, N_QUESTIONS, settings.SEED)
        gold = {by_id[i].request.request_id: by_id[i].gold.gold_doc_ids for i in ids}
        comps = default_compressors(scorer.relevance)
        stash: Stash = {}

        def placed(where: str) -> Assembler:
            return lambda req: ours(
                tok, scorer, compressors=comps, ordering=GoldPlacement(where, gold[req.request_id])
            )(req)

        fns = {
            "edges": ours(tok, scorer, compressors=comps, ordering=EdgesOrdering()),
            "gold_start": placed("start"),
            "gold_middle": placed("middle"),
            "gold_end": placed("end"),
        }
        assemblers = {k: stashing(k, f, stash) for k, f in fns.items()}
        print(f"[order] {len(pool)}/{len(subset)} subset questions keep both gold at 4k; "
              f"probing {len(ids)}", flush=True)  # fmt: skip
        st: dict[str, Any] = {}
        rows = evaluate(
            [by_id[i] for i in ids], [ORDER_BUDGET], list(ORDER_CONDITIONS), tok, assemblers,
            llm, 1, DEFAULT_NUM_CTX, checkpoint=args.out / "order_rows.csv", status=st, **common,
        )  # fmt: skip
        add_extras(rows, stash, {by_id[i].request.request_id: by_id[i] for i in ids}, ORDER_BUDGET)
        write_csv(rows, args.out / "order_rows.csv")
        print(f"[order] run status: {st}", flush=True)
        status_all["order"] = st
        if st.get("stopped") != "complete":
            print(f"run status: {status_all}", flush=True)
            return 1
        llm.reset("after the ordering phase")

    if "compress" in args.which:
        ids = pick(by_id, subset, N_QUESTIONS, settings.SEED)
        sets = compressor_sets(scorer, llm, args.min_free_gb)
        stash = {}
        assemblers = {
            k: stashing(k, ours(tok, scorer, compressors=v, ordering=EdgesOrdering()), stash)
            for k, v in sets.items()
        }
        print(f"[compress] {len(ids)} questions x {len(sets)} conditions at 1k "
              "(summaries are made while assembling)", flush=True)  # fmt: skip
        st = {}
        try:
            rows = evaluate(
                [by_id[i] for i in ids], [COMPRESS_BUDGET], list(COMPRESS_CONDITIONS), tok,
                assemblers, llm, 1, DEFAULT_NUM_CTX, checkpoint=args.out / "compress_rows.csv",
                status=st, **common,
            )  # fmt: skip
        except LowRamStop as exc:
            return low_ram_exit("compress", exc, status_all)
        add_extras(
            rows, stash, {by_id[i].request.request_id: by_id[i] for i in ids}, COMPRESS_BUDGET
        )
        write_csv(rows, args.out / "compress_rows.csv")
        print(f"[compress] run status: {st}", flush=True)
        status_all["compress"] = st
        if st.get("stopped") != "complete":
            print(f"run status: {status_all}", flush=True)
            return 1
        llm.reset("after the compression phase")

    if "summary" in args.which:
        follow = [i for i in test if by_id[i].gold.session_type == "follow_up"]
        ids = pick(by_id, follow, N_QUESTIONS, settings.SEED)
        sets = compressor_sets(scorer, llm, args.min_free_gb)
        stash = {}
        assemblers = {
            k: stashing(k, ours(tok, scorer, compressors=sets[k], ordering=EdgesOrdering()), stash)
            for k in SUMMARY_CONDITIONS
        }
        print(
            f"[summary] {len(ids)} of {len(follow)} follow-up TEST questions x "
            f"{len(SUMMARY_CONDITIONS)} conditions at 2k",
            flush=True,
        )
        st = {}
        try:
            rows = evaluate(
                [by_id[i] for i in ids], [SUMMARY_BUDGET], list(SUMMARY_CONDITIONS), tok,
                assemblers, llm, 1, DEFAULT_NUM_CTX, checkpoint=args.out / "summary_rows.csv",
                status=st, **common,
            )  # fmt: skip
        except LowRamStop as exc:
            return low_ram_exit("summary", exc, status_all)
        add_extras(
            rows, stash, {by_id[i].request.request_id: by_id[i] for i in ids}, SUMMARY_BUDGET
        )
        write_csv(rows, args.out / "summary_rows.csv")
        print(f"[summary] run status: {st}", flush=True)
        status_all["summary"] = st
        if st.get("stopped") == "complete":
            llm.reset("after the summary phase")
    print(f"run status: {status_all}", flush=True)
    return 0 if all(v.get("stopped") == "complete" for v in status_all.values()) else 1


def low_ram_exit(phase: str, exc: Exception, status_all: dict[str, Any]) -> int:
    print(
        f"[lowram] {phase}: {exc}: stopping cleanly between summary calls "
        "(re-run the same command to resume from the caches)",
        flush=True,
    )
    status_all[phase] = {"stopped": "low_ram"}
    print(f"run status: {status_all}", flush=True)
    return 1


def span_text(res: AssemblyResult, item_id: str) -> str:
    """The rendered content of one item (without its ``[id] label:`` prefix)."""
    for sp in res.spans:
        if sp.item_id == item_id or sp.item_id.split("~")[0] == item_id:
            text = res.prompt_text[sp.start : sp.end]
            return text.split(":", 1)[1].strip() if ":" in text else text
    return ""


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def manifest_rows(res: AssemblyResult, hid: str, cond: str) -> list[dict[str, Any]]:
    """One row per source: tokens in the prompt and kept / compressed / dropped counts,
    plus, for compressed tool items, how many are still valid JSON."""
    out = []
    for src in SOURCES:
        ds = [d for d in res.decisions if d.source.value == src]
        comp = [d for d in ds if d.action is Action.compressed]
        row: dict[str, Any] = {
            "hotpot_id": hid,
            "method": cond,
            "source": src,
            "tokens": res.per_source_tokens.get(Source(src), 0),
            "n_kept": sum(d.action is Action.kept for d in ds),
            "n_compressed": len(comp),
            "n_dropped": sum(d.action is Action.dropped for d in ds),
            "compressed_tokens": sum(d.final_tokens for d in comp),
        }
        if src == "tool":
            row["tool_compressed_valid_json"] = sum(
                _is_json(span_text(res, d.item_id)) for d in comp
            )
        out.append(row)
    return out


def cmd_diff(args: argparse.Namespace) -> int:
    """No LLM: for the 30 compression-ablation questions, the manifests of ``truncate``
    and ``extractive`` at 1k, per source (tokens, kept / compressed / dropped)."""
    settings, tok, by_id, test, scorer, llm = setup("dry")
    subset = pick(by_id, test, F1_SUBSET, settings.SEED)
    ids = pick(by_id, subset, N_QUESTIONS, settings.SEED)  # == the compression questions
    sets = compressor_sets(scorer, None)
    rows: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    for i in ids:
        s = by_id[i]
        req = with_answer_format(s.request, tok).model_copy(
            update={"budget": COMPRESS_BUDGET, "model_window": DEFAULT_NUM_CTX}
        )
        res = {
            c: ours(tok, scorer, compressors=sets[c], ordering=EdgesOrdering())(req)
            for c in DIFF_CONDITIONS
        }
        for c in DIFF_CONDITIONS:
            rows += manifest_rows(res[c], i, c)
        acts = {c: {d.item_id: d for d in res[c].decisions} for c in DIFF_CONDITIONS}
        for iid in sorted(acts["truncate"]):
            a, b = acts["truncate"][iid], acts["extractive"].get(iid)
            if b is None or a.action != b.action or a.final_tokens != b.final_tokens:
                items.append(
                    {
                        "hotpot_id": i,
                        "item_id": iid,
                        "source": a.source.value,
                        "truncate": f"{a.action.value}:{a.final_tokens}",
                        "extractive": f"{b.action.value}:{b.final_tokens}" if b else "-",
                    }
                )
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "compress_diff_rows.csv")
    write_csv(items, args.out / "compress_diff_items.csv")
    print(
        f"wrote {args.out}/compress_diff_rows.csv ({len(rows)}) and compress_diff_items.csv "
        f"({len(items)} differing item decisions)"
    )
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    settings, tok, by_id, test, scorer, llm = setup("dry")
    sessions = [by_id[i] for i in test]
    args.out.mkdir(parents=True, exist_ok=True)
    sets = compressor_sets(scorer, None)
    stash: Stash = {}
    assemblers = {
        k: stashing(k, ours(tok, scorer, compressors=sets[k], ordering=EdgesOrdering()), stash)
        for k in RECALL_COMPRESS_CONDITIONS
    }
    rows = evaluate(sessions, [COMPRESS_BUDGET], list(RECALL_COMPRESS_CONDITIONS), tok,
                    assemblers, llm, 1, DEFAULT_NUM_CTX)  # fmt: skip
    write_csv(rows, args.out / "compress_recall_rows.csv")
    stash = {}
    edges = {"edges": stashing("edges", ours(tok, scorer, ordering=EdgesOrdering(),
                                             compressors=default_compressors(scorer.relevance)),
                               stash)}  # fmt: skip
    rows = evaluate(sessions, [ORDER_BUDGET], ["edges"], tok, edges, llm, 1, DEFAULT_NUM_CTX)
    add_extras(rows, stash, {s.request.request_id: s for s in sessions}, ORDER_BUDGET)
    write_csv(rows, args.out / "order_recall_rows.csv")
    print(f"wrote {args.out}/compress_recall_rows.csv and order_recall_rows.csv")
    return 0


# --- statistics and report ------------------------------------------------------------


def sign_test(diffs: Sequence[float]) -> tuple[int, int, float]:
    """Exact two-sided sign test on the non-zero paired differences: (wins, losses, p)."""
    w = sum(d > 0 for d in diffs)
    lo = sum(d < 0 for d in diffs)
    n = w + lo
    if n == 0:
        return 0, 0, 1.0
    k = min(w, lo)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return w, lo, p


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in (
            "f1",
            "em",
            "paragraph_recall",
            "sentence_recall",
            "memory_recall",
            "used_tokens",
        ):
            if r.get(k) not in (None, ""):
                r[k] = float(r[k])
    return rows


def by_question(rows: Sequence[dict[str, Any]], cond: str, metric: str) -> dict[str, float]:
    return {
        r["hotpot_id"]: r[metric]
        for r in rows
        if r["method"] == cond and isinstance(r.get(metric), int | float)
    }


def mean_table(rows: Sequence[dict[str, Any]], conds: Sequence[str], metrics: Sequence[str]) -> str:
    head = "| condition | n | " + " | ".join(f"{m} [95% CI]" for m in metrics) + " |"
    out = [head, "|---|---:|" + "---|" * len(metrics)]
    for c in conds:
        cells, n = [], 0
        for m in metrics:
            v = list(by_question(rows, c, m).values())
            n = max(n, len(v))
            cells.append(fmt_ci(statistics.mean(v), *bootstrap_ci(v)) if v else "–")
        out.append(f"| `{c}` | {n} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def paired_table(
    rows: Sequence[dict[str, Any]], pairs: Sequence[tuple[str, str]], metrics: Sequence[str]
) -> str:
    out = ["| comparison | metric | n | mean diff [95% CI] | wins / losses / ties | sign test p |",
           "|---|---|---:|---|---|---:|"]  # fmt: skip
    for a, b in pairs:
        for m in metrics:
            A, B = by_question(rows, a, m), by_question(rows, b, m)
            keys = sorted(set(A) & set(B))
            if not keys:
                continue
            d = [A[k] - B[k] for k in keys]
            w, lo, p = sign_test(d)
            ci = fmt_ci(statistics.mean(d), *bootstrap_ci(d))
            out.append(f"| `{a}` − `{b}` | {m} | {len(d)} | {ci} | {w} / {lo} / {len(d) - w - lo} "
                       f"| {p:.3f} |")  # fmt: skip
    return "\n".join(out)


def cmd_report(args: argparse.Namespace) -> int:
    o = args.out
    parts = ["# M9 ablations: evidence order and compression",
             "",
             "Generated by `python -m eval.ablations report`. Answering model qwen2.5:3b-instruct "
             "(Ollama, temperature 0), policy `adaptive`, TEST split only. Design and caveats: "
             "the docstring of `eval/ablations.py`. Every comparison is paired by question: "
             "bootstrap 95% CI of the mean difference (2,000 resamples, seed 42) and an exact "
             "two-sided sign test over the questions whose scores differ. No correction for "
             "multiple comparisons; n=30 detects only large effects.",
             ""]  # fmt: skip

    p = o / "order_rows.csv"
    if p.exists():
        rows = load_rows(p)
        answered = [r for r in rows if r.get("f1") != ""]
        kept = Counter()
        for hid in {r["hotpot_id"] for r in rows}:
            kept[len({r["kept_ids"] for r in rows if r["hotpot_id"] == hid})] += 1
        ev = [int(r["evidence_n"]) for r in rows if r["method"] == "edges"]
        parts += ["## 1. Ordering probe: gold at the start, middle or end of the evidence block "
                  "(4k)",
                  "",
                  f"{len({r['hotpot_id'] for r in rows})} questions, each with both gold "
                  "paragraphs "
                  f"kept. Evidence block size: median {statistics.median(ev):.0f} paragraphs "
                  f"(range {min(ev)}–{max(ev)}). Same kept items in every condition: "
                  f"{kept.get(1, 0)}/{sum(kept.values())} questions.",
                  "",
                  mean_table(answered, ORDER_CONDITIONS, ("f1", "em")),
                  "",
                  paired_table(answered, [("gold_middle", "gold_start"),
                                          ("gold_middle", "gold_end"),
                                          ("gold_end", "gold_start"), ("gold_start", "edges"),
                                          ("gold_middle", "edges"), ("gold_end", "edges")],
                               ("f1", "em")),
                  ""]  # fmt: skip
    p = o / "order_recall_rows.csv"
    if p.exists():
        rows = load_rows(p)
        cls = Counter(position_class(int(r["evidence_n"]), [int(x) for x in r["gold_pos"].split()])
                      for r in rows)  # fmt: skip
        n = len(rows)
        parts += ["**Where `edges` puts the gold paragraphs (all 500 TEST questions, 4k, "
                  "no LLM).** "
                  "Ordering cannot change recall (the same items are kept), so this is the "
                  "500-question view of the probe:",
                  "",
                  "| gold pair in the evidence block | questions | share |", "|---|---:|---:|",
                  *[f"| {k} | {v} | {v / n:.2f} |" for k, v in cls.most_common()],
                  ""]  # fmt: skip

    p = o / "compress_rows.csv"
    if p.exists():
        rows = load_rows(p)
        answered = [r for r in rows if r.get("f1") != ""]
        summ = [int(r["n_summaries"]) for r in rows if r["method"] == "extractive_summary"]
        parts += ["## 2. Compression ablation (1k)",
                  "",
                  f"{len({r['hotpot_id'] for r in rows})} questions. `extractive_summary` "
                  f"included a summary item in {sum(s > 0 for s in summ)}/{len(summ)} prompts.",
                  "",
                  mean_table(rows, COMPRESS_CONDITIONS,
                             ("f1", "em", "paragraph_recall", "sentence_recall", "used_tokens")),
                  "",
                  paired_table(answered, [(c, "extractive") for c in COMPRESS_CONDITIONS
                                          if c != "extractive"], ("f1", "em")),
                  ""]  # fmt: skip
    p = o / "compress_diff_rows.csv"
    if p.exists():
        parts += diff_section(o)
    p = o / "compress_recall_rows.csv"
    if p.exists():
        rows = load_rows(p)
        metrics = ("paragraph_recall", "sentence_recall", "memory_recall")
        parts += ["**Recall-only, all 500 TEST questions (1k, no LLM).**",
                  "",
                  mean_table(rows, RECALL_COMPRESS_CONDITIONS, (*metrics, "used_tokens")),
                  "",
                  paired_table(rows, [(c, "extractive") for c in RECALL_COMPRESS_CONDITIONS
                                      if c != "extractive"], metrics),
                  ""]  # fmt: skip
    p = o / "summary_rows.csv"
    if p.exists():
        parts += summary_section(load_rows(p))
    for note in sorted(o.glob("note_*.md")):  # hand-written conclusions, kept with the data
        parts += [note.read_text(encoding="utf-8").rstrip(), ""]
    args.dest.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {args.dest}")
    return 0


def summary_section(rows: list[dict[str, Any]]) -> list[str]:
    for r in rows:
        for k in ("n_summaries", "entity_in_prompt", "setup_turns_kept", "tok_history"):
            if r.get(k) not in (None, ""):
                r[k] = float(r[k])
    answered = [r for r in rows if isinstance(r.get("f1"), float)]
    summ = [r for r in rows if r["method"] == "extractive_summary"]
    with_s = [r["hotpot_id"] for r in summ if (r.get("n_summaries") or 0) > 0]
    out = [
        "## 3. Summary test on follow-up questions (2k)",
        "",
        f"{len({r['hotpot_id'] for r in rows})} follow-up TEST questions (the question refers "
        "back to an entity named in the latest exchange). `extractive_summary` actually "
        f"contained a summary item in **{len(with_s)}/{len(summ)}** prompts.",
        "",
        mean_table(
            rows,
            SUMMARY_CONDITIONS,
            ("f1", "em", "sentence_recall", "entity_in_prompt", "tok_history", "n_summaries"),
        ),
        "",
        paired_table(
            answered, [("extractive_summary", "extractive")], ("f1", "em", "entity_in_prompt")
        ),
        "",
    ]
    if with_s:
        only = [r for r in answered if r["hotpot_id"] in set(with_s)]
        out += [
            f"Restricted to the {len(with_s)} questions whose prompt contained a summary:",
            "",
            paired_table(only, [("extractive_summary", "extractive")], ("f1", "em")),
            "",
        ]
    return out


def diff_section(o: Path) -> list[str]:
    with (o / "compress_diff_rows.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    num = ("tokens", "n_kept", "n_compressed", "n_dropped", "compressed_tokens")
    for r in rows:
        for k in (*num, "tool_compressed_valid_json"):
            if r.get(k) not in (None, ""):
                r[k] = float(r[k])
    lines = [
        "**Why `truncate` loses: manifest diff, `truncate` vs `extractive` (same 30 questions, "
        "1k, no LLM).** Mean per prompt:",
        "",
        "| source | tokens (trunc / extr) | kept | compressed | dropped |",
        "|---|---|---|---|---|",
    ]
    for src in SOURCES:
        cell = {}
        for c in DIFF_CONDITIONS:
            rs = [r for r in rows if r["source"] == src and r["method"] == c]
            cell[c] = {k: statistics.mean(r[k] for r in rs) for k in num}
        t, e = cell["truncate"], cell["extractive"]
        lines.append(
            f"| {src} | {t['tokens']:.0f} / {e['tokens']:.0f} | "
            f"{t['n_kept']:.2f} / {e['n_kept']:.2f} | "
            f"{t['n_compressed']:.2f} / {e['n_compressed']:.2f} | "
            f"{t['n_dropped']:.2f} / {e['n_dropped']:.2f} |"
        )
    lines.append("")
    for c in DIFF_CONDITIONS:
        tool = [r for r in rows if r["source"] == "tool" and r["method"] == c]
        n = sum(r["n_compressed"] for r in tool)
        v = sum(r.get("tool_compressed_valid_json") or 0 for r in tool)
        lines.append(f"- Compressed tool outputs under `{c}`: {n:.0f}, still valid JSON: {v:.0f}.")
    p = o / "compress_diff_items.csv"
    if p.exists():
        with p.open(encoding="utf-8") as f:
            items = list(csv.DictReader(f))
        by_src = dict(Counter(r["source"] for r in items))
        qs = len({r["hotpot_id"] for r in items})
        lines.append(
            f"- Item decisions that differ: {len(items)} in {qs}/30 questions (by source: "
            f"{by_src}); full list in `results/m9/compress_diff_items.csv`."
        )
    return [*lines, ""]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument(
        "--which",
        nargs="+",
        choices=["order", "compress", "summary"],
        default=["order", "compress"],
    )
    r.add_argument("--llm", default=DEFAULT_LLM)
    r.add_argument("--min-free-gb", type=float, default=None)
    sub.add_parser("recall")
    sub.add_parser("diff")
    rep = sub.add_parser("report")
    rep.add_argument("--dest", type=Path, default=Path("results/ablations.md"))
    for s in (r, rep, sub.choices["recall"], sub.choices["diff"]):
        s.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    cmds: dict[str, Callable[[argparse.Namespace], int]] = {
        "run": cmd_run, "recall": cmd_recall, "report": cmd_report, "diff": cmd_diff,
    }  # fmt: skip
    return cmds[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
