"""Pure logic behind the Streamlit inspector (no Streamlit import, so it is unit-tested).

``inspect_session`` runs one session through one method at one budget and returns everything
the UI shows: the per-source token bar, the budget plan, the ordered prompt split into
per-item segments, and the dropped items with their reasons. Gold labels (eval-only ground
truth) are attached afterwards for display; the assembler never sees them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from assembler.assemble import TraceStore, assemble
from assembler.baselines import arrival_order_fill, truncate_oldest
from assembler.budget import POLICIES, get_policy
from assembler.compress import default_compressors
from assembler.order import ORDERINGS, get_ordering
from assembler.schema import Action, AssemblyResult, Source
from assembler.scoring import UtilityScorer
from assembler.tokenizer import Tokenizer
from eval.make_sessions import Session
from eval.metrics import memory_recall, paragraph_recall, sentence_recall

BASELINES = ("truncate_oldest", "arrival_order_fill")
METHODS: tuple[str, ...] = (*POLICIES, *BASELINES)
BUDGET_PRESETS = (1000, 2000, 4000, 8000)
# fixed stacking / colour order: colour follows the source, never its rank
SOURCE_ORDER: tuple[str, ...] = (
    Source.system.value,
    Source.user_turn.value,
    Source.history.value,
    Source.memory.value,
    Source.retrieval.value,
    Source.tool.value,
)
OVERHEAD = "template"  # chat-template labels and separators: used minus the item tokens
REASON_HELP: Mapping[str, str] = {
    "low_utility": "scored below the relevance floor, or lost to better items in the knapsack",
    "over_source_budget": "its source's quota was already spent",
    "over_global_budget": "did not fit in what was left of the whole budget",
    "duplicate": "near-duplicate of an item that was kept (MinHash)",
    "compressed_to_fit": "kept in compressed form",
    "included": "baseline: fitted, so it was kept",
    "fills_leftover": "added after the final recount because it still fitted",
    "pinned": "pinned (system prompt, safety rules, the current user turn)",
    "high_utility": "kept on utility",
}


@dataclass(frozen=True)
class Segment:
    """One rendered item in prompt order (``text`` includes its label and separator)."""

    position: int
    item_id: str
    source: str
    action: str
    tokens: int
    text: str
    gold: str | None = None  # "gold paragraph" / "relevant memory" / None


@dataclass(frozen=True)
class Inspection:
    method: str
    budget: int
    result: AssemblyResult
    trace: dict[str, Any] | None  # full trace (policies only; baselines have no budget plan)
    per_source: dict[str, int]  # SOURCE_ORDER plus OVERHEAD, all summing to used tokens
    segments: list[Segment]
    included: list[dict[str, Any]]
    dropped: list[dict[str, Any]]
    recall: dict[str, float] = field(default_factory=dict)


def gold_labels(session: Session) -> dict[str, str]:
    g = session.gold
    labels = {i: "relevant memory" for i in g.relevant_memory_ids}
    labels |= {i: "gold paragraph" for i in g.gold_doc_ids}
    return labels


def make_assembler(
    method: str,
    tok: Tokenizer,
    scorer: UtilityScorer,
    ordering: str = "edges",
    store: TraceStore | None = None,
) -> Callable[[Any], AssemblyResult]:
    if method == "truncate_oldest":
        return lambda req: truncate_oldest(req, tok, trace_store=None)
    if method == "arrival_order_fill":
        return lambda req: arrival_order_fill(req, tok, trace_store=None)
    if method not in POLICIES:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    if ordering not in ORDERINGS:
        raise ValueError(f"unknown ordering {ordering!r}; choose from {sorted(ORDERINGS)}")
    comps = default_compressors(scorer.relevance, llm_fn=None)  # the UI never calls an LLM
    policy, order = get_policy(method), get_ordering(ordering)
    return lambda req: assemble(
        req, tok, policy, scorer=scorer, compressors=comps, ordering=order, trace_store=store
    )


def per_source_tokens(result: AssemblyResult) -> dict[str, int]:
    out = {s: 0 for s in SOURCE_ORDER}
    for s, n in result.per_source_tokens.items():
        out[s.value] = out.get(s.value, 0) + n
    out[OVERHEAD] = result.used_tokens - sum(out.values())
    return out


def segments(result: AssemblyResult, labels: Mapping[str, str] | None = None) -> list[Segment]:
    labels = labels or {}
    by_id = {d.item_id: d for d in result.decisions}
    out = []
    for pos, sp in enumerate(sorted(result.spans, key=lambda s: s.start)):
        d = by_id.get(sp.original_id)
        out.append(
            Segment(
                position=pos,
                item_id=sp.item_id,
                source=sp.source.value,
                action=d.action.value if d else "kept",
                tokens=d.final_tokens if d else 0,
                text=result.prompt_text[sp.start : sp.end],
                gold=labels.get(sp.original_id),
            )
        )
    return out


def inspect_session(
    session: Session,
    budget: int,
    method: str,
    tok: Tokenizer,
    scorer: UtilityScorer,
    ordering: str = "edges",
) -> Inspection:
    store = TraceStore(max_items=4)
    fn = make_assembler(method, tok, scorer, ordering, store)
    req = session.request.model_copy(update={"budget": budget})
    r = fn(req)
    labels = gold_labels(session)
    included = [
        {
            "position": d.position,
            "id": d.item_id,
            "source": d.source.value,
            "action": d.action.value,
            "tokens": d.final_tokens,
            "original_tokens": d.original_tokens,
            "score": None if d.score is None else round(d.score, 3),
            "reason": d.reason.value,
            "gold": labels.get(d.item_id, ""),
        }
        for d in sorted(
            (d for d in r.decisions if d.action is not Action.dropped),
            key=lambda d: d.position if d.position is not None else -1,
        )
    ]
    dropped = sorted(
        (
            {
                "id": d.item_id,
                "source": d.source.value,
                "tokens": d.original_tokens,
                "score": None if d.score is None else round(d.score, 3),
                "reason": d.reason.value,
                "why": REASON_HELP.get(d.reason.value, ""),
                "gold": labels.get(d.item_id, ""),
            }
            for d in r.decisions
            if d.action is Action.dropped
        ),
        key=lambda x: (x["gold"] == "", -(x["score"] or 0.0)),  # gold losses first
    )
    g = session.gold
    recall = {
        "paragraph_recall": paragraph_recall(r, g.gold_doc_ids),
        "sentence_recall": sentence_recall(r, g.supporting_sentences),
        "memory_recall": memory_recall(r, g.relevant_memory_ids),
    }
    return Inspection(
        method=method,
        budget=budget,
        result=r,
        trace=store.get(r.trace_id),
        per_source=per_source_tokens(r),
        segments=segments(r, labels),
        included=included,
        dropped=dropped,
        recall=recall,
    )


PINNED_SOURCES = (Source.system.value, Source.user_turn.value)


def budget_plan_rows(inspection: Inspection) -> list[dict[str, Any]]:
    """Quota vs used tokens for each scored source (policies only; baselines have no plan).

    ``used`` can exceed the quota: unused quota is redistributed, and items that still fit
    after the final recount are added (``fills_leftover``)."""
    if not inspection.trace:
        return []
    alloc = inspection.trace.get("budget", {}).get("per_source", {})
    return [
        {"source": s, "quota": int(alloc.get(s, 0)), "used": inspection.per_source.get(s, 0)}
        for s in SOURCE_ORDER
        if s not in PINNED_SOURCES
    ]


def plan_summary(inspection: Inspection) -> dict[str, Any]:
    """Reserve, pinned tokens, safety margin and the policy's own explanation."""
    if not inspection.trace:
        return {}
    b = inspection.trace.get("budget", {})
    return {
        "reserved_output": inspection.result.reserved_output,
        "pinned_tokens": b.get("pinned_tokens"),
        "safety_margin": b.get("safety_margin"),
        "available_for_scored": b.get("available"),
        "explanation": b.get("explanation"),
        "reserve": b.get("reserve"),
    }


def session_label(session: Session, split: str) -> str:
    q = session.request.query
    q = q if len(q) <= 80 else q[:77] + "..."
    tag = "follow-up" if session.gold.session_type == "follow_up" else session.gold.type
    return f"#{session.index} [{split} · {tag}] {q}"


def filter_sessions(
    sessions: Sequence[Session],
    split_of: Mapping[str, str],
    split: str = "test",
    kind: str = "all",
) -> list[Session]:
    def ok(s: Session) -> bool:
        if split != "all" and split_of.get(s.gold.hotpot_id) != split:
            return False
        if kind == "follow_up":
            return s.gold.session_type == "follow_up"
        return kind == "all" or s.gold.type == kind

    return [s for s in sessions if ok(s)]
