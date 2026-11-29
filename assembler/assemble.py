"""Top-level ``assemble()``: request -> budgeted, ordered prompt plus a full trace.

    score -> plan budget -> pack (knapsack + compression) -> order -> render -> RE-COUNT

The final guarantee does not rely on any estimate: the rendered prompt is counted with the
real tokenizer, and while it exceeds ``min(budget, model_window - reserved_output)`` the
lowest-utility non-pinned item is dropped (reason ``over_global_budget``) and the prompt is
re-rendered. A last explicit check (not an ``assert``, so it survives ``python -O``) raises
if ``used + reserved_output > model_window`` or ``used > budget``; the
:class:`~assembler.schema.AssemblyResult` validator checks the same invariants again.

The core is offline: without an explicit ``scorer`` it uses BM25 relevance (and aligns the
policy's relevance floor with it). Pass ``ScoringParams.build()`` for the hybrid scorer, and
``default_compressors(..., llm_fn=...)`` to enable LLM summarisation of old history.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from assembler.budget import (
    Allocation,
    BudgetError,
    BudgetPlan,
    BudgetPolicy,
    OutputReservePolicy,
    get_policy,
    plan_budget,
    safety_margin,
)
from assembler.compress import CompressionPolicy, Compressor, default_compressors
from assembler.order import EdgesOrdering, Entry, OrderingStrategy
from assembler.pack import Packer
from assembler.schema import (
    Action,
    AssemblyRequest,
    AssemblyResult,
    ChatMessage,
    CompressionMode,
    DecisionReason,
    ItemDecision,
    Priority,
    PromptSpan,
    Source,
)
from assembler.scoring import BM25Scorer, UtilityScorer, reference_turn
from assembler.template import DEFAULT_TEMPLATE, ChatTemplate, Role, item_weight, render_item
from assembler.tokenizer import Tokenizer

# trace store


class TraceStore:
    """Full assembly traces by ``trace_id``: a bounded in-memory LRU, optionally persisted to
    sqlite (``GET /traces/{id}`` reads from here)."""

    def __init__(self, max_items: int = 2000, sqlite_path: Path | None = None) -> None:
        self.max_items = max_items
        self._mem: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        if sqlite_path is not None:
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(sqlite_path), check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, body TEXT)")

    def put(self, trace_id: str, trace: Mapping[str, Any]) -> None:
        body = dict(trace)
        with self._lock:
            self._mem[trace_id] = body
            self._mem.move_to_end(trace_id)
            while len(self._mem) > self.max_items:
                self._mem.popitem(last=False)
            if self._db is not None:
                self._db.execute(
                    "INSERT OR REPLACE INTO traces VALUES (?, ?)",
                    (trace_id, json.dumps(body, default=str)),
                )
                self._db.commit()

    def get(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            if trace_id in self._mem:
                return self._mem[trace_id]
            if self._db is not None:
                row = self._db.execute(
                    "SELECT body FROM traces WHERE id = ?", (trace_id,)
                ).fetchone()
                if row is not None:
                    return json.loads(row[0])
        return None

    def __contains__(self, trace_id: str) -> bool:
        return self.get(trace_id) is not None

    def __len__(self) -> int:
        return len(self._mem)


DEFAULT_TRACE_STORE = TraceStore()


# rendering and the final fit (shared with the baselines)


def render(
    entries: Sequence[Entry], template: ChatTemplate
) -> tuple[list[ChatMessage], str, list[PromptSpan]]:
    """System-source entries form the system message; everything else (in the given order)
    the user message. The skeleton is always ``[system, user]`` (the safety margin assumes
    exactly that). Item text is never trimmed, so pinned content stays byte-identical, and
    every item's character span in the prompt is returned."""
    pre_t, sep, post_t = template.message_format.partition("{content}")
    if not sep:
        raise ValueError("message_format needs a {content} placeholder")
    groups: list[tuple[Role, list[Entry]]] = [
        ("system", [e for e in entries if e.item.source is Source.system]),
        ("user", [e for e in entries if e.item.source is not Source.system]),
    ]
    parts: list[str] = []
    msgs: list[ChatMessage] = []
    spans: list[PromptSpan] = []
    pos = 0
    for k, (role, group) in enumerate(groups):
        pre = pre_t.format(role=role)
        parts.append(pre)
        pos += len(pre)
        body: list[str] = []
        for e in group:
            block = render_item(e.item)
            spans.append(
                PromptSpan(
                    item_id=e.item.id,
                    original_id=e.original_id,
                    source=e.item.source,
                    message=k,
                    start=pos,
                    end=pos + len(block),
                )
            )
            body.append(block)
            pos += len(block)
        post = post_t.format(role=role)
        parts += [*body, post]
        pos += len(post)
        msgs.append(ChatMessage(role=role, content="".join(body)))
    prompt = "".join(parts) + template.generation_prefix
    if prompt != template.render([(m.role, m.content) for m in msgs]):
        raise AssertionError("span bookkeeping disagrees with the template")
    return msgs, prompt, spans


def prompt_limit(request: AssemblyRequest, reserve: int) -> int:
    return min(request.budget, request.model_window - reserve)


def fit(
    entries: list[Entry],
    limit: int,
    tok: Tokenizer,
    template: ChatTemplate,
    drop_next: Callable[[list[Entry]], Entry],
) -> tuple[list[Entry], list[ChatMessage], str, int, list[PromptSpan], list[str]]:
    """Render, count the real prompt, and drop entries (``drop_next`` picks which, never a
    pinned one) until it fits ``limit``. Raises :class:`BudgetError` only if the pinned
    items alone, rendered, do not fit."""
    dropped: list[str] = []
    while True:
        msgs, prompt, spans = render(entries, template)
        used = tok.count(prompt)
        if used <= limit:
            return entries, msgs, prompt, used, spans, dropped
        droppable = [e for e in entries if not e.pinned]
        if not droppable:
            raise BudgetError(f"pinned items alone render to {used} > limit {limit}")
        victim = drop_next(droppable)
        entries = [e for e in entries if e is not victim]
        dropped.append(victim.original_id)


def check_invariants(used: int, reserve: int, request: AssemblyRequest) -> None:
    # explicit raises (not assert) so the guarantee survives python -O
    if used + reserve > request.model_window:
        raise AssertionError(f"overflow: {used} + {reserve} > window {request.model_window}")
    if used > request.budget:
        raise AssertionError(f"overflow: {used} > budget {request.budget}")


def build_decisions(
    request: AssemblyRequest,
    ordered: Sequence[Entry],
    dropped: Mapping[str, DecisionReason],
    scores: Mapping[str, float | None],
    kept_reason: DecisionReason,
    kept_reasons: Mapping[str, DecisionReason] | None = None,
) -> list[ItemDecision]:
    """One decision per request item (plus one per summary item in the prompt)."""
    by_id = {it.id: it for it in request.items}
    out: list[ItemDecision] = []
    placed: set[str] = set()
    for pos, e in enumerate(ordered):
        orig = by_id.get(e.original_id)
        if orig is None:  # a summary standing for several history turns
            out.append(ItemDecision(
                item_id=e.item.id, source=e.item.source, action=Action.kept,
                original_tokens=e.item.token_count, final_tokens=e.item.token_count,
                score=e.score, reason=DecisionReason.compressed_to_fit, position=pos,
            ))  # fmt: skip
            continue
        placed.add(orig.id)
        if e.item.id != orig.id:
            out.append(ItemDecision(
                item_id=orig.id, source=orig.source, action=Action.compressed,
                original_tokens=orig.token_count, final_tokens=e.item.token_count,
                score=e.score, reason=DecisionReason.compressed_to_fit, position=pos,
                target_tokens=e.target,
            ))  # fmt: skip
        else:
            out.append(ItemDecision(
                item_id=orig.id, source=orig.source, action=Action.kept,
                original_tokens=orig.token_count, final_tokens=orig.token_count,
                score=e.score,
                reason=DecisionReason.pinned if e.pinned
                else (kept_reasons or {}).get(orig.id, kept_reason), position=pos,
            ))  # fmt: skip
    for it in request.items:
        if it.id in placed:
            continue
        out.append(ItemDecision(
            item_id=it.id, source=it.source, action=Action.dropped,
            original_tokens=it.token_count, final_tokens=0, score=scores.get(it.id),
            reason=dropped.get(it.id, DecisionReason.over_global_budget),
        ))  # fmt: skip
    return out


def per_source(ordered: Sequence[Entry]) -> dict[Source, int]:
    out: dict[Source, int] = {}
    for e in ordered:
        out[e.item.source] = out.get(e.item.source, 0) + e.item.token_count
    return out


def make_trace_id(*parts: str) -> str:
    h = hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()
    return h[:16]


def pinned_entries(request: AssemblyRequest) -> list[Entry]:
    return [
        Entry(it, it.id, None, True, k)
        for k, it in enumerate(request.items)
        if it.priority is Priority.pinned
    ]


def pinned_only_plan(
    request: AssemblyRequest,
    tok: Tokenizer,
    reserve_policy: OutputReservePolicy | None,
    template: ChatTemplate,
    note: str,
) -> BudgetPlan:
    """A plan with nothing available for scored items (the pinned-only fallback)."""
    reserve = (reserve_policy or OutputReservePolicy()).decide(request)
    pinned = sum(item_weight(tok, it) for it in request.items if it.priority is Priority.pinned)
    return BudgetPlan(
        reserve=reserve,
        pinned_tokens=pinned,
        safety_margin=safety_margin(tok, template),
        available=0,
        allocation=Allocation(
            per_source={}, explanation={"fallback": "pinned_only", "planner": note}
        ),
    )


def top_up(
    kept: list[Entry],
    msgs: list[ChatMessage],
    prompt: str,
    used: int,
    spans: list[PromptSpan],
    candidates: Sequence[Entry],
    limit: int,
    tok: Tokenizer,
    template: ChatTemplate,
    ordering: OrderingStrategy,
) -> tuple[list[Entry], list[ChatMessage], str, int, list[PromptSpan], list[str], list[str]]:
    """Add dropped candidates (best first) while the *real* rendered prompt still fits.
    Only items whose weight fits the real leftover are tried; each try re-renders and
    re-counts, and an item that would overflow (BPE merges) is reported, not added."""
    filled: list[str] = []
    overflowed: list[str] = []
    for e in sorted(candidates, key=lambda c: (-(c.score or 0.0), c.original_id)):
        if item_weight(tok, e.item) > limit - used:
            continue
        trial = ordering.order([*kept, e])
        t_msgs, t_prompt, t_spans = render(trial, template)
        t_used = tok.count(t_prompt)
        if t_used <= limit:
            kept, msgs, prompt, used, spans = trial, t_msgs, t_prompt, t_used, t_spans
            filled.append(e.original_id)
        else:
            overflowed.append(e.original_id)
    return kept, msgs, prompt, used, spans, filled, overflowed


def drop_lowest_utility(entries: list[Entry]) -> Entry:
    return min(entries, key=lambda e: (e.score or 0.0, e.original_id))


# the assembler


def _align(policy: BudgetPolicy, scorer: UtilityScorer) -> BudgetPolicy:
    """Make the policy's relevance floor match the scorer actually used."""
    params = getattr(policy, "scoring", None)
    name = scorer.relevance.name
    if params is None or name not in ("bm25", "embedding", "hybrid"):
        return policy
    want = params.model_copy(
        update={"relevance": name, "cross_encoder": scorer.cross_encoder is not None}
    )
    if want == params:
        return policy
    return policy.model_copy(update={"scoring": want})  # type: ignore[attr-defined]


def assemble(
    request: AssemblyRequest,
    tokenizer: Tokenizer,
    policy: BudgetPolicy | None = None,
    scorer: UtilityScorer | None = None,
    compressors: Mapping[CompressionMode, Compressor] | None = None,
    ordering: OrderingStrategy | None = None,
    *,
    compression_policy: CompressionPolicy | None = None,
    reserve_policy: OutputReservePolicy | None = None,
    template: ChatTemplate = DEFAULT_TEMPLATE,
    trace_store: TraceStore | None = DEFAULT_TRACE_STORE,
) -> AssemblyResult:
    """Assemble the prompt for ``request``. Deterministic for the same inputs (only
    ``latency_ms`` varies). Raises :class:`BudgetError` if the pinned items cannot fit."""
    t0 = time.perf_counter()
    tok = tokenizer
    policy = policy or get_policy(request.policy)
    if scorer is None:
        weights = getattr(getattr(policy, "scoring", None), "utility_weights", None)
        scorer = UtilityScorer(relevance=BM25Scorer(), **({"weights": weights} if weights else {}))
    policy = _align(policy, scorer)
    ordering = ordering or EdgesOrdering()
    params = getattr(policy, "scoring", None)
    comp_policy = compression_policy or CompressionPolicy(
        **({"relevance_floor": params.relevance_floor} if params is not None else {})
    )
    if compressors is None:
        compressors = default_compressors(scorer.relevance, llm_fn=None)

    scoring = scorer.score(request, tok)
    try:
        plan = plan_budget(request, tok, scoring.by_source, policy, reserve_policy, template)
    except BudgetError as exc:
        # The planner is conservative (boundary slack). Before giving up, try the pinned
        # items alone: fit() raises only if they genuinely do not fit when rendered.
        plan = pinned_only_plan(request, tok, reserve_policy, template, str(exc))
    now = reference_turn(request.items)
    packed = Packer(tok, compressors, comp_policy).pack(scoring, plan, request.query, now)

    arrival = {it.id: k for k, it in enumerate(request.items)}
    entries = pinned_entries(request) + [
        Entry(p.item, p.original.id, p.score, False,
              min((arrival[t] for t in p.replaces), default=arrival.get(p.original.id, 0)),
              p.target)
        for p in packed.selected
    ]  # fmt: skip
    ordered = ordering.order(entries)
    limit = prompt_limit(request, plan.reserve.tokens)
    kept, msgs, prompt, used, spans, recount_dropped = fit(
        ordered,
        limit,
        tok,
        template,
        drop_lowest_utility,
    )
    dropped = dict(packed.dropped)
    for iid in recount_dropped:
        dropped[iid] = DecisionReason.over_global_budget
        for p in packed.selected:  # a dropped summary drops its turns too
            if p.original.id == iid:
                for t in p.replaces:
                    dropped[t] = DecisionReason.over_global_budget

    # No wasted space: the planner is conservative (template margin, per-item slack, 16-token
    # DP buckets), so real tokens are often left over. Offer them to the dropped candidates,
    # best first, re-rendering and re-counting for every addition.
    in_prompt = {e.original_id for e in kept}
    candidates = [
        Entry(it, it.id, packed.scores.get(it.id), False, arrival[it.id])
        for it in request.items
        if it.priority is not Priority.pinned
        and it.id not in in_prompt
        and dropped.get(it.id) not in (DecisionReason.duplicate, DecisionReason.compressed_to_fit)
    ]
    kept, msgs, prompt, used, spans, filled, overflowed = top_up(
        kept, msgs, prompt, used, spans, candidates, limit, tok, template, ordering
    )
    for iid in filled:
        dropped.pop(iid, None)
    check_invariants(used, plan.reserve.tokens, request)
    decisions = build_decisions(
        request, kept, dropped, packed.scores, DecisionReason.high_utility,
        {iid: DecisionReason.fills_leftover for iid in filled},
    )  # fmt: skip
    latency = (time.perf_counter() - t0) * 1000
    trace_id = make_trace_id(
        request.model_dump_json(), policy.name, json.dumps(_params(policy), sort_keys=True),
        ordering.name, scorer.relevance.name,
    )  # fmt: skip
    result = AssemblyResult(
        trace_id=trace_id,
        messages=msgs,
        prompt_text=prompt,
        used_tokens=used,
        reserved_output=plan.reserve.tokens,
        budget=request.budget,
        model_window=request.model_window,
        per_source_tokens=per_source(kept),
        decisions=decisions,
        policy_name=policy.name,
        latency_ms=latency,
        spans=spans,
    )
    if trace_store is not None:
        trace_store.put(trace_id, {
            "trace_id": trace_id, "request_id": request.request_id, "query": request.query,
            "assembler": "context_assembler", "policy": policy.name, "params": _params(policy),
            "ordering": ordering.name, "scorer": scorer.relevance.name,
            "budget": plan.trace(), "scoring": scoring.trace(), "packing": packed.trace,
            "recount": {"limit": limit, "used": used, "estimated": plan.available - sum(
                p.weight for p in packed.selected), "dropped": recount_dropped},
            "fill": {"added": filled, "overflowed": overflowed},
            "manifest": result.manifest(),
            "decisions": [d.model_dump(mode="json") for d in decisions],
            "latency_ms": latency,
        })  # fmt: skip
    return result


def _params(policy: BudgetPolicy) -> dict[str, Any]:
    dump = getattr(policy, "model_dump", None)
    return dump(mode="json") if dump is not None else {}
