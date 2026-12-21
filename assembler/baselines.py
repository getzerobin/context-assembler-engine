"""Baseline assemblers: truncate-oldest and include-in-arrival-order.

Both use the same tokenizer, chat template, item labels, output reserve and final
render-and-recount as the real assembler, so a comparison measures *selection and ordering*
only. Neither scores anything (decision scores are ``None``; kept items have reason
``included``).

* :func:`truncate_oldest` is what the team does today: put the whole session in
  chronological order and cut from the top (the oldest items) until it fits. One deliberate
  difference: pinned items (system prompt, safety rules, current user turn) are never cut.
  Today's behaviour can cut the system prompt itself; keeping it makes the comparison fair
  (and conservative for us). docs/TECHNICAL.md (Limitations) notes this.
* :func:`arrival_order_fill` walks the items in arrival (request) order and includes each one
  if it still fits, skipping those that do not.

Prompt layout for both: pinned system items in the system message; every other item in the
user message in the baseline's own order (no sections); the current user turn last.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime

from assembler.assemble import (
    DEFAULT_TRACE_STORE,
    TraceStore,
    build_decisions,
    check_invariants,
    fit,
    make_trace_id,
    per_source,
    pinned_entries,
    prompt_limit,
)
from assembler.budget import BudgetError, OutputReservePolicy, compute_available, safety_margin
from assembler.order import Entry
from assembler.schema import (
    AssemblyRequest,
    AssemblyResult,
    ContextItem,
    DecisionReason,
    Priority,
    Source,
)
from assembler.template import DEFAULT_TEMPLATE, ChatTemplate, item_weight
from assembler.tokenizer import Tokenizer


def _chrono_key(it: ContextItem, arrival: int) -> tuple[int, float, int]:
    c = it.created_at
    return (1, c.timestamp(), arrival) if isinstance(c, datetime) else (0, float(c), arrival)


def _layout(pinned: Sequence[Entry], body: Sequence[Entry]) -> list[Entry]:
    """System pinned items, then the body in the given order, then the user turn(s)."""
    head = [e for e in pinned if e.item.source is not Source.user_turn]
    turn = [e for e in pinned if e.item.source is Source.user_turn]
    return [*head, *body, *turn]


def _run(
    name: str,
    request: AssemblyRequest,
    tok: Tokenizer,
    body_order: list[ContextItem],
    select: str,
    reserve_policy: OutputReservePolicy | None,
    template: ChatTemplate,
    trace_store: TraceStore | None,
) -> AssemblyResult:
    t0 = time.perf_counter()
    reserve = (reserve_policy or OutputReservePolicy()).decide(request)
    pinned = pinned_entries(request)
    pinned_w = sum(item_weight(tok, e.item) for e in pinned)
    try:
        available = compute_available(
            budget=request.budget,
            model_window=request.model_window,
            output_reserve=reserve.tokens,
            pinned_tokens=pinned_w,
            safety_margin=safety_margin(tok, template),
        )
    except BudgetError:  # conservative planner; fit() decides whether pinned really fit
        available = 0
    arrival = {it.id: k for k, it in enumerate(request.items)}
    weights = [item_weight(tok, it) for it in body_order]
    keep: list[int] = []
    if select == "truncate_oldest":  # drop from the front (oldest) until the rest fits
        start, total = 0, sum(weights)
        while start < len(body_order) and total > available:
            total -= weights[start]
            start += 1
        keep = list(range(start, len(body_order)))
    else:  # arrival-order fill: include whatever still fits
        used = 0
        for k, w in enumerate(weights):
            if used + w <= available:
                keep.append(k)
                used += w
    body = [Entry(body_order[k], body_order[k].id, None, False, arrival[body_order[k].id])
            for k in keep]  # fmt: skip

    def drop_next(xs: list[Entry]) -> Entry:  # oldest first / last added first
        return xs[0] if select == "truncate_oldest" else xs[-1]

    limit = prompt_limit(request, reserve.tokens)
    kept, msgs, prompt, used_tokens, spans, recount_dropped = fit(
        _layout(pinned, body), limit, tok, template, drop_next
    )
    check_invariants(used_tokens, reserve.tokens, request)
    in_prompt = {e.original_id for e in kept}
    dropped = {
        it.id: DecisionReason.over_global_budget for it in body_order if it.id not in in_prompt
    }
    decisions = build_decisions(request, kept, dropped, {}, DecisionReason.included)
    latency = (time.perf_counter() - t0) * 1000
    trace_id = make_trace_id(request.model_dump_json(), name)
    result = AssemblyResult(
        trace_id=trace_id,
        messages=msgs,
        prompt_text=prompt,
        used_tokens=used_tokens,
        reserved_output=reserve.tokens,
        budget=request.budget,
        model_window=request.model_window,
        per_source_tokens=per_source(kept),
        decisions=decisions,
        policy_name=name,
        latency_ms=latency,
        spans=spans,
    )
    if trace_store is not None:
        trace_store.put(trace_id, {
            "trace_id": trace_id, "request_id": request.request_id, "query": request.query,
            "assembler": name, "policy": name, "reserve": reserve.model_dump(mode="json"),
            "recount": {"limit": limit, "used": used_tokens, "dropped": recount_dropped},
            "manifest": result.manifest(),
            "decisions": [d.model_dump(mode="json") for d in decisions],
            "latency_ms": latency,
        })  # fmt: skip
    return result


def truncate_oldest(
    request: AssemblyRequest,
    tokenizer: Tokenizer,
    *,
    reserve_policy: OutputReservePolicy | None = None,
    template: ChatTemplate = DEFAULT_TEMPLATE,
    trace_store: TraceStore | None = DEFAULT_TRACE_STORE,
) -> AssemblyResult:
    """Pinned items plus everything else in chronological order; drop the OLDEST non-pinned
    items until it fits."""
    arrival = {it.id: k for k, it in enumerate(request.items)}
    body = sorted(
        (it for it in request.items if it.priority is not Priority.pinned),
        key=lambda it: _chrono_key(it, arrival[it.id]),
    )
    return _run("truncate_oldest", request, tokenizer, body, "truncate_oldest",
                reserve_policy, template, trace_store)  # fmt: skip


def arrival_order_fill(
    request: AssemblyRequest,
    tokenizer: Tokenizer,
    *,
    reserve_policy: OutputReservePolicy | None = None,
    template: ChatTemplate = DEFAULT_TEMPLATE,
    trace_store: TraceStore | None = DEFAULT_TRACE_STORE,
) -> AssemblyResult:
    """Walk items in arrival order and include each one if it still fits."""
    body = [it for it in request.items if it.priority is not Priority.pinned]
    return _run("arrival_order_fill", request, tokenizer, body, "arrival_order_fill",
                reserve_policy, template, trace_store)  # fmt: skip


BASELINES = {"truncate_oldest": truncate_oldest, "arrival_order_fill": arrival_order_fill}
