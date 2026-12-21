"""The request path behind ``POST /assemble``, with no FastAPI app around it.

``service.api`` wraps these functions in the HTTP endpoint; the Streamlit playground
(``ui/inspect_core.py``) calls them in-process, so both build and validate a request the same
way: the server counts every token (``ItemIn`` has no ``token_count``), the ``user_turn`` must
be pinned, unknown ``policy_params`` are refused, and pinned items that cannot fit raise
:class:`AssembleError` with ``{"error": "pinned_items_do_not_fit"}``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from assembler.assemble import TraceStore, assemble
from assembler.budget import POLICIES, BudgetError, BudgetPolicy, get_policy
from assembler.order import OrderingStrategy, get_ordering
from assembler.schema import (
    AssemblyRequest,
    AssemblyResult,
    ChatMessage,
    CompressionMode,
    ContextItem,
    Priority,
    Source,
    make_item,
)
from assembler.scoring import UtilityScorer
from assembler.tokenizer import Tokenizer

# wire schemas


class ItemIn(BaseModel):
    """A candidate context item as sent by a client: no ``token_count`` (the server counts)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    source: Source
    content: str
    created_at: datetime | int = 0  # wall-clock time, or a turn index (higher = newer)
    priority: Priority = Priority.scored
    compressible: bool = False
    compression_modes: list[CompressionMode] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AssembleIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ItemIn] = Field(min_length=1)
    budget: int = Field(gt=0, description="prompt token budget")
    query: str | None = Field(None, description="default: the pinned user_turn item's content")
    request_id: str | None = Field(None, description="default: a hash of the request body")
    model_window: int | None = Field(None, gt=0, description="default: CONTEXT_WINDOW")
    output_reserve: int | None = Field(None, ge=0, description="default: the policy decides")
    policy: str = "adaptive"
    policy_params: dict[str, Any] = Field(default_factory=dict)
    ordering: str = "edges"
    seed: int = 42
    include_prompt: bool = True


class IncludedOut(BaseModel):
    id: str
    source: str
    tokens: int
    score: float | None
    action: str


class DroppedOut(BaseModel):
    id: str
    reason: str
    score: float | None


class AssembleOut(BaseModel):
    trace_id: str
    budget: int
    used: int
    reserved_output: int
    included: list[IncludedOut]
    dropped: list[DroppedOut]
    per_source_tokens: dict[str, int]
    latency_ms: float
    tokenizer: str
    policy: str
    ordering: str
    messages: list[ChatMessage] | None = None  # null when include_prompt is false
    prompt: str | None = None


class PolicyOut(BaseModel):
    name: str
    description: str
    params: dict[str, Any]


class PoliciesOut(BaseModel):
    policies: list[PolicyOut]
    orderings: list[str]
    default_policy: str
    default_ordering: str


# the request path


class AssembleError(ValueError):
    """A request the service answers with 422; ``detail`` is the response body's detail."""

    def __init__(self, detail: str | dict[str, str]) -> None:
        super().__init__(detail if isinstance(detail, str) else detail.get("message", ""))
        self.detail = detail


def first_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        e = exc.errors()[0]
        loc = ".".join(str(x) for x in e.get("loc", ()))
        return f"{loc}: {e.get('msg')}" if loc else str(e.get("msg"))
    return str(exc)


def hash_body(body: AssembleIn) -> str:
    raw = json.dumps(body.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    return "req-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_request(
    body: AssembleIn, tok: Tokenizer, default_window: int
) -> tuple[AssemblyRequest, BudgetPolicy, OrderingStrategy]:
    """Server-side token counts, the schema rules, the policy and the ordering."""
    try:
        items: list[ContextItem] = [
            make_item(tok, **it.model_dump(exclude_unset=False)) for it in body.items
        ]
    except (ValidationError, ValueError) as exc:
        raise AssembleError(f"invalid item: {first_error(exc)}") from exc
    turns = [it for it in items if it.source is Source.user_turn]
    query = body.query if body.query is not None else (turns[-1].content if turns else "")
    try:
        spec = POLICIES.get(body.policy)
        unknown = sorted(set(body.policy_params) - set(spec.default_params)) if spec else []
        if unknown:  # the policy models ignore extra fields; a typo must not pass silently
            raise ValueError(f"unknown params for policy {body.policy!r}: {unknown}")
        policy = get_policy(body.policy, **body.policy_params)
        ordering = get_ordering(body.ordering)
    except (ValidationError, ValueError, TypeError) as exc:
        raise AssembleError(first_error(exc)) from exc
    try:
        req = AssemblyRequest(
            request_id=body.request_id or hash_body(body),
            query=query,
            items=items,
            model_window=body.model_window or default_window,
            budget=body.budget,
            output_reserve=body.output_reserve,
            policy=body.policy,
            seed=body.seed,
        )
    except ValidationError as exc:
        raise AssembleError(first_error(exc)) from exc
    return req, policy, ordering


def run_assembly(
    body: AssembleIn,
    tok: Tokenizer,
    scorer: UtilityScorer,
    compressors: Mapping[CompressionMode, Any],
    store: TraceStore | None,
    default_window: int,
    baseline: Callable[[AssemblyRequest], AssemblyResult] | None = None,
) -> AssemblyResult:
    """Build the request and assemble it (the assembler enforces ``used <= budget`` and
    ``used + reserve <= window``). ``baseline`` swaps the policy for a baseline function on
    the very same request (the playground's side-by-side comparison)."""
    req, policy, ordering = build_request(body, tok, default_window)
    try:
        if baseline is not None:
            return baseline(req)
        return assemble(
            req, tok, policy, scorer=scorer, compressors=compressors, ordering=ordering,
            trace_store=store,
        )  # fmt: skip
    except BudgetError as exc:
        raise AssembleError({"error": "pinned_items_do_not_fit", "message": str(exc)}) from exc
