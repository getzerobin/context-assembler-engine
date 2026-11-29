"""FastAPI app: POST /assemble, GET /policies, GET /traces/{trace_id}.

    make serve                       # uvicorn service.api:app --reload  (port 8000)

* ``POST /assemble`` takes the candidate items, a budget and a policy, and returns the
  assembled prompt (chat messages and flat text) with the manifest from the brief: included
  items in prompt order (id, source, tokens, score, action) and dropped items with reasons.
* ``GET /policies`` lists the budget policies with their default parameters, plus the
  ordering strategies.
* ``GET /traces/{trace_id}`` returns the full trace of a past request: budget plan, every
  decision, compression and the final recount.

Token counts are always computed by the server's tokenizer. Clients cannot send
``token_count`` (the field is rejected), so a client cannot under-report an item to sneak it
past the budget. The service never calls an LLM: history summarisation needs an injected
``llm_fn`` and is disabled here, while the other compressors (extractive, truncate, JSON) run
locally.

Configuration (env vars, read once at start-up):
``MODEL_NAME`` picks the tokenizer (via ``assembler.config``); ``ASSEMBLER_SCORER`` is
``default`` (the shipped hybrid BM25 + MiniLM scorer) or
``bm25`` (offline, no model download); the scorer is loaded at start-up unless
``ASSEMBLER_LAZY=1``; ``TRACE_DB`` is an optional sqlite path, so traces
survive restarts. Otherwise traces live in a bounded in-memory LRU.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from assembler.assemble import TraceStore, assemble
from assembler.budget import POLICIES, BudgetError, get_policy
from assembler.compress import default_compressors
from assembler.config import get_settings
from assembler.order import ORDERINGS, get_ordering
from assembler.schema import (
    AssemblyRequest,
    ChatMessage,
    CompressionMode,
    ContextItem,
    Priority,
    Source,
    make_item,
)
from assembler.scoring import BM25Scorer, ScoringParams, UtilityScorer
from assembler.tokenizer import Tokenizer, default_tokenizer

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


# the app


def _default_scorer() -> UtilityScorer:
    if os.environ.get("ASSEMBLER_SCORER", "default") == "bm25":
        return UtilityScorer(relevance=BM25Scorer())
    return ScoringParams().build(get_settings().CACHE_DIR)


def create_app(
    tokenizer: Tokenizer | None = None,
    scorer_factory: Callable[[], UtilityScorer] = _default_scorer,
    trace_store: TraceStore | None = None,
) -> FastAPI:
    """Build the app. Tests inject a tokenizer, a cheap scorer and their own trace store."""
    settings = get_settings()
    tok = tokenizer or default_tokenizer()
    db = os.environ.get("TRACE_DB")
    # ``is None``, not ``or``: an empty TraceStore is falsy (it defines __len__)
    store = (
        trace_store if trace_store is not None else TraceStore(sqlite_path=Path(db) if db else None)
    )
    lazy: dict[str, Any] = {}
    lock = threading.Lock()

    def scoring() -> tuple[UtilityScorer, dict[CompressionMode, Any]]:
        with lock:  # build the (possibly model-backed) scorer once, on first use
            if "scorer" not in lazy:
                lazy["scorer"] = scorer_factory()
                lazy["compressors"] = default_compressors(lazy["scorer"].relevance, llm_fn=None)
        return lazy["scorer"], lazy["compressors"]

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Load the scorer (and its embedding model) at start-up, so the first request does
        # not pay ~25 s of model loading. ASSEMBLER_LAZY=1 keeps it lazy.
        if os.environ.get("ASSEMBLER_LAZY") != "1":
            scoring()
        yield

    app = FastAPI(
        title="Context Assembler",
        version="0.1.0",
        description="Budgeted context assembly for long-running agents.",
        lifespan=lifespan,
    )

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "tokenizer": tok.name, "traces": len(store)}

    @app.get("/policies", response_model=PoliciesOut)
    def policies() -> PoliciesOut:
        return PoliciesOut(
            policies=[
                PolicyOut(name=n, description=s.description, params=s.default_params)
                for n, s in POLICIES.items()
            ],
            orderings=sorted(ORDERINGS),
            default_policy=AssembleIn.model_fields["policy"].default,
            default_ordering=AssembleIn.model_fields["ordering"].default,
        )

    @app.post("/assemble", response_model=AssembleOut)
    def assemble_endpoint(body: AssembleIn) -> AssembleOut:
        # 1. server-side token counts and schema rules (pinned user turn, compression modes)
        try:
            items: list[ContextItem] = [
                make_item(tok, **it.model_dump(exclude_unset=False)) for it in body.items
            ]
        except (ValidationError, ValueError) as exc:
            raise HTTPException(422, detail=f"invalid item: {_first_error(exc)}") from exc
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
            raise HTTPException(422, detail=_first_error(exc)) from exc
        request_id = body.request_id or _hash_body(body)
        try:
            req = AssemblyRequest(
                request_id=request_id,
                query=query,
                items=items,
                model_window=body.model_window or settings.CONTEXT_WINDOW,
                budget=body.budget,
                output_reserve=body.output_reserve,
                policy=body.policy,
                seed=body.seed,
            )
        except ValidationError as exc:
            raise HTTPException(422, detail=_first_error(exc)) from exc

        # 2. assemble (the assembler enforces used <= budget and used + reserve <= window)
        scorer, compressors = scoring()
        try:
            r = assemble(
                req, tok, policy, scorer=scorer, compressors=compressors, ordering=ordering,
                trace_store=store,
            )  # fmt: skip
        except BudgetError as exc:
            raise HTTPException(
                422, detail={"error": "pinned_items_do_not_fit", "message": str(exc)}
            ) from exc

        m = r.manifest()
        return AssembleOut(
            trace_id=m["trace_id"],
            budget=m["budget"],
            used=m["used"],
            reserved_output=m["reserved_output"],
            included=[IncludedOut(**d) for d in m["included"]],
            dropped=[DroppedOut(**d) for d in m["dropped"]],
            per_source_tokens={s.value: n for s, n in r.per_source_tokens.items()},
            latency_ms=round(r.latency_ms, 3),
            tokenizer=tok.name,
            policy=body.policy,
            ordering=body.ordering,
            messages=r.messages if body.include_prompt else None,
            prompt=r.prompt_text if body.include_prompt else None,
        )

    @app.get("/traces/{trace_id}")
    def trace(trace_id: str) -> dict[str, Any]:
        t = store.get(trace_id)
        if t is None:
            raise HTTPException(404, detail=f"no trace {trace_id!r} (unknown, or evicted)")
        out: dict[str, Any] = jsonable_encoder(t)
        return out

    return app


def _first_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        e = exc.errors()[0]
        loc = ".".join(str(x) for x in e.get("loc", ()))
        return f"{loc}: {e.get('msg')}" if loc else str(e.get("msg"))
    return str(exc)


def _hash_body(body: AssembleIn) -> str:
    raw = json.dumps(body.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    return "req-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


app = create_app()
