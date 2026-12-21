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

import os
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder

from assembler.assemble import TraceStore
from assembler.budget import POLICIES
from assembler.compress import default_compressors
from assembler.config import get_settings
from assembler.order import ORDERINGS
from assembler.schema import CompressionMode
from assembler.scoring import BM25Scorer, ScoringParams, UtilityScorer
from assembler.tokenizer import Tokenizer, default_tokenizer
from service.core import (  # noqa: F401  (the wire schemas are re-exported from here)
    AssembleError,
    AssembleIn,
    AssembleOut,
    DroppedOut,
    IncludedOut,
    ItemIn,
    PoliciesOut,
    PolicyOut,
    run_assembly,
)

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
        scorer, compressors = scoring()
        try:
            r = run_assembly(
                body, tok, scorer, compressors, store, default_window=settings.CONTEXT_WINDOW
            )
        except AssembleError as exc:
            raise HTTPException(422, detail=exc.detail) from exc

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


app = create_app()
