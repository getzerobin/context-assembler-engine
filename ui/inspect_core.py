"""Pure logic behind the Streamlit inspector (no Streamlit import, so it is unit-tested).

``inspect_session`` runs one session through one method at one budget and returns everything
the UI shows: the per-source token bar, the budget plan, the ordered prompt split into
per-item segments, and the dropped items with their reasons. Gold labels (eval-only ground
truth) are attached afterwards for display; the assembler never sees them.
"""

from __future__ import annotations

import io
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any

from pydantic import ValidationError

from assembler.assemble import TraceStore, assemble
from assembler.baselines import arrival_order_fill, truncate_oldest
from assembler.budget import POLICIES, get_policy
from assembler.compress import default_compressors
from assembler.order import ORDERINGS, get_ordering
from assembler.schema import (
    Action,
    AssemblyRequest,
    AssemblyResult,
    CompressionMode,
    Priority,
    Source,
)
from assembler.scoring import UtilityScorer
from assembler.tokenizer import Tokenizer
from eval.llm import CachedLLM
from eval.make_sessions import Session
from eval.metrics import memory_recall, paragraph_recall, sentence_recall
from eval.sysmem import free_ram_gb
from service.core import AssembleError, AssembleIn, ItemIn, first_error, run_assembly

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


def inspection_from_result(
    method: str,
    budget: int,
    r: AssemblyResult,
    store: TraceStore | None,
    labels: Mapping[str, str] | None = None,
    recall: dict[str, float] | None = None,
) -> Inspection:
    """Everything the page shows for one result: manifest rows, segments, per-source bar."""
    labels = labels or {}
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
    return Inspection(
        method=method,
        budget=budget,
        result=r,
        trace=store.get(r.trace_id) if store is not None else None,
        per_source=per_source_tokens(r),
        segments=segments(r, labels),
        included=included,
        dropped=dropped,
        recall=recall or {},
    )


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
    g = session.gold
    recall = {
        "paragraph_recall": paragraph_recall(r, g.gold_doc_ids),
        "sentence_recall": sentence_recall(r, g.supporting_sentences),
        "memory_recall": memory_recall(r, g.relevant_memory_ids),
    }
    return inspection_from_result(method, budget, r, store, gold_labels(session), recall)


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


# Playground: a request typed into the page, run through the same path as POST /assemble.

PLAYGROUND_SOURCES: tuple[str, ...] = (
    Source.system.value,
    Source.history.value,
    Source.memory.value,
    Source.retrieval.value,
    Source.tool.value,
)
TABLE_COLUMNS = ("id", "source", "role", "content", "created_at", "compressible")
SYSTEM_ID, QUESTION_ID = "sys", "q"
# the modes the synthetic sessions give each source (eval/make_sessions.py)
DEFAULT_MODES: Mapping[str, list[CompressionMode]] = {
    "history": [CompressionMode.summarize, CompressionMode.truncate_tail],
    "retrieval": [CompressionMode.extractive, CompressionMode.truncate_tail],
    "tool": [CompressionMode.json, CompressionMode.extractive, CompressionMode.truncate_tail],
    "memory": [CompressionMode.extractive, CompressionMode.truncate_tail],
    "system": [CompressionMode.extractive, CompressionMode.truncate_tail],
}
DEFAULT_SYSTEM_PROMPT = (
    "You are a customer support assistant. You help customers with orders, billing, accounts "
    "and general questions, including factual questions they ask during a conversation. You "
    "have access to the conversation history, stored user memory, retrieved documents and "
    "tool outputs.\n\nGuidelines:\n"
    "- Answer the user's current question first; only then address earlier open issues.\n"
    "- Ground factual answers in the provided documents and tool outputs rather than prior "
    "knowledge.\n"
    "- Prefer short answers: a direct answer in one sentence, then a brief justification."
)
EXAMPLE_QUESTION = "What is the capital of France?"
EXAMPLE_ROWS: tuple[dict[str, Any], ...] = (
    {"id": "hist-1", "source": "history", "role": "user",
     "content": "Hi! I'm planning a trip to Europe next month and have a geography question.",
     "created_at": 1, "compressible": True},
    {"id": "mem-1", "source": "memory", "role": "",
     "content": "The customer prefers email.", "created_at": 0, "compressible": False},
    {"id": "doc-1", "source": "retrieval", "role": "",
     "content": "Paris is the capital of France.", "created_at": 2, "compressible": True},
    {"id": "doc-2", "source": "retrieval", "role": "",
     "content": "Bananas are rich in potassium.", "created_at": 2, "compressible": True},
    {"id": "tool-1", "source": "tool", "role": "order_lookup",
     "content": '{"order_id": "A-1042", "status": "shipped", "carrier": "", "items": []}',
     "created_at": 2, "compressible": True},
)  # fmt: skip


def error_parts(exc: AssembleError) -> tuple[str, str]:
    """(code, message) for display: ``pinned_items_do_not_fit``, ``invalid_row``, ..."""
    d = exc.detail
    if isinstance(d, dict):
        return d.get("error", "invalid_request"), d.get("message", "")
    return "invalid_request", d


def _invalid(message: str) -> AssembleError:
    return AssembleError({"error": "invalid_row", "message": message})


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == ""


def _turn(v: Any, row: int) -> int:
    if _blank(v):
        return 0
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise _invalid(f"row {row}: created_at must be a turn number, not {v!r}") from None
    if not f.is_integer():
        raise _invalid(f"row {row}: created_at must be a whole turn number, not {v!r}")
    return int(f)


def _flag(v: Any) -> bool:
    if _blank(v):
        return False
    if isinstance(v, str):
        return v.strip().lower() in {"true", "1", "yes", "y"}
    return bool(v)


def playground_body(
    question: str,
    system_prompt: str,
    rows: Sequence[Mapping[str, Any]],
    budget: int,
    policy: str = "adaptive",
    ordering: str = "edges",
    output_reserve: int | None = None,
    model_window: int | None = None,
) -> AssembleIn:
    """The page's inputs as a ``POST /assemble`` body.

    The question becomes the pinned ``user_turn`` (newest turn), the system prompt a pinned
    ``system`` item, and every table row with content a scored item. Only the columns in
    ``TABLE_COLUMNS`` are read: a token count in the table is ignored, because the server
    counts. Rows with empty content are skipped. Raises :class:`AssembleError` (code
    ``invalid_row``) for a bad source, turn number or duplicate id."""
    if not question.strip():
        raise _invalid("type a question: it becomes the pinned user turn")
    items: list[ItemIn] = []
    if system_prompt.strip():
        items.append(
            ItemIn(id=SYSTEM_ID, source=Source.system, content=system_prompt,
                   priority=Priority.pinned)
        )  # fmt: skip
    seen = {SYSTEM_ID, QUESTION_ID}
    newest = 0
    for n, row in enumerate(rows, 1):
        content = "" if _blank(row.get("content")) else str(row.get("content"))
        if not content.strip():
            continue
        source = "" if _blank(row.get("source")) else str(row.get("source")).strip()
        if source not in PLAYGROUND_SOURCES:
            raise _invalid(f"row {n}: source must be one of {', '.join(PLAYGROUND_SOURCES)}")
        item_id = f"{source}-{n}" if _blank(row.get("id")) else str(row.get("id")).strip()
        if item_id in seen:
            raise _invalid(
                f"row {n}: id {item_id!r} is used twice ({SYSTEM_ID!r} and {QUESTION_ID!r} "
                "are taken by the system prompt and the question)"
            )
        seen.add(item_id)
        turn = _turn(row.get("created_at"), n)
        newest = max(newest, turn)
        role = "" if _blank(row.get("role")) else str(row.get("role")).strip()
        metadata: dict[str, Any] = {}
        if source == "history":
            metadata["role"] = role if role in ("user", "assistant") else "user"
        elif source == "tool" and role:
            metadata["tool_name"] = role
        compressible = _flag(row.get("compressible"))
        items.append(
            ItemIn(
                id=item_id,
                source=Source(source),
                content=content,
                created_at=turn,
                compressible=compressible,
                compression_modes=list(DEFAULT_MODES[source]) if compressible else [],
                metadata=metadata,
            )
        )
    items.append(
        ItemIn(id=QUESTION_ID, source=Source.user_turn, content=question,
               priority=Priority.pinned, created_at=newest + 1)
    )  # fmt: skip
    try:
        return AssembleIn(
            items=items,
            budget=budget,
            policy=policy,
            ordering=ordering,
            output_reserve=output_reserve,
            model_window=model_window,
        )
    except ValidationError as exc:
        raise AssembleError(first_error(exc)) from exc


def rows_from_session(session: Session) -> tuple[str, str, list[dict[str, Any]]]:
    """(system prompt, question, table rows) from a session, ready to edit in the table.

    Pinned system items (the prompt and the safety rules) join into the one system prompt."""
    system, question, rows = [], "", []
    for it in session.request.items:
        if it.source is Source.user_turn:
            question = it.content
        elif it.priority is Priority.pinned and it.source is Source.system:
            system.append(it.content)
        else:
            role = it.metadata.get("role") or it.metadata.get("tool_name") or ""
            turn = it.created_at if isinstance(it.created_at, int) else 0
            rows.append({"id": it.id, "source": it.source.value, "role": str(role),
                         "content": it.content, "created_at": turn,
                         "compressible": it.compressible})  # fmt: skip
    return "\n\n".join(system), question, rows


def run_playground(
    body: AssembleIn,
    method: str,
    tok: Tokenizer,
    scorer: UtilityScorer,
    default_window: int = 128_000,
) -> Inspection:
    """Assemble ``body`` with a policy (``body.policy`` is replaced by ``method``) or a
    baseline, through ``service.core.run_assembly``. Raises :class:`AssembleError`."""
    store = TraceStore(max_items=4)
    baseline: Callable[[AssemblyRequest], AssemblyResult] | None = None
    if method == "truncate_oldest":
        baseline = lambda req: truncate_oldest(req, tok, trace_store=None)  # noqa: E731
    elif method == "arrival_order_fill":
        baseline = lambda req: arrival_order_fill(req, tok, trace_store=None)  # noqa: E731
    elif method in POLICIES:
        body = body.model_copy(update={"policy": method})
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    comps = default_compressors(scorer.relevance, llm_fn=None)  # assembly never calls an LLM
    r = run_assembly(body, tok, scorer, comps, store, default_window, baseline=baseline)
    return inspection_from_result(method, body.budget, r, store)


# "Ask the model": the exact rendered prompt to a local Ollama model.

MIN_FREE_GB = 1.5


@dataclass(frozen=True)
class Answer:
    text: str
    prompt_tokens: int | None  # as reported by Ollama
    used_tokens: int  # as counted by the assembler
    output_tokens: int
    seconds: float  # this call (a cache hit takes milliseconds)
    model_seconds: float | None  # the original model call
    cached: bool


@dataclass(frozen=True)
class AskBlocked:
    reason: str  # "low_memory" | "too_long" | "prompt_mismatch" | "error"
    message: str


def ask_model(
    result: AssemblyResult,
    llm: CachedLLM,
    min_free_gb: float = MIN_FREE_GB,
    free_ram: Callable[[], float | None] = free_ram_gb,
) -> Answer | AskBlocked:
    """Send the exact rendered prompt (``result.prompt_text``) to ``llm`` with
    ``max_tokens = result.reserved_output``. Never raises: a cached answer is returned
    without a memory check; otherwise low free RAM, a prompt longer than Ollama's
    ``num_ctx`` or a failed call come back as :class:`AskBlocked`."""
    msgs, max_tokens = result.messages, result.reserved_output
    payload = getattr(llm.llm, "payload", None)
    if payload is not None and payload(msgs, max_tokens).get("prompt") != result.prompt_text:
        return AskBlocked("prompt_mismatch", "the model would not see the exact assembled prompt")
    if not llm.has(msgs, max_tokens):
        num_ctx = getattr(llm.llm, "num_ctx", None)
        if num_ctx is not None and result.used_tokens + max_tokens > num_ctx:
            return AskBlocked(
                "too_long",
                f"prompt + answer ({result.used_tokens} + {max_tokens} tokens) exceeds the "
                f"model's context of {num_ctx}: Ollama would cut it silently. Lower the budget.",
            )
        free = free_ram()
        if free is not None and free < min_free_gb:
            return AskBlocked(
                "low_memory",
                f"free memory: {free:.1f} GB, below {min_free_gb} GB. Close other apps "
                "(browser tabs, IDE) and try again.",
            )
    t0 = time.perf_counter()
    try:
        c = llm.complete(msgs, max_tokens)
    except Exception as exc:  # Ollama down, model not pulled, timeout
        return AskBlocked(
            "error",
            f"the model call failed ({type(exc).__name__}: {exc}). Is Ollama running, and is "
            "the model pulled (`ollama pull qwen2.5:3b-instruct`)?",
        )
    return Answer(
        text=c.text.strip(),
        prompt_tokens=c.prompt_tokens,
        used_tokens=result.used_tokens,
        output_tokens=c.output_tokens,
        seconds=time.perf_counter() - t0,
        model_seconds=None if c.llm_ms is None else c.llm_ms / 1000,
        cached=c.cached,
    )


# Playground: documents from files

DOC_TYPES = ("txt", "md", "pdf")
DOC_CHUNK_TOKENS = 200
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class DocumentError(ValueError):
    """A file the playground cannot turn into text."""


def read_document(name: str, data: bytes) -> str:
    """The text of an uploaded ``.txt``, ``.md`` or ``.pdf`` file.

    PDFs need the optional ``pypdf`` package (``pip install pypdf``); a scanned PDF with
    no text layer comes back empty."""
    ext = PurePath(name).suffix.lower().lstrip(".")
    if ext in ("txt", "md"):
        return data.decode("utf-8-sig", errors="replace")
    if ext == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise DocumentError(f"{name}: reading PDFs needs pypdf (`pip install pypdf`)") from None
        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:  # corrupt or encrypted file
            raise DocumentError(f"{name}: cannot read this PDF ({exc})") from exc
    raise DocumentError(f"{name}: unsupported file type; use {', '.join(DOC_TYPES)}")


def _pack(pieces: Sequence[str], sep: str, tok: Tokenizer, max_tokens: int) -> list[str]:
    """Greedily join consecutive pieces while the joined text stays within ``max_tokens``."""
    out: list[str] = []
    cur = ""
    for p in pieces:
        joined = f"{cur}{sep}{p}" if cur else p
        if cur and tok.count(joined) > max_tokens:
            out.append(cur)
            cur = p
        else:
            cur = joined
    if cur:
        out.append(cur)
    return out


def _split_long(text: str, tok: Tokenizer, max_tokens: int) -> list[str]:
    """Pieces of one paragraph, each within ``max_tokens``: whole sentences where they fit,
    token windows for a sentence that is too long on its own."""
    if tok.count(text) <= max_tokens:
        return [text]
    pieces: list[str] = []
    for s in _SENTENCE_END.split(text):
        if tok.count(s) <= max_tokens:
            pieces.append(s)
        else:
            ids = tok.encode(s)
            pieces += [tok.decode(ids[i : i + max_tokens]).strip()
                       for i in range(0, len(ids), max_tokens)]  # fmt: skip
    return _pack([p for p in pieces if p], " ", tok, max_tokens)


def chunk_text(text: str, tok: Tokenizer, max_tokens: int = DOC_CHUNK_TOKENS) -> list[str]:
    """Split a document into chunks of about ``max_tokens`` tokens (by ``tok``), on paragraph
    boundaries where possible, then sentences, then token windows."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    pieces = [s for p in paragraphs if p for s in _split_long(p, tok, max_tokens)]
    return _pack(pieces, "\n\n", tok, max_tokens)


def _slug(name: str) -> str:
    stem = re.sub(r"[^a-z0-9]+", "-", PurePath(name).stem.lower()).strip("-")
    return stem[:40] or "doc"


def document_rows(
    name: str,
    text: str,
    tok: Tokenizer,
    max_tokens: int = DOC_CHUNK_TOKENS,
    created_at: int = 0,
    taken_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Table rows for a document: one compressible ``retrieval`` row per chunk, with ids
    ``<file-stem>-1``, ``-2``, ... that avoid ``taken_ids``."""
    taken = {str(i) for i in taken_ids}
    stem, n = _slug(name), 1
    base = stem
    while any(re.fullmatch(rf"{re.escape(base)}-\d+", i) for i in taken):  # same file again
        n += 1
        base = f"{stem}-v{n}"
    return [
        {"id": f"{base}-{n}", "source": Source.retrieval.value, "role": "", "content": chunk,
         "created_at": created_at, "compressible": True}
        for n, chunk in enumerate(chunk_text(text, tok, max_tokens), 1)
    ]  # fmt: skip


# Playground: a system prompt built from the inputs

_EXPLAIN = re.compile(r"^\s*(how|why|explain|describe|compare|what is the difference)\b", re.I)
_PAGE_MARK = re.compile(r"\s*\bpage\s+\d+\s*$", re.I)


def document_title(name: str, text: str) -> str:
    """A short title for an uploaded document: its first non-empty line (without a trailing
    "Page 1"), or the file name when the text has none."""
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    title = _PAGE_MARK.sub("", first).strip()
    if not title:
        title = re.sub(r"[_\s]+", " ", PurePath(name).stem).strip() or name
    return title if len(title) <= 80 else title[:77].rstrip() + "..."


def doc_stem(row_id: str) -> str:
    """``dashboard-summary-7`` -> ``dashboard-summary``: the document a chunk row came from."""
    return re.sub(r"-\d+$", "", row_id)


def auto_system_prompt(
    rows: Sequence[Mapping[str, Any]],
    question: str,
    titles: Mapping[str, str] | None = None,
) -> str:
    """A system prompt that describes the context actually given and fits the question.

    ``titles`` maps a document's row-id stem (see :func:`doc_stem`) to its title; rows of
    uploaded documents are named by title, other retrieval rows as "retrieved documents".
    Deterministic: the same rows and question always give the same prompt."""
    titles = titles or {}
    live = [r for r in rows if not _blank(r.get("content"))]
    present = {str(r.get("source")) for r in live}
    named = list(dict.fromkeys(
        titles[s] for r in live if r.get("source") == "retrieval"
        and (s := doc_stem(str(r.get("id") or ""))) in titles
    ))  # fmt: skip
    unnamed = any(r.get("source") == "retrieval" and doc_stem(str(r.get("id") or "")) not in titles
                  for r in live)  # fmt: skip

    if len(named) == 1:
        intro = f'You answer questions about the document "{named[0]}".'
    elif named:
        intro = "You answer questions about these documents: " + "; ".join(
            f'"{t}"' for t in named) + "."  # fmt: skip
    else:
        intro = "You are an assistant that answers the user's question from the given context."
    parts = []
    if named:
        parts.append("excerpts from " + ("that document" if len(named) == 1 else "those documents"))
    if unnamed:
        parts.append("retrieved documents")
    for src, what in (("history", "earlier conversation turns"),
                      ("memory", "stored notes about the user"),
                      ("tool", "tool outputs")):  # fmt: skip
        if src in present:
            parts.append(what)
    context = ""
    if parts:
        listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        context = f" The context contains {listed}; only the most relevant parts are included."

    rules = [
        "Answer the user's question using only the provided context.",
        "If the context does not contain the answer, say so instead of guessing.",
        "Quote formulas, numbers, names and thresholds exactly as they appear.",
    ]
    if "history" in present:
        rules.append("Answer the current question first; earlier turns are background.")
    if _EXPLAIN.match(question or ""):
        rules.append("Explain briefly: at most three sentences, giving the key formula or "
                     "rule first.")  # fmt: skip
    else:
        rules.append("Be direct: one or two sentences.")
    return intro + context + "\n\nGuidelines:\n" + "\n".join(f"- {r}" for r in rules)


# Research inspector: plain-language summaries

METHOD_NAMES: Mapping[str, str] = {
    "adaptive": "Context Assembler: adaptive",
    "static": "Context Assembler: fixed shares",
    "global": "Context Assembler: one shared pool",
    "truncate_oldest": "Simple: keep the newest",
    "arrival_order_fill": "Simple: keep in arrival order",
}
METHOD_HELP: Mapping[str, str] = {
    "adaptive": "Splits the budget by what the question needs, then keeps the most useful parts.",
    "static": "Gives each kind of context a fixed share of the budget.",
    "global": "Lets all context compete for the whole budget on usefulness alone.",
    "truncate_oldest": "Drops the oldest context until the rest fits (a common default).",
    "arrival_order_fill": "Keeps context in the order it arrived until the budget is full.",
}


def method_name(method: str) -> str:
    return METHOD_NAMES.get(method, method)


def evidence_counts(inspection: Inspection) -> tuple[int, int]:
    """(kept, total) items of evidence: the gold paragraphs and relevant memories of the
    session (eval-only labels; the assembler never sees them)."""
    kept = sum(1 for d in inspection.included if d.get("gold"))
    return kept, kept + sum(1 for d in inspection.dropped if d.get("gold"))


def verdict(inspection: Inspection) -> tuple[str, str]:
    """(level, sentence) for the evidence that survived: level is success, warning or error."""
    kept, total = evidence_counts(inspection)
    if total == 0:
        return "success", "This case has no labelled evidence to check."
    if kept == total:
        return "success", (f"All {total} pieces of evidence needed for the answer made it into "
                           "the prompt, so the model has what it needs.")  # fmt: skip
    if kept == 0:
        return "error", (f"None of the {total} pieces of evidence made it into the prompt: the "
                         "model cannot find the answer.")  # fmt: skip
    return "warning", (f"Only {kept} of {total} pieces of evidence made it into the prompt: "
                       "the model may miss the answer.")  # fmt: skip


# Ask your documents: what happened, step by step

_PINNED = {Source.system.value, Source.user_turn.value}
_KIND = {"retrieval": "document chunk", "history": "conversation turn",
         "memory": "note about the user", "tool": "tool output"}  # fmt: skip


@dataclass(frozen=True)
class Step:
    title: str
    detail: str
    status: str  # "done", "skipped" or "failed"


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def pipeline_steps(
    ins: Inspection,
    scoring: str,
    answer: Answer | AskBlocked | None,
    model: str,
    reason_not_asked: str = "",
) -> list[Step]:
    """The four things one "Ask" does, with this run's numbers, in plain words.

    ``scoring`` names the scorer (e.g. "keyword matching (BM25)"); ``answer`` is the model's
    answer, why it was not given, or None with ``reason_not_asked`` when it was not asked."""
    rows = [*ins.included, *ins.dropped]
    candidates = [d for d in rows if d["source"] not in _PINNED]
    chunks = [d for d in candidates if d["source"] == "retrieval"]
    other = [d for d in candidates if d["source"] != "retrieval"]
    orig = lambda d: int(d.get("original_tokens") or d["tokens"])  # noqa: E731
    read = (f"{_n(len(chunks), 'document chunk')} ({sum(orig(d) for d in chunks):,} tokens)"
            if chunks else "no document chunks")  # fmt: skip
    if other:
        kinds = sorted({_KIND.get(d["source"], d["source"]) for d in other})
        read += f", plus {_n(len(other), 'other item')} ({', '.join(kinds)})"
    total = sum(orig(d) for d in candidates)
    collected = f"{read}: {total:,} tokens in all, to choose from." if other else (
        f"{read} to choose from.")  # fmt: skip
    steps = [Step("Collect the context", collected, "done")]

    if ins.method in BASELINES:
        how = (f"No scoring: the simple method ({method_name(ins.method)}) keeps pieces by "
               "position only.")  # fmt: skip
    else:
        how = f"Scored every piece against your question with {scoring}."
    steps.append(Step("Rank the pieces by relevance", how, "done"))

    r = ins.result
    kept = [d for d in ins.included if d["source"] not in _PINNED]
    comp = sum(d["action"] == "compressed" for d in kept)
    pinned = sum(d["tokens"] for d in ins.included if d["source"] in _PINNED)
    fit = (f"The budget is {r.budget:,} tokens. Your question and the system prompt always go "
           f"in ({pinned:,} tokens); then the best pieces were added until the budget was full: "
           f"kept {_n(len(kept), 'piece')}"
           + (f" ({comp} shortened to fit)" if comp else "")
           + f", left out {len(ins.dropped)}. The prompt is {r.used_tokens:,} tokens, and "
           f"{r.reserved_output:,} more are kept free for the answer.")  # fmt: skip
    steps.append(Step("Fit the best pieces into the budget", fit, "done"))

    if isinstance(answer, Answer):
        took = (f"from the cache (it took {answer.model_seconds:.0f} s the first time)"
                if answer.cached and answer.model_seconds is not None
                else f"in {answer.seconds:.0f} s")  # fmt: skip
        steps.append(Step("Ask the model", f"Sent exactly this prompt to {model}; it answered "
                          f"{took}.", "done"))  # fmt: skip
    elif isinstance(answer, AskBlocked):
        steps.append(Step("Ask the model", f"Not answered: {answer.message}", "failed"))
    else:
        steps.append(Step("Ask the model", reason_not_asked or "Not asked.", "skipped"))
    return steps
