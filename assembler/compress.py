"""Compression strategies that shrink one context item (or a run of history turns).

Pipeline stage: ... rank items, then **compress**, then pack.

Every :class:`Compressor` has ``compress(item, target_tokens, query, tokenizer) -> ContextItem``.
The result is a new item: the id gets a ``~<strategy>`` suffix, and ``metadata`` records
``compressed_from``, ``strategy`` and ``original_tokens``. Its ``token_count`` (content tokens,
counted by the real tokenizer) is always ``<= target_tokens``: each strategy re-counts its
output, and as a last resort the text is hard-truncated (``metadata.hard_truncated = True``).
Pinned and non-compressible items must never be passed in (asserted).

Strategies:

1. :class:`TruncateCompressor`: keep the head (cut the tail) or the tail (cut the head), at a
   sentence boundary.
2. :class:`ExtractiveCompressor`: score sentences against the query with the *same* relevance
   scorer as the utility, keep the best in original order; the title line of a retrieval
   paragraph is always kept.
3. :class:`SummarizeCompressor`: batches the oldest history turns into one "Conversation
   summary" item via an injected ``llm_fn(prompt) -> str`` (temperature 0 is the caller's
   contract). Summaries are cached on disk by ``sha256(prompt)`` under ``.cache/summaries``,
   so the same input never reaches the LLM twice. :class:`FakeLLM` is the offline test double.
4. :class:`JSONCompressor`: for tool outputs. Drops null and empty fields, keeps the top-k
   array elements by relevance, and minifies.

:class:`CompressionPolicy` defines *when* to compress (the packer applies it in M6).
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from assembler.schema import CompressionMode, ContextItem, Priority, ScoredItem, Source, make_item
from assembler.scoring import DEFAULT_RELEVANCE_FLOORS, BM25Scorer, Scorer
from assembler.tokenizer import Tokenizer

ID_SEP = "~"
GAP = " [...] "
CUT = "[...]"


@runtime_checkable
class Compressor(Protocol):
    name: str

    def compress(
        self, item: ContextItem, target_tokens: int, query: str, tokenizer: Tokenizer
    ) -> ContextItem: ...


def _assert_compressible(item: ContextItem) -> None:
    # an explicit raise, so the guarantee survives python -O
    if item.priority is Priority.pinned or not item.compressible:
        raise AssertionError(f"item {item.id!r} is pinned or not compressible")


def _finish(
    item: ContextItem,
    content: str,
    strategy: str,
    target: int,
    tok: Tokenizer,
    extra: dict[str, Any] | None = None,
) -> ContextItem:
    """Re-count, hard-truncate as a last resort, and build the compressed item."""
    if target < 0:
        raise ValueError("target_tokens must be non-negative")
    hard = False
    content = content.strip()
    if tok.count(content) > target:
        content = tok.truncate(content, target, keep="head")
        hard = True
    out = make_item(
        tok,
        id=f"{item.id}{ID_SEP}{strategy}",
        source=item.source,
        content=content,
        created_at=item.created_at,
        priority=Priority.scored,
        metadata={
            **item.metadata,
            "compressed_from": item.id,
            "strategy": strategy,
            "original_tokens": item.token_count,
            "hard_truncated": hard,
            **(extra or {}),
        },
    )
    if out.token_count > target:  # cannot happen: truncate() re-counts; kept as a hard guard
        raise AssertionError(f"compressed {item.id!r} to {out.token_count} > {target}")
    return out


# sentence units

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def units_with_breaks(text: str) -> list[tuple[str, bool]]:
    """Sentences for prose, lines for structured text: split on newlines first (JSON, logs,
    the title line of a paragraph), then each line into sentences. The flag says whether a
    unit starts a new line, so units can be re-joined faithfully."""
    out: list[tuple[str, bool]] = []
    for line in text.split("\n"):
        if line.strip():
            parts = [s for s in _SENTENCE_END.split(line.strip()) if s]
            out.extend((u, k == 0) for k, u in enumerate(parts))
    return out


def split_units(text: str) -> list[str]:
    return [u for u, _ in units_with_breaks(text)]


def join_units(units: Sequence[tuple[str, bool]], keep: Sequence[int]) -> str:
    """Join the kept units in order: a newline or space between neighbours, ``[...]`` at gaps
    and at a cut beginning or end."""
    parts: list[str] = []
    prev = -1
    for i in keep:
        if parts:
            parts.append(("\n" if units[i][1] else " ") if i == prev + 1 else GAP)
        elif i > 0:
            parts.append(CUT + " ")
        parts.append(units[i][0])
        prev = i
    if keep and keep[-1] < len(units) - 1:
        parts.append(" " + CUT)
    return "".join(parts)


# 1. truncation at a sentence boundary


@dataclass(frozen=True)
class TruncateCompressor:
    """``keep="head"`` keeps the beginning (``truncate_tail``); ``keep="tail"`` keeps the end
    (``truncate_head``). Whole sentences only; if not even one fits, hard truncation."""

    keep: Literal["head", "tail"] = "head"

    @property
    def name(self) -> str:
        return "truncate_tail" if self.keep == "head" else "truncate_head"

    def compress(
        self, item: ContextItem, target_tokens: int, query: str, tokenizer: Tokenizer
    ) -> ContextItem:
        _assert_compressible(item)
        units = units_with_breaks(item.content)
        order = range(len(units)) if self.keep == "head" else range(len(units) - 1, -1, -1)
        keep: list[int] = []
        best = ""
        for i in order:
            trial = sorted([*keep, i])
            body = join_units(units, trial)
            if tokenizer.count(body) > target_tokens:
                break
            keep, best = trial, body
        if not best:  # not even one sentence fits
            best = tokenizer.truncate(item.content, target_tokens, keep=self.keep)
        return _finish(item, best, self.name, target_tokens, tokenizer, {"kept_units": keep})


# 2. extractive sentence selection


def sentence_scores(
    scorer: Scorer, query: str, item: ContextItem, units: Sequence[str], tok: Tokenizer
) -> list[float]:
    """Score each unit with a :class:`~assembler.scoring.Scorer` (which takes items), so the
    same relevance model as the utility score can be reused."""
    pseudo = [
        make_item(tok, id=f"{item.id}#s{k}", source=item.source, content=u, created_at=0)
        for k, u in enumerate(units)
    ]
    return scorer.score(query, pseudo)


@dataclass(frozen=True)
class ExtractiveCompressor:
    """Greedily keep the highest-scoring sentences (ties: earlier first) in ORIGINAL order
    until the target; a sentence that would overflow is skipped so a shorter one may fit.
    The title line (first line) of a retrieval item is always kept first."""

    scorer: Scorer = field(default_factory=BM25Scorer)
    name: ClassVar[str] = "extractive"

    def compress(
        self, item: ContextItem, target_tokens: int, query: str, tokenizer: Tokenizer
    ) -> ContextItem:
        _assert_compressible(item)
        units = units_with_breaks(item.content)
        texts = [u for u, _ in units]
        if not units:
            return _finish(item, "", self.name, target_tokens, tokenizer)
        scores = sentence_scores(self.scorer, query, item, texts, tokenizer)
        order = sorted(range(len(units)), key=lambda k: (-scores[k], k))
        if item.source is Source.retrieval:
            order = [0, *(k for k in order if k != 0)]
        unit_tokens = [tokenizer.count(t) for t in texts]
        keep: list[int] = []
        best = ""
        used = 0
        for k in order:
            # cheap pre-check from cached per-unit counts; every accepted text is re-counted
            if used + unit_tokens[k] - 1 > target_tokens:
                continue
            trial = sorted([*keep, k])
            body = join_units(units, trial)
            n = tokenizer.count(body)
            if n <= target_tokens:
                keep, best, used = trial, body, n
        if not best:
            best = tokenizer.truncate(item.content, target_tokens, keep="head")
        return _finish(item, best, self.name, target_tokens, tokenizer, {"kept_units": keep})


# 3. LLM summarisation of old history

LLMFn = Callable[[str], str]

SUMMARY_PROMPT = (
    "Summarise the earlier part of this customer-support conversation in at most "
    "{max_tokens} tokens. Keep names, numbers, order and ticket ids, decisions and any open "
    "questions. Write plain sentences, no preamble.\n\nConversation:\n{turns}"
)


def render_turns(turns: Sequence[ContextItem]) -> str:
    return "\n".join(f"{t.metadata.get('role', 'user')}: {t.content}" for t in turns)


class FakeLLM:
    """Deterministic offline stand-in: returns the first sentence of each turn in the prompt.
    Counts its calls, so tests can check the cache."""

    name = "fake-llm"

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        body = prompt.split("Conversation:\n", 1)[-1]
        out = []
        for line in body.split("\n"):
            role, sep, text = line.partition(": ")
            units = split_units(text)
            if sep and units:
                out.append(f"{role} said: {units[0]}")
        return " ".join(out)


class SummaryCache:
    """In-memory plus on-disk cache keyed by ``sha256(model | prompt)``: one small text file
    per summary under ``directory``."""

    def __init__(self, directory: Path | None) -> None:
        self.directory = directory
        self._mem: dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            if key in self._mem:
                return self._mem[key]
        if self.directory is not None:
            path = self.directory / f"{key}.txt"
            if path.exists():
                text = path.read_text(encoding="utf-8")
                with self._lock:
                    self._mem[key] = text
                return text
        return None

    def put(self, key: str, text: str) -> None:
        with self._lock:
            self._mem[key] = text
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / f"{key}.txt").write_text(text, encoding="utf-8")


class SummarizeCompressor:
    """Summarise old history with an injected LLM. ``compress`` summarises one turn;
    :meth:`summarize_turns` folds the oldest N turns into one "Conversation summary" item.
    The query is deliberately *not* part of the prompt, so a summary is reusable (and cached)
    across questions in the same conversation."""

    name = "summarize"

    def __init__(
        self,
        llm_fn: LLMFn,
        cache_dir: Path | None = Path(".cache/summaries"),
        model_id: str | None = None,
    ) -> None:
        self.llm_fn = llm_fn
        self.model_id = model_id or getattr(llm_fn, "name", "llm")
        self.cache = SummaryCache(cache_dir)
        self.llm_calls = 0

    def _summarise(self, turns: Sequence[ContextItem], target: int) -> str:
        prompt = SUMMARY_PROMPT.format(max_tokens=max(target, 1), turns=render_turns(turns))
        key = hashlib.sha256(f"{self.model_id}\x00{prompt}".encode()).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        text = self.llm_fn(prompt).strip()
        self.llm_calls += 1
        self.cache.put(key, text)
        return text

    def compress(
        self, item: ContextItem, target_tokens: int, query: str, tokenizer: Tokenizer
    ) -> ContextItem:
        _assert_compressible(item)
        text = self._summarise([item], target_tokens)
        return _finish(item, text, self.name, target_tokens, tokenizer)

    def summarize_turns(
        self, turns: Sequence[ContextItem], target_tokens: int, tokenizer: Tokenizer
    ) -> ContextItem:
        """One "Conversation summary" item replacing ``turns`` (oldest first). Its token count
        is ``<= target_tokens``; ``metadata.summary_of`` lists the replaced ids."""
        if not turns:
            raise ValueError("no turns to summarise")
        for t in turns:
            _assert_compressible(t)
            if t.source is not Source.history:
                raise AssertionError(f"{t.id!r} is not a history turn")
        turns = sorted(turns, key=_turn_key)
        head = "Conversation summary: "
        body = self._summarise(turns, max(0, target_tokens - tokenizer.count(head)))
        first, last = turns[0], turns[-1]
        out = _finish(
            first,
            head + body,
            self.name,
            target_tokens,
            tokenizer,
            {
                "role": "summary",
                "summary_of": [t.id for t in turns],
                "original_tokens": sum(t.token_count for t in turns),
            },
        )
        return make_item(
            tokenizer,
            id=f"hist-summary-{first.id}-{last.id}",
            source=Source.history,
            content=out.content,
            created_at=last.created_at,
            metadata={**out.metadata, "compressed_from": [t.id for t in turns]},
        )


def _turn_key(it: ContextItem) -> tuple[int, Any, str]:
    return (0 if isinstance(it.created_at, int) else 1, it.created_at, it.id)


def oldest_turns(history: Sequence[ContextItem], n: int) -> list[ContextItem]:
    """The ``n`` oldest compressible history turns (by ``created_at``, then id)."""
    pool = [t for t in history if t.source is Source.history and t.compressible]
    return sorted(pool, key=_turn_key)[:n]


# 4. JSON tool outputs


def prune_empty(value: Any) -> Any:
    """Recursively drop ``None``, empty strings, lists and dicts."""
    if isinstance(value, dict):
        out = {k: prune_empty(v) for k, v in value.items()}
        return {k: v for k, v in out.items() if v not in (None, "", [], {})}
    if isinstance(value, list):
        out_l = [prune_empty(v) for v in value]
        return [v for v in out_l if v not in (None, "", [], {})]
    return value


def minify(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class JSONCompressor:
    """Prune empties, keep the ``top_k`` most relevant elements of every array (in original
    order), minify. If that is still too big, ``k`` shrinks to 1; then hard truncation.
    Content that is not JSON falls back to :class:`ExtractiveCompressor` on its lines."""

    scorer: Scorer = field(default_factory=BM25Scorer)
    top_k: int = 3
    name: ClassVar[str] = "json"

    def _select(self, value: Any, k: int, query: str, tok: Tokenizer, item: ContextItem) -> Any:
        if isinstance(value, dict):
            return {key: self._select(v, k, query, tok, item) for key, v in value.items()}
        if isinstance(value, list):
            kids = [self._select(v, k, query, tok, item) for v in value]
            if len(kids) <= k:
                return kids
            scores = sentence_scores(self.scorer, query, item, [minify(x) for x in kids], tok)
            best = sorted(range(len(kids)), key=lambda j: (-scores[j], j))[:k]
            return [kids[j] for j in sorted(best)]
        return value

    def compress(
        self, item: ContextItem, target_tokens: int, query: str, tokenizer: Tokenizer
    ) -> ContextItem:
        _assert_compressible(item)
        try:
            data = json.loads(item.content)
        except (ValueError, TypeError):
            out = ExtractiveCompressor(self.scorer).compress(item, target_tokens, query, tokenizer)
            return out.model_copy(update={"metadata": {**out.metadata, "json_fallback": True}})
        pruned = prune_empty(data)
        text = minify(pruned)
        k_used: int | None = None
        if tokenizer.count(text) > target_tokens:
            for k in range(self.top_k, 0, -1):
                text = minify(self._select(pruned, k, query, tokenizer, item))
                k_used = k
                if tokenizer.count(text) <= target_tokens:
                    break
        return _finish(item, text, self.name, target_tokens, tokenizer, {"top_k": k_used})


# when to compress (applied by the packer in M6)


class CompressionPolicy(BaseModel):
    """Decides which items are compression candidates and with which strategy.

    An item is a candidate when (a) it is valuable, i.e. its normalised relevance is at
    least ``relevance_floor`` (or its utility is at least ``min_utility`` when no normalised
    relevance is available), but its weight exceeds the remaining budget of its source; or
    (b) it is a history turn older than ``history_age_k`` turns (old turns get summarised).
    """

    model_config = ConfigDict(frozen=True)

    relevance_floor: float = DEFAULT_RELEVANCE_FLOORS["hybrid"]
    min_utility: float = 0.5
    history_age_k: int = Field(default=10, ge=0)
    summarize_batch: int = Field(default=8, ge=1)  # oldest N turns per summary

    def is_valuable(self, si: ScoredItem) -> bool:
        if si.relevance is not None:
            return si.relevance >= self.relevance_floor
        return si.score >= self.min_utility

    def is_old_history(self, item: ContextItem, now_turn: int) -> bool:
        return (
            item.source is Source.history
            and isinstance(item.created_at, int)
            and now_turn - item.created_at > self.history_age_k
        )

    def is_candidate(self, si: ScoredItem, remaining_source_budget: int, now_turn: int) -> bool:
        it = si.item
        if it.priority is Priority.pinned or not it.compressible:
            return False
        too_big = self.is_valuable(si) and si.weight > remaining_source_budget
        return too_big or self.is_old_history(it, now_turn)

    def strategy_for(self, item: ContextItem, now_turn: int) -> CompressionMode | None:
        """The preferred strategy the item allows: old history -> summarize, tool -> json,
        then extractive, truncate_tail, truncate_head."""
        allowed = set(item.compression_modes)
        prefs: list[CompressionMode] = []
        if self.is_old_history(item, now_turn):
            prefs.append(CompressionMode.summarize)
        if item.source is Source.tool:
            prefs.append(CompressionMode.json)
        prefs += [
            CompressionMode.extractive,
            CompressionMode.truncate_tail,
            CompressionMode.truncate_head,
        ]
        return next((m for m in prefs if m in allowed), None)


def default_compressors(
    scorer: Scorer | None = None,
    llm_fn: LLMFn | None = None,
    cache_dir: Path | None = Path(".cache/summaries"),
) -> dict[CompressionMode, Compressor]:
    """The strategy registry the packer uses. ``scorer`` should be the utility's relevance
    scorer; ``summarize`` is only available when an ``llm_fn`` is injected."""
    sc = scorer or BM25Scorer()
    out: dict[CompressionMode, Compressor] = {
        CompressionMode.truncate_tail: TruncateCompressor("head"),
        CompressionMode.truncate_head: TruncateCompressor("tail"),
        CompressionMode.extractive: ExtractiveCompressor(sc),
        CompressionMode.json: JSONCompressor(sc),
    }
    if llm_fn is not None:
        out[CompressionMode.summarize] = SummarizeCompressor(llm_fn, cache_dir)
    return out
