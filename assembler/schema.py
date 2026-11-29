"""Pydantic models for context items, assembly requests and result manifests.

Invariants enforced here, so the rest of the pipeline can rely on them:

* ``ContextItem.token_count`` always comes from a real tokenizer. Items can only be built
  through :func:`make_item` (or ``model_validate`` with a tokenizer in the validation context).
  Any ``token_count`` the caller passes is ignored and recomputed.
* Items are frozen, so pinned content cannot be changed after construction.
* An :class:`AssemblyResult` cannot represent an overflow. Its validator rejects
  ``used_tokens > budget`` and ``used_tokens + reserved_output > model_window``.

Budget semantics: ``budget`` caps the *prompt* only (the brief's example manifest has 3712 used
+ 512 reserved against a 4000 budget). The output reserve comes out of the model window.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from assembler.tokenizer import Tokenizer


class Source(StrEnum):
    system = "system"
    history = "history"
    memory = "memory"
    retrieval = "retrieval"
    tool = "tool"
    user_turn = "user_turn"


class Priority(StrEnum):
    pinned = "pinned"  # must always be included, verbatim
    scored = "scored"  # competes for budget on utility


class CompressionMode(StrEnum):
    none = "none"
    truncate_tail = "truncate_tail"  # cut the tail and keep the beginning
    truncate_head = "truncate_head"  # cut the head and keep the end
    extractive = "extractive"  # keep the most relevant sentences
    summarize = "summarize"  # LLM summary (injected and cached)
    json = "json"  # structured tool output: prune empties, keep top-k array elements, minify


class Action(StrEnum):
    kept = "kept"
    compressed = "compressed"
    dropped = "dropped"


class DecisionReason(StrEnum):
    pinned = "pinned"
    high_utility = "high_utility"
    low_utility = "low_utility"
    over_source_budget = "over_source_budget"
    over_global_budget = "over_global_budget"
    duplicate = "duplicate"
    compressed_to_fit = "compressed_to_fit"
    included = "included"  # baselines: kept because it fit (no utility involved)
    fills_leftover = "fills_leftover"  # added after the final recount: it still fit


_TOKENIZER_CTX_KEY = "tokenizer"


class ContextItem(BaseModel):
    """One candidate piece of context.

    ``metadata`` carries source-specific extras (``role`` for history, ``title`` for retrieval,
    and so on). The eval harness also puts its ground-truth labels here. The assembler must
    never read those labels, and a test enforces this.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    source: Source
    content: str
    token_count: int = Field(ge=0)
    tokenizer_name: str
    created_at: datetime | int  # wall-clock time, or a turn index (higher means newer)
    priority: Priority = Priority.scored
    compressible: bool = False
    compression_modes: list[CompressionMode] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _count_with_tokenizer(cls, data: Any, info: ValidationInfo) -> Any:
        tok = (info.context or {}).get(_TOKENIZER_CTX_KEY)
        if not isinstance(tok, Tokenizer):
            raise ValueError(
                "ContextItem must be built with a tokenizer: use make_item(tokenizer, ...) "
                "or model_validate(data, context={'tokenizer': tok})"
            )
        if not isinstance(data, dict):
            raise TypeError("ContextItem expects a mapping of fields")
        data = dict(data)
        content = data.get("content")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        # Never trust a caller-supplied count; always recount.
        data["token_count"] = tok.count(content)
        data["tokenizer_name"] = tok.name
        return data

    @model_validator(mode="after")
    def _check_compression(self) -> ContextItem:
        if self.priority is Priority.pinned and self.compressible:
            raise ValueError(f"pinned item {self.id!r} cannot be compressible")
        if self.source is Source.user_turn and self.priority is not Priority.pinned:
            raise ValueError(f"user_turn item {self.id!r} must be pinned (it is the question)")
        if CompressionMode.none in self.compression_modes:
            raise ValueError("'none' is implied by an empty compression_modes list")
        if self.compressible and not self.compression_modes:
            raise ValueError(f"compressible item {self.id!r} must list its compression_modes")
        if not self.compressible and self.compression_modes:
            raise ValueError(f"item {self.id!r} lists compression_modes but compressible=False")
        if len(set(self.compression_modes)) != len(self.compression_modes):
            raise ValueError("duplicate compression_modes")
        return self


def make_item(tokenizer: Tokenizer, **fields: Any) -> ContextItem:
    """Build a :class:`ContextItem`, computing ``token_count`` with ``tokenizer``."""
    return ContextItem.model_validate(fields, context={_TOKENIZER_CTX_KEY: tokenizer})


class AssemblyRequest(BaseModel):
    """Input to the assembler.

    ``budget`` caps the prompt and may be smaller than the window. The prompt limit is
    ``min(budget, model_window - reserved_output)`` (see ``assembler.budget``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(min_length=1)
    query: str
    items: list[ContextItem]
    model_window: int = Field(gt=0)
    budget: int = Field(gt=0)
    output_reserve: int | None = Field(default=None, ge=0)  # None: policy decides
    policy: str = "static"
    seed: int = 42

    @model_validator(mode="after")
    def _check(self) -> AssemblyRequest:
        ids = [it.id for it in self.items]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate item ids: {dupes}")
        if self.output_reserve is not None and self.output_reserve >= self.model_window:
            raise ValueError("output_reserve must be smaller than model_window")
        tok_names = {it.tokenizer_name for it in self.items}
        if len(tok_names) > 1:
            raise ValueError(f"items were counted with different tokenizers: {sorted(tok_names)}")
        return self


class ItemDecision(BaseModel):
    """What the assembler did with one item, and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    source: Source
    action: Action
    original_tokens: int = Field(ge=0)
    final_tokens: int = Field(ge=0)
    score: float | None = None
    reason: DecisionReason
    position: int | None = Field(default=None, ge=0)
    target_tokens: int | None = Field(default=None, ge=0)  # compressed: the allotted target

    @model_validator(mode="after")
    def _consistent(self) -> ItemDecision:
        if self.action is Action.dropped:
            if self.final_tokens != 0 or self.position is not None:
                raise ValueError("dropped items have final_tokens=0 and no position")
        else:
            if self.position is None:
                raise ValueError("included items need a prompt position")
            if self.action is Action.kept and self.final_tokens != self.original_tokens:
                raise ValueError("kept items must keep their original token count")
            if self.action is Action.compressed and self.final_tokens >= self.original_tokens:
                raise ValueError("compressed items must shrink")
            if self.target_tokens is not None and self.final_tokens > self.target_tokens:
                raise ValueError("compressed item exceeds its allotted target")
        return self


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class PromptSpan(BaseModel):
    """Where one rendered item sits in ``AssemblyResult.prompt_text`` (character offsets,
    ``prompt_text[start:end]`` is the item with its label and separator)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str  # the rendered item (a compressed copy has a ``~strategy`` suffix)
    original_id: str  # the request item (or summary) it stands for
    source: Source
    message: int = Field(ge=0)  # index into ``messages``
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class AssemblyResult(BaseModel):
    """Output of the assembler: the prompt (as chat messages and as flat text) plus a full trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trace_id: str
    messages: list[ChatMessage]
    prompt_text: str
    used_tokens: int = Field(ge=0)
    reserved_output: int = Field(ge=0)
    budget: int = Field(gt=0)
    model_window: int = Field(gt=0)
    per_source_tokens: dict[Source, int]
    decisions: list[ItemDecision]
    policy_name: str
    latency_ms: float = Field(ge=0)
    spans: list[PromptSpan] = Field(default_factory=list)

    @field_validator("per_source_tokens")
    @classmethod
    def _non_negative(cls, v: dict[Source, int]) -> dict[Source, int]:
        if any(n < 0 for n in v.values()):
            raise ValueError("per_source_tokens must be non-negative")
        return v

    @model_validator(mode="after")
    def _no_overflow(self) -> AssemblyResult:
        if self.used_tokens > self.budget:
            raise ValueError(f"overflow: used {self.used_tokens} > budget {self.budget}")
        if self.used_tokens + self.reserved_output > self.model_window:
            raise ValueError(
                f"overflow: used {self.used_tokens} + reserved {self.reserved_output} "
                f"> window {self.model_window}"
            )
        if sum(self.per_source_tokens.values()) > self.used_tokens:
            raise ValueError("per_source_tokens sum exceeds used_tokens")
        for sp in self.spans:
            if not sp.start <= sp.end <= len(self.prompt_text):
                raise ValueError(f"span of {sp.item_id!r} lies outside the prompt")
        return self

    def manifest(self) -> dict[str, Any]:
        """The compact manifest shape from the brief: included items in prompt order, plus the
        dropped items with their reasons."""
        included = sorted(
            (d for d in self.decisions if d.action is not Action.dropped),
            key=lambda d: d.position if d.position is not None else -1,
        )
        dropped = [d for d in self.decisions if d.action is Action.dropped]
        return {
            "trace_id": self.trace_id,
            "budget": self.budget,
            "used": self.used_tokens,
            "reserved_output": self.reserved_output,
            "included": [
                {
                    "id": d.item_id,
                    "source": d.source.value,
                    "tokens": d.final_tokens,
                    "score": d.score,
                    "action": d.action.value,
                }
                for d in included
            ],
            "dropped": [
                {"id": d.item_id, "reason": d.reason.value, "score": d.score} for d in dropped
            ],
        }


@dataclass(frozen=True, slots=True)
class ScoredItem:
    """An item paired with its utility score and its packing weight.

    ``weight`` is the number of tokens the item costs inside the rendered prompt, so it
    includes any per-item wrapper (header, separator). Use :meth:`of` for the plain case,
    where the weight is just ``item.token_count``.

    ``relevance`` is the item's relevance normalised per request (a z-score, so it does not
    depend on which relevance scorer produced it). Budget policies compare it with their
    relevance floor. ``None`` means "not provided"; policies then fall back to ``score``.
    """

    item: ContextItem
    score: float
    weight: int
    relevance: float | None = None

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise ValueError("weight must be non-negative")

    @classmethod
    def of(
        cls,
        item: ContextItem,
        score: float,
        weight: int | None = None,
        relevance: float | None = None,
    ) -> ScoredItem:
        return cls(item, score, item.token_count if weight is None else weight, relevance)
