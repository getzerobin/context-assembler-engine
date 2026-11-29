"""Schema: tokenizer-computed counts, validators, and the manifest() shape from the brief."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import tiktoken
from pydantic import ValidationError

from assembler.schema import (
    Action,
    AssemblyRequest,
    AssemblyResult,
    ChatMessage,
    CompressionMode,
    ContextItem,
    DecisionReason,
    ItemDecision,
    Priority,
    Source,
    make_item,
)
from assembler.tokenizer import Tokenizer, get_tokenizer

TEXT = "Scott Derrickson is an American director, screenwriter and producer."


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return get_tokenizer("o200k_base")


def _item(tok: Tokenizer, **kw: Any) -> ContextItem:
    fields: dict[str, Any] = {
        "id": "x",
        "source": Source.retrieval,
        "content": TEXT,
        "created_at": 3,
    }
    fields.update(kw)
    return make_item(tok, **fields)


# ContextItem


def test_make_item_computes_token_count(tok: Tokenizer) -> None:
    it = _item(tok)
    assert it.token_count == tok.count(TEXT) > 0
    assert it.tokenizer_name == "tiktoken:o200k_base"


def test_caller_token_count_is_ignored(tok: Tokenizer) -> None:
    assert _item(tok, token_count=1).token_count == tok.count(TEXT)


def test_direct_construction_without_tokenizer_rejected() -> None:
    with pytest.raises(ValidationError, match="tokenizer"):
        ContextItem(id="x", source=Source.memory, content="hi", token_count=1, created_at=0)  # type: ignore[call-arg]


def test_pinned_rejects_compressible(tok: Tokenizer) -> None:
    with pytest.raises(ValidationError, match="pinned"):
        _item(
            tok,
            priority=Priority.pinned,
            compressible=True,
            compression_modes=[CompressionMode.truncate_tail],
        )


def test_pinned_item_ok_and_frozen(tok: Tokenizer) -> None:
    it = _item(tok, source=Source.system, priority=Priority.pinned)
    with pytest.raises(ValidationError):
        it.content = "tampered"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("compressible", "modes"),
    [
        (True, []),
        (False, [CompressionMode.extractive]),
        (True, [CompressionMode.none]),
        (True, [CompressionMode.extractive, CompressionMode.extractive]),
    ],
)
def test_compression_mode_consistency(
    tok: Tokenizer, compressible: bool, modes: list[CompressionMode]
) -> None:
    with pytest.raises(ValidationError):
        _item(tok, compressible=compressible, compression_modes=modes)


def test_compressible_item_ok(tok: Tokenizer) -> None:
    it = _item(
        tok,
        compressible=True,
        compression_modes=[CompressionMode.extractive, CompressionMode.truncate_tail],
    )
    assert it.compressible


def test_created_at_accepts_datetime_or_turn_index(tok: Tokenizer) -> None:
    assert _item(tok, created_at=7).created_at == 7
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    assert _item(tok, created_at=ts).created_at == ts


def test_assembler_never_reads_is_gold() -> None:
    """Gold labels are eval-only. The assembler package must not mention them."""
    root = Path(__file__).resolve().parents[1] / "assembler"
    offenders = [p.name for p in root.rglob("*.py") if "is_gold" in p.read_text("utf-8")]
    assert offenders == []


# AssemblyRequest


def test_request_rejects_duplicate_ids(tok: Tokenizer) -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        AssemblyRequest(
            request_id="r",
            query="q",
            items=[_item(tok), _item(tok)],
            model_window=8000,
            budget=4000,
        )


def test_request_rejects_reserve_ge_window(tok: Tokenizer) -> None:
    with pytest.raises(ValidationError):
        AssemblyRequest(
            request_id="r", query="q", items=[], model_window=1000, budget=900, output_reserve=1000
        )


def test_request_rejects_mixed_tokenizers(tok: Tokenizer) -> None:
    other = make_item(
        get_tokenizer("cl100k_base"), id="y", source=Source.memory, content="m", created_at=0
    )
    with pytest.raises(ValidationError, match="tokenizers"):
        AssemblyRequest(
            request_id="r", query="q", items=[_item(tok), other], model_window=8000, budget=4000
        )


# ItemDecision


def test_decision_consistency() -> None:
    with pytest.raises(ValidationError):  # dropped but still has tokens
        ItemDecision(
            item_id="a", source=Source.history, action=Action.dropped,
            original_tokens=10, final_tokens=10, reason=DecisionReason.low_utility,
        )  # fmt: skip
    with pytest.raises(ValidationError):  # compressed but did not shrink
        ItemDecision(
            item_id="a", source=Source.history, action=Action.compressed,
            original_tokens=10, final_tokens=10, position=0,
            reason=DecisionReason.compressed_to_fit,
        )  # fmt: skip


# AssemblyResult


def _result(**kw: Any) -> AssemblyResult:
    fields: dict[str, Any] = {
        "trace_id": "a91f",
        "messages": [ChatMessage(role="user", content="q")],
        "prompt_text": "q",
        "used_tokens": 3712,
        "reserved_output": 512,
        "budget": 4000,
        "model_window": 8000,
        "per_source_tokens": {Source.memory: 88},
        "decisions": [
            ItemDecision(
                item_id="mem-12",
                source=Source.memory,
                action=Action.kept,
                original_tokens=88,
                final_tokens=88,
                score=0.81,
                reason=DecisionReason.high_utility,
                position=0,
            ),
            ItemDecision(
                item_id="hist-03",
                source=Source.history,
                action=Action.dropped,
                original_tokens=40,
                final_tokens=0,
                score=0.12,
                reason=DecisionReason.low_utility,
            ),
        ],  # fmt: skip
        "policy_name": "static",
        "latency_ms": 1.5,
    }
    fields.update(kw)
    return AssemblyResult(**fields)


def test_manifest_matches_brief_shape() -> None:
    m = _result().manifest()
    assert set(m) == {"trace_id", "budget", "used", "reserved_output", "included", "dropped"}
    assert m["included"] == [
        {"id": "mem-12", "source": "memory", "tokens": 88, "score": 0.81, "action": "kept"}
    ]
    assert m["dropped"] == [{"id": "hist-03", "reason": "low_utility", "score": 0.12}]
    assert (m["trace_id"], m["budget"], m["used"], m["reserved_output"]) == (
        "a91f",
        4000,
        3712,
        512,
    )


def test_result_cannot_represent_overflow() -> None:
    with pytest.raises(ValidationError, match="overflow"):
        _result(used_tokens=4001)  # used > budget
    with pytest.raises(ValidationError, match="overflow"):
        _result(budget=9000, used_tokens=7600, reserved_output=512)  # over window (8000)
    # the brief's example: 3712 used + 512 reserved against a 4000 prompt budget is legal
    assert _result(used_tokens=4000).used_tokens == 4000
    assert _result(budget=8000, used_tokens=7488, reserved_output=512).used_tokens == 7488


# Swapping the tokenizer is a one-argument change

MULTILINGUAL = (
    "Unicode: 日本語のテキスト, naïve café 👋🏽 — Scott Derrickson directed Doctor Strange."
)


def test_swapping_tokenizer_is_one_argument() -> None:
    """The same make_item call with only the tokenizer argument changed gives each
    tokenizer's own exact count, and the counts really differ."""
    fields: dict[str, Any] = {
        "id": "doc-1",
        "source": Source.retrieval,
        "content": MULTILINGUAL,
        "created_at": 0,
    }

    o200k = make_item(get_tokenizer("o200k_base"), **fields)
    cl100k = make_item(get_tokenizer("cl100k_base"), **fields)

    assert o200k.token_count == len(
        tiktoken.get_encoding("o200k_base").encode_ordinary(MULTILINGUAL)
    )
    assert cl100k.token_count == len(
        tiktoken.get_encoding("cl100k_base").encode_ordinary(MULTILINGUAL)
    )
    assert o200k.token_count != cl100k.token_count  # 24 vs 27: the tokenizer really matters
    assert (o200k.tokenizer_name, cl100k.tokenizer_name) == (
        "tiktoken:o200k_base",
        "tiktoken:cl100k_base",
    )
