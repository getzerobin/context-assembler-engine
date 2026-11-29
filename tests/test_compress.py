"""Compression: truncation, extractive, LLM summarisation (cached), JSON, and the policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from assembler.compress import (
    ID_SEP,
    CompressionPolicy,
    Compressor,
    ExtractiveCompressor,
    FakeLLM,
    JSONCompressor,
    SummarizeCompressor,
    TruncateCompressor,
    default_compressors,
    oldest_turns,
    prune_empty,
    split_units,
)
from assembler.schema import CompressionMode, ContextItem, Priority, ScoredItem, Source, make_item
from assembler.scoring import BM25Scorer
from assembler.tokenizer import get_tokenizer

TOK = get_tokenizer("o200k_base")
QUERY = "When was the New Marriage Law passed in China?"
PARA = (
    "New Marriage Law\n"
    "The New Marriage Law was a civil marriage law passed in the People's Republic of China "
    "on May 1, 1950. It was a radical change from existing patriarchal marriage traditions. "
    "It needed constant support from propaganda campaigns. Historians still debate its effect "
    "on rural families. The law was replaced in 1980."
)
ALL_MODES = [m for m in CompressionMode if m is not CompressionMode.none]


def _doc(content: str = PARA, id_: str = "doc-05", source: Source = Source.retrieval):
    return make_item(TOK, id=id_, source=source, content=content, created_at=0,
                     compressible=True, compression_modes=ALL_MODES)  # fmt: skip


def _turn(i: int, content: str, role: str = "user") -> ContextItem:
    return make_item(TOK, id=f"hist-{i:03d}", source=Source.history, content=content,
                     created_at=i, compressible=True,
                     compression_modes=[CompressionMode.summarize, CompressionMode.truncate_tail],
                     metadata={"role": role})  # fmt: skip


def _compressors(tmp: Path | None = None) -> list[Compressor]:
    return [
        TruncateCompressor("head"),
        TruncateCompressor("tail"),
        ExtractiveCompressor(BM25Scorer()),
        JSONCompressor(BM25Scorer()),
        SummarizeCompressor(FakeLLM(), cache_dir=tmp),
    ]


# the contract shared by every compressor


def test_result_is_a_new_item_with_provenance() -> None:
    it = _doc()
    for comp in _compressors():
        out = comp.compress(it, it.token_count // 2, QUERY, TOK)
        assert isinstance(comp, Compressor)
        # JSONCompressor on prose falls back to extractive and says so
        name = "extractive" if out.metadata.get("json_fallback") else comp.name
        assert out.id == f"doc-05{ID_SEP}{name}"
        assert out.metadata["compressed_from"] == "doc-05"
        assert out.metadata["strategy"] == name
        assert out.metadata["original_tokens"] == it.token_count
        assert out.token_count <= it.token_count // 2
        assert out.source is it.source and out.created_at == it.created_at
        assert not out.compressible  # a compressed item is never compressed again


def test_pinned_or_non_compressible_items_are_rejected() -> None:
    pinned = make_item(TOK, id="sys", source=Source.system, content=PARA, created_at=0,
                       priority=Priority.pinned)  # fmt: skip
    plain = make_item(TOK, id="mem", source=Source.memory, content=PARA, created_at=0)
    for comp in _compressors():
        for it in (pinned, plain):
            with pytest.raises(AssertionError):
                comp.compress(it, 10, QUERY, TOK)


_sentence = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc")), min_size=1, max_size=40
).map(lambda s: s.strip().capitalize() + ".")
_content = st.lists(_sentence, min_size=1, max_size=12).map(" ".join)


@settings(max_examples=300, deadline=None)
@given(content=_content, frac=st.floats(0.0, 1.2), which=st.integers(0, 4), query=_sentence)
def test_output_tokens_never_exceed_target(content, frac, which, query) -> None:
    it = _doc(content)
    target = int(it.token_count * frac)
    out = _compressors()[which].compress(it, target, query, TOK)
    assert out.token_count <= target
    assert out.token_count == TOK.count(out.content)  # a real count, not trusted
    again = _compressors()[which].compress(it, target, query, TOK)
    assert again.content == out.content  # deterministic


# 1. truncation at a sentence boundary


def test_truncate_keeps_whole_sentences_from_the_chosen_end() -> None:
    it = _doc()
    head = TruncateCompressor("head").compress(it, it.token_count // 2, QUERY, TOK)
    assert head.content.startswith("New Marriage Law\nThe New Marriage Law was")
    assert head.content.endswith("[...]") and not head.metadata["hard_truncated"]
    body = head.content.removesuffix("[...]").strip()
    assert all(u in split_units(PARA) for u in split_units(body))  # whole sentences only
    tail = TruncateCompressor("tail").compress(it, it.token_count // 2, QUERY, TOK)
    assert tail.content.startswith("[...]") and tail.content.endswith("replaced in 1980.")


def test_truncate_falls_back_to_token_level_cut() -> None:
    it = _doc("One extremely long sentence " + "with many words " * 50 + "end.")
    out = TruncateCompressor("head").compress(it, 10, QUERY, TOK)
    assert 0 < out.token_count <= 10
    assert out.metadata["kept_units"] == []  # no whole sentence fitted


# 2. extractive


def test_extractive_keeps_title_and_relevant_sentence_in_original_order() -> None:
    it = _doc()
    out = ExtractiveCompressor(BM25Scorer()).compress(it, it.token_count * 6 // 10, QUERY, TOK)
    assert out.content.startswith("New Marriage Law")
    assert "passed in the People's Republic of China on May 1, 1950." in out.content
    kept = out.metadata["kept_units"]
    assert kept == sorted(kept) and kept[0] == 0


@settings(max_examples=150, deadline=None)
@given(content=_content, frac=st.floats(0.2, 0.9), query=_sentence)
def test_extractive_preserves_sentence_order(content, frac, query) -> None:
    it = _doc(content)
    out = ExtractiveCompressor(BM25Scorer()).compress(it, int(it.token_count * frac), query, TOK)
    kept = out.metadata.get("kept_units", [])
    assert kept == sorted(set(kept))
    units = split_units(content)
    pos = 0
    for k in kept:  # every kept sentence appears verbatim, in its original order
        pos = out.content.find(units[k], pos)
        assert pos >= 0
        pos += len(units[k])


def test_extractive_on_non_retrieval_does_not_force_the_first_line() -> None:
    it = _doc("Hello there.\nYour refund for order 7731 was issued today.", source=Source.tool)
    out = ExtractiveCompressor(BM25Scorer()).compress(it, 12, "refund order 7731", TOK)
    assert "refund" in out.content and "Hello" not in out.content


# 3. summarisation of old history


def test_summarizer_is_called_once_per_unique_input(tmp_path: Path) -> None:
    llm = FakeLLM()
    turns = [_turn(i, f"My parcel {i} is late. Please check it.") for i in range(6)]
    comp = SummarizeCompressor(llm, cache_dir=tmp_path / "summaries")
    a = comp.summarize_turns(turns[:4], 60, TOK)
    b = comp.summarize_turns(list(reversed(turns[:4])), 60, TOK)  # same turns, other order
    assert a.content == b.content and llm.calls == 1
    comp.summarize_turns(turns[:5], 60, TOK)  # a different input
    assert llm.calls == 2
    fresh = SummarizeCompressor(llm, cache_dir=tmp_path / "summaries")  # like a new process
    fresh.summarize_turns(turns[:4], 60, TOK)
    assert llm.calls == 2 and fresh.llm_calls == 0
    assert len(list((tmp_path / "summaries").glob("*.txt"))) == 2


def test_conversation_summary_item() -> None:
    roles = ["assistant", "user"]
    turns = [
        _turn(i, f"Turn {i} says hello. And more detail {i}.", roles[i % 2]) for i in range(10)
    ]
    old = oldest_turns(turns, 4)
    assert [t.id for t in old] == ["hist-000", "hist-001", "hist-002", "hist-003"]
    out = SummarizeCompressor(FakeLLM(), cache_dir=None).summarize_turns(old, 80, TOK)
    assert out.id == "hist-summary-hist-000-hist-003"
    assert out.content.startswith("Conversation summary: ")
    assert "Turn 0 says hello." in out.content and "more detail" not in out.content
    assert out.metadata["summary_of"] == [t.id for t in old]
    assert out.metadata["role"] == "summary" and out.created_at == 3
    assert out.token_count <= 80


def test_summary_prompt_ignores_the_query() -> None:
    llm = FakeLLM()
    comp = SummarizeCompressor(llm, cache_dir=None)
    t = _turn(1, "My order arrived broken. I want a refund.")
    comp.compress(t, 30, "first question", TOK)
    comp.compress(t, 30, "a different question", TOK)
    assert llm.calls == 1  # reusable across questions in the same conversation


def test_overlong_summary_is_cut_to_target() -> None:
    def verbose(prompt: str) -> str:
        return "summary " * 500

    out = SummarizeCompressor(verbose, cache_dir=None).compress(_turn(1, "x. y."), 20, "", TOK)
    assert out.token_count <= 20 and out.metadata["hard_truncated"]


# 4. JSON tool outputs


def test_prune_empty() -> None:
    raw = {"a": None, "b": "", "c": [], "d": {}, "e": {"f": None, "g": 1}, "h": [None, "", 2]}
    assert prune_empty(raw) == {"e": {"g": 1}, "h": [2]}


def test_json_minifies_and_keeps_top_k_relevant_elements() -> None:
    payload = {
        "tool": "ticket_lookup",
        "status": "ok",
        "note": None,
        "tickets": [{"id": f"T-{i}", "subject": f"subject {i}", "extra": ""} for i in range(20)],
    }
    it = _doc(json.dumps(payload, indent=2), id_="tool-0", source=Source.tool)
    small = JSONCompressor(BM25Scorer()).compress(it, it.token_count, "subject 7", TOK)
    assert small.content == json.dumps(prune_empty(payload), separators=(",", ":"))
    out = JSONCompressor(BM25Scorer(), top_k=3).compress(it, 60, "subject 7", TOK)
    data = json.loads(out.content)
    assert "note" not in data and "extra" not in data["tickets"][0]
    assert {"id": "T-7", "subject": "subject 7"} in data["tickets"]
    assert len(data["tickets"]) <= 3
    ids = [int(t["id"][2:]) for t in data["tickets"]]
    assert ids == sorted(ids)  # original order


def test_json_falls_back_for_non_json() -> None:
    it = _doc("not json. but prose.", source=Source.tool)
    out = JSONCompressor(BM25Scorer()).compress(it, 4, "prose", TOK)
    assert out.metadata["json_fallback"] and out.token_count <= 4


# when to compress


def test_compression_policy_candidates_and_strategy() -> None:
    pol = CompressionPolicy(history_age_k=10)
    doc = _doc()
    hi = ScoredItem(doc, 0.9, 120, relevance=2.0)
    lo = ScoredItem(doc, 0.9, 120, relevance=0.1)
    assert pol.is_candidate(hi, remaining_source_budget=50, now_turn=30)  # valuable, too big
    assert not pol.is_candidate(hi, remaining_source_budget=500, now_turn=30)  # fits
    assert not pol.is_candidate(lo, remaining_source_budget=50, now_turn=30)  # not valuable
    old, recent = _turn(5, "old"), _turn(25, "recent")
    assert pol.is_candidate(ScoredItem.of(old, 0.1), 10_000, now_turn=30)  # age 25 > 10
    assert not pol.is_candidate(ScoredItem.of(recent, 0.1), 10_000, now_turn=30)
    assert pol.strategy_for(old, 30) is CompressionMode.summarize
    assert pol.strategy_for(recent, 30) is CompressionMode.truncate_tail
    assert pol.strategy_for(_doc(id_="tool-0", source=Source.tool), 30) is CompressionMode.json
    assert pol.strategy_for(doc, 30) is CompressionMode.extractive
    pinned = make_item(TOK, id="p", source=Source.system, content="x", created_at=0,
                       priority=Priority.pinned)  # fmt: skip
    assert not pol.is_candidate(ScoredItem.of(pinned, 1.0), 0, 30)
    assert pol.strategy_for(pinned, 30) is None


def test_default_compressors_registry() -> None:
    assert CompressionMode.summarize not in default_compressors()  # needs an injected LLM
    reg = default_compressors(llm_fn=FakeLLM(), cache_dir=None)
    assert set(reg) == set(ALL_MODES)
    assert all(reg[m].name == m.value for m in reg)
