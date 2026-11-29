"""Inspector core (ui/inspect_core.py): what the Streamlit page shows must match the result."""

from __future__ import annotations

from pathlib import Path

import pytest

from assembler.scoring import BM25Scorer, UtilityScorer
from assembler.tokenizer import get_tokenizer
from eval.make_sessions import load_sessions
from ui.inspect_core import (
    METHODS,
    OVERHEAD,
    budget_plan_rows,
    filter_sessions,
    inspect_session,
    make_assembler,
    plan_summary,
)

TOK = get_tokenizer("o200k_base")
SCORER = UtilityScorer(relevance=BM25Scorer())
SESSIONS = load_sessions(Path(__file__).parent / "fixtures" / "sessions5.jsonl", TOK)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("budget", [1000, 4000])
def test_inspection_accounts_for_every_token_and_item(method: str, budget: int) -> None:
    s = SESSIONS[0]
    ins = inspect_session(s, budget, method, TOK, SCORER)
    r = ins.result
    # the stacked bar (sources + template overhead) sums exactly to the used tokens
    assert sum(ins.per_source.values()) == r.used_tokens <= budget
    assert ins.per_source[OVERHEAD] >= 0
    # every candidate is either included or dropped, exactly once
    ids = [d["id"] for d in ins.included] + [d["id"] for d in ins.dropped]
    assert sorted(ids) == sorted(it.id for it in s.request.items)
    # segments are in prompt order and are the prompt's own text
    at = 0
    for seg in ins.segments:
        at = r.prompt_text.find(seg.text, at)
        assert at >= 0, seg.item_id
        at += len(seg.text)
    assert [seg.position for seg in ins.segments] == list(range(len(ins.segments)))
    # the question is the last thing in the prompt
    assert ins.segments[-1].source == "user_turn"


def test_gold_labels_and_dropped_gold_listed_first() -> None:
    s = SESSIONS[0]
    ins = inspect_session(s, 1000, "arrival_order_fill", TOK, SCORER)
    gold = set(s.gold.gold_doc_ids) | set(s.gold.relevant_memory_ids)
    labelled = {d["id"] for d in ins.dropped if d["gold"]}
    assert labelled == gold & {d["id"] for d in ins.dropped}
    flags = [bool(d["gold"]) for d in ins.dropped]
    assert flags == sorted(flags, reverse=True)
    assert ins.recall["paragraph_recall"] < 1.0  # this baseline loses the evidence at 1k


def test_policies_have_a_plan_and_baselines_do_not() -> None:
    s = SESSIONS[0]
    ad = inspect_session(s, 2000, "adaptive", TOK, SCORER)
    plan = plan_summary(ad)
    assert plan["reserved_output"] == ad.result.reserved_output
    assert plan["explanation"]["policy"] == "adaptive"
    assert {r["source"] for r in budget_plan_rows(ad)} == {"history", "memory", "retrieval", "tool"}
    base = inspect_session(s, 2000, "truncate_oldest", TOK, SCORER)
    assert base.trace is None and plan_summary(base) == {} and budget_plan_rows(base) == []


def test_inspection_is_deterministic() -> None:
    a = inspect_session(SESSIONS[1], 2000, "static", TOK, SCORER)
    b = inspect_session(SESSIONS[1], 2000, "static", TOK, SCORER)
    assert a.result.prompt_text == b.result.prompt_text and a.dropped == b.dropped


def test_filters_and_unknown_names() -> None:
    split_of = {s.gold.hotpot_id: ("test" if i % 2 else "dev") for i, s in enumerate(SESSIONS)}
    test = filter_sessions(SESSIONS, split_of, "test")
    assert test and all(split_of[s.gold.hotpot_id] == "test" for s in test)
    assert len(filter_sessions(SESSIONS, split_of, "all")) == len(SESSIONS)
    fu = filter_sessions(SESSIONS, split_of, "all", "follow_up")
    assert all(s.gold.session_type == "follow_up" for s in fu)
    with pytest.raises(ValueError):
        make_assembler("nope", TOK, SCORER)
    with pytest.raises(ValueError):
        make_assembler("adaptive", TOK, SCORER, ordering="nope")
