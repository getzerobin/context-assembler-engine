"""End to end: packing, ordering, assemble(), baselines, trace store, overflow properties."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from assembler.assemble import TraceStore, assemble
from assembler.baselines import BASELINES, arrival_order_fill, truncate_oldest
from assembler.budget import BudgetError, get_policy
from assembler.compress import FakeLLM, default_compressors
from assembler.order import ORDERINGS, EdgesOrdering, Entry, edges
from assembler.pack import knapsack
from assembler.schema import (
    Action,
    AssemblyRequest,
    AssemblyResult,
    CompressionMode,
    ContextItem,
    DecisionReason,
    Priority,
    ScoredItem,
    Source,
    make_item,
)
from assembler.scoring import BM25Scorer
from assembler.template import ChatTemplate
from assembler.tokenizer import get_tokenizer
from eval.make_sessions import load_sessions

TOK = get_tokenizer("o200k_base")
FIXTURE = Path(__file__).parent / "fixtures" / "sessions5.jsonl"
SESSIONS = load_sessions(FIXTURE, TOK)
BUDGETS = (1000, 2000, 4000, 8000)
POLICIES = ("static", "adaptive", "global")


def _req(s, budget: int) -> AssemblyRequest:
    return s.request.model_copy(update={"budget": budget})


def check_result(req: AssemblyRequest, r: AssemblyResult) -> None:
    """The invariants every assembler (ours and the baselines) must satisfy."""
    assert TOK.count(r.prompt_text) == r.used_tokens  # the reported count is real
    assert r.used_tokens <= req.budget
    assert r.used_tokens + r.reserved_output <= req.model_window
    ids = [d.item_id for d in r.decisions if not d.item_id.startswith("hist-summary-")]
    assert sorted(ids) == sorted(it.id for it in req.items)  # one decision per item
    by_id = {d.item_id: d for d in r.decisions}
    for it in req.items:
        if it.priority is Priority.pinned:
            assert (
                by_id[it.id].action is Action.kept and by_id[it.id].reason is DecisionReason.pinned
            )
            assert it.content.strip() in r.prompt_text  # present and unaltered
    positions = [d.position for d in r.decisions if d.action is not Action.dropped]
    assert sorted(positions) == list(range(len(positions)))  # type: ignore[type-var]
    turn = next(it for it in req.items if it.source is Source.user_turn)
    assert r.messages[-1].content.rstrip().endswith(turn.content.strip())  # question last


# end to end on 5 fixture sessions x 4 budgets


@pytest.mark.parametrize(("policy", "budget"), list(itertools.product(POLICIES, BUDGETS)))
def test_assemble_end_to_end(policy: str, budget: int) -> None:
    for s in SESSIONS:
        req = _req(s, budget)
        r = assemble(req, TOK, get_policy(policy), trace_store=None)
        check_result(req, r)
        assert r.policy_name == policy


@pytest.mark.parametrize(("name", "budget"), list(itertools.product(BASELINES, BUDGETS)))
def test_baselines_end_to_end(name: str, budget: int) -> None:
    for s in SESSIONS:
        req = _req(s, budget)
        r = BASELINES[name](req, TOK, trace_store=None)
        check_result(req, r)
        kept = [
            d
            for d in r.decisions
            if d.action is Action.kept and d.reason is not DecisionReason.pinned
        ]
        assert all(d.reason is DecisionReason.included and d.score is None for d in kept)


def test_truncate_oldest_drops_the_oldest_first() -> None:
    s = SESSIONS[0]
    req = _req(s, 2000)
    r = truncate_oldest(req, TOK, trace_store=None)
    times = {it.id: it.created_at for it in req.items}
    body = [d for d in r.decisions if d.reason is not DecisionReason.pinned]
    kept = [times[d.item_id] for d in body if d.action is not Action.dropped]
    dropped = [times[d.item_id] for d in r.decisions if d.action is Action.dropped]
    assert dropped and kept and max(dropped) <= min(kept)


def test_arrival_fill_keeps_arrival_order() -> None:
    req = _req(SESSIONS[1], 4000)
    r = arrival_order_fill(req, TOK, trace_store=None)
    order = {it.id: k for k, it in enumerate(req.items)}
    inc = [d for d in r.decisions if d.reason is DecisionReason.included]
    body = sorted(inc, key=lambda d: d.position or 0)
    assert [order[d.item_id] for d in body] == sorted(order[d.item_id] for d in body)


def test_manifest_matches_the_brief_shape() -> None:
    r = assemble(_req(SESSIONS[0], 4000), TOK, trace_store=None)
    m = r.manifest()
    assert set(m) == {"trace_id", "budget", "used", "reserved_output", "included", "dropped"}
    assert m["budget"] == 4000 and m["used"] == r.used_tokens
    for inc in m["included"]:
        assert set(inc) == {"id", "source", "tokens", "score", "action"}
        assert inc["action"] in ("kept", "compressed")
    for d in m["dropped"]:
        assert set(d) == {"id", "reason", "score"}
    assert m["dropped"], "a 4k budget must drop something from a ~9k session"


def test_assemble_is_deterministic() -> None:
    req = _req(SESSIONS[2], 2000)
    a = assemble(req, TOK, get_policy("adaptive"), trace_store=None)
    b = assemble(req, TOK, get_policy("adaptive"), trace_store=None)
    assert a.model_dump(exclude={"latency_ms"}) == b.model_dump(exclude={"latency_ms"})


def test_every_ordering_runs_and_keeps_the_layout() -> None:
    req = _req(SESSIONS[3], 4000)
    rank = {Source.system: 0, Source.memory: 1, Source.tool: 2, Source.retrieval: 3,
            Source.history: 4, Source.user_turn: 5}  # fmt: skip
    for name, ordering in ORDERINGS.items():
        r = assemble(req, TOK, ordering=ordering, trace_store=None)
        check_result(req, r)
        placed = sorted(
            (d for d in r.decisions if d.position is not None), key=lambda d: d.position
        )  # type: ignore[arg-type,return-value]
        seq = [rank[d.source] for d in placed]
        assert seq == sorted(seq), name


# ordering


def _entry(i: str, score: float, source: Source = Source.retrieval, pinned: bool = False,
           t: int = 0) -> Entry:  # fmt: skip
    it = make_item(TOK, id=i, source=source, content=i, created_at=t,
                   priority=Priority.pinned if pinned else Priority.scored)  # fmt: skip
    return Entry(it, i, None if pinned else score, pinned, t)


def test_edges_puts_best_first_and_second_best_last() -> None:
    docs = [_entry(f"doc-{k}", s) for k, s in enumerate([0.2, 0.9, 0.5, 0.7, 0.1])]
    out = [e.original_id for e in edges(docs)]
    assert out[0] == "doc-1" and out[-1] == "doc-3"  # 0.9 first, 0.7 last
    assert out == ["doc-1", "doc-2", "doc-4", "doc-0", "doc-3"]  # weakest (0.1) in the middle


def test_edges_ordering_full_layout() -> None:
    entries = [
        _entry("user-turn", 0, Source.user_turn, pinned=True, t=9),
        _entry("hist-002", 0.9, Source.history, t=2),
        _entry("hist-001", 0.1, Source.history, t=1),
        _entry("doc-a", 0.3), _entry("doc-b", 0.8), _entry("doc-c", 0.6),
        _entry("tool-0", 0.2, Source.tool), _entry("mem-1", 0.4, Source.memory),
        _entry("mem-2", 0.7, Source.memory), _entry("sys-prompt", 0, Source.system, pinned=True),
    ]  # fmt: skip
    out = [e.original_id for e in EdgesOrdering().order(entries)]
    assert out == ["sys-prompt", "mem-2", "mem-1", "tool-0", "doc-b", "doc-a", "doc-c",
                   "hist-001", "hist-002", "user-turn"]  # fmt: skip


# knapsack


@dataclass(frozen=True)
class _K:
    id: str


def _si(i: int, score: float, weight: int) -> ScoredItem:
    it = make_item(TOK, id=f"k{i:02d}", source=Source.retrieval, content="x", created_at=0)
    return ScoredItem(it, score, weight)


def _brute(items: list[ScoredItem], cap: int) -> float:
    best = 0.0
    for r in range(len(items) + 1):
        for combo in itertools.combinations(items, r):
            if sum(c.weight for c in combo) <= cap:
                best = max(best, sum(c.score for c in combo))
    return best


@settings(max_examples=200, deadline=None)
@given(
    spec=st.lists(st.tuples(st.floats(0, 1), st.integers(1, 40)), min_size=0, max_size=8),
    cap_units=st.integers(0, 120),
)
def test_dp_is_optimal_on_unit_weights(spec, cap_units) -> None:
    items = [_si(i, s, w * 16) for i, (s, w) in enumerate(spec)]  # exact multiples of 16
    res = knapsack(items, cap_units * 16)
    assert res.weight <= cap_units * 16
    assert res.value == pytest.approx(_brute(items, cap_units * 16), abs=1e-9)


@settings(max_examples=200, deadline=None)
@given(
    spec=st.lists(st.tuples(st.floats(0, 1), st.integers(1, 700)), min_size=0, max_size=8),
    cap=st.integers(0, 2000),
    dp_limit=st.sampled_from([0, 250_000]),
)
def test_knapsack_never_exceeds_and_is_at_least_half_optimal(spec, cap, dp_limit) -> None:
    items = [_si(i, s, w) for i, (s, w) in enumerate(spec)]
    res = knapsack(items, cap, dp_limit=dp_limit)
    assert res.weight <= cap and res.weight == sum(items[i].weight for i in res.chosen)
    assert res.value >= 0.5 * _brute(items, cap) - 1e-9


def test_greedy_best_single_item_fix() -> None:
    items = [_si(0, 0.02, 1), _si(1, 1.0, 100)]  # ratio prefers the tiny item first
    res = knapsack(items, 100, dp_limit=0)  # force greedy
    assert res.chosen == [1] and res.method == "greedy_best_single"


# compression and summaries inside assemble


def _doc(i: str, content: str, score_hint: str = "") -> ContextItem:
    modes = [CompressionMode.extractive, CompressionMode.truncate_tail]
    return make_item(TOK, id=i, source=Source.retrieval, content=content, created_at=5,
                     compressible=True, compression_modes=modes)  # fmt: skip


def _pinned_pair(q: str, now: int = 40) -> list[ContextItem]:
    return [
        make_item(TOK, id="sys-prompt", source=Source.system, content="You are helpful.",
                  created_at=0, priority=Priority.pinned),
        make_item(TOK, id="user-turn", source=Source.user_turn, content=q, created_at=now,
                  priority=Priority.pinned),
    ]  # fmt: skip


def test_relevant_item_that_does_not_fit_is_compressed() -> None:
    q = "When was the Treaty of Lisbon signed?"
    big = _doc("doc-00", "Treaty of Lisbon\nThe Treaty of Lisbon was signed on 13 December 2007. "
               + "It amended the EU treaties in many technical ways. " * 30)  # fmt: skip
    noise = [_doc(f"doc-{k:02d}", f"Topic {k}\nUnrelated text about gardening number {k}.")
             for k in range(1, 6)]  # fmt: skip
    req = AssemblyRequest(request_id="r", query=q, items=[*_pinned_pair(q), big, *noise],
                          model_window=128_000, budget=300)  # fmt: skip
    r = assemble(req, TOK, get_policy("global"), trace_store=None)
    d = next(x for x in r.decisions if x.item_id == "doc-00")
    assert d.action is Action.compressed and d.reason is DecisionReason.compressed_to_fit
    assert "13 December 2007" in r.prompt_text
    check_result(req, r)


def test_old_history_is_summarised_with_an_llm() -> None:
    q = "And what about my refund?"
    turns = [
        make_item(TOK, id=f"hist-{t:03d}", source=Source.history, created_at=t,
                  content=f"Message {t} about the broken blender order. More details here.",
                  compressible=True, metadata={"role": "user" if t % 2 else "assistant"},
                  compression_modes=[CompressionMode.summarize, CompressionMode.truncate_tail])
        for t in range(30)
    ]  # fmt: skip
    req = AssemblyRequest(request_id="r", query=q, items=[*_pinned_pair(q, now=31), *turns],
                          model_window=128_000, budget=8000)  # fmt: skip
    llm = FakeLLM()
    comps = default_compressors(BM25Scorer(), llm_fn=llm, cache_dir=None)
    r = assemble(req, TOK, compressors=comps, trace_store=None)
    check_result(req, r)
    summaries = [d for d in r.decisions if d.item_id.startswith("hist-summary-")]
    assert summaries and llm.calls >= 1
    folded = [d for d in r.decisions if d.reason is DecisionReason.compressed_to_fit
              and d.action is Action.dropped]  # fmt: skip
    assert {d.item_id for d in folded} == {f"hist-{t:03d}" for t in range(21)}  # 31 - t > 10
    assert "Conversation summary:" in r.prompt_text
    pos = {d.item_id: d.position for d in r.decisions if d.position is not None}
    assert pos[summaries[0].item_id] < pos["hist-029"]  # summary precedes the recent turns


# the final recount loop


@dataclass(frozen=True)
class _SneakyTemplate(ChatTemplate):
    """Renders a long hidden preamble but claims zero overhead: the planner over-estimates
    what fits, and only the final recount can catch it."""

    message_format: str = "<|im_start|>{role}\n" + "PREAMBLE " * 60 + "{content}<|im_end|>\n"

    def overhead(self, tokenizer, roles=("system", "user")) -> int:  # type: ignore[override]
        return 0


def test_recount_drops_lowest_utility_until_it_fits() -> None:
    req = _req(SESSIONS[0], 1500)
    r = assemble(req, TOK, get_policy("static"), template=_SneakyTemplate(), trace_store=None)
    assert r.used_tokens <= 1500 and TOK.count(r.prompt_text) == r.used_tokens
    assert any(d.reason is DecisionReason.over_global_budget for d in r.decisions)
    for name in BASELINES:
        b = BASELINES[name](req, TOK, template=_SneakyTemplate(), trace_store=None)
        assert TOK.count(b.prompt_text) == b.used_tokens <= 1500


def test_pinned_items_that_cannot_fit_raise() -> None:
    q = "q"
    req = AssemblyRequest(request_id="r", query=q, items=_pinned_pair(q), model_window=128_000,
                          budget=30)  # fmt: skip
    with pytest.raises(BudgetError):
        assemble(req, TOK, trace_store=None)


# trace store


def test_trace_store_memory_sqlite_and_bound(tmp_path: Path) -> None:
    store = TraceStore(max_items=2, sqlite_path=tmp_path / "traces.sqlite")
    r = assemble(_req(SESSIONS[0], 2000), TOK, trace_store=store)
    tr = store.get(r.trace_id)
    assert tr is not None and tr["manifest"] == r.manifest()
    assert {"budget", "scoring", "packing", "recount", "decisions"} <= set(tr)
    store.put("a", {"x": 1})
    store.put("b", {"x": 2})
    assert len(store) == 2
    reopened = TraceStore(sqlite_path=tmp_path / "traces.sqlite")  # evicted from memory, not disk
    assert reopened.get(r.trace_id)["trace_id"] == r.trace_id  # type: ignore[index]


# properties: random sessions and budgets never overflow

_words = st.lists(st.sampled_from("alpha beta gamma delta order refund parcel blender 1950 "
                                  "Lisbon treaty marriage law ticket".split()),
                  min_size=1, max_size=60).map(" ".join)  # fmt: skip


@st.composite
def _session(draw):
    rng = random.Random(draw(st.integers(0, 2**16)))
    q = draw(_words)
    items = [
        make_item(TOK, id="sys-prompt", source=Source.system, content=draw(_words),
                  created_at=0, priority=Priority.pinned),
        make_item(TOK, id="user-turn", source=Source.user_turn, content=q, created_at=50,
                  priority=Priority.pinned),
    ]  # fmt: skip
    for k in range(draw(st.integers(0, 25))):
        src = rng.choice([Source.history, Source.memory, Source.retrieval, Source.tool])
        modes = {
            Source.history: [CompressionMode.summarize, CompressionMode.truncate_tail],
            Source.retrieval: [CompressionMode.extractive, CompressionMode.truncate_tail],
            Source.tool: [CompressionMode.json, CompressionMode.extractive],
            Source.memory: [],
        }[src]
        text = draw(_words) + ". " + draw(_words) + "."
        items.append(make_item(TOK, id=f"i{k:02d}", source=src, content=text,
                               created_at=rng.randint(-50, 49), compressible=bool(modes),
                               compression_modes=modes, metadata={"role": "user"}))  # fmt: skip
    return q, items


@settings(max_examples=120, deadline=None)
@given(
    sess=_session(),
    budget=st.integers(60, 3000),
    window=st.sampled_from([600, 2000, 128_000]),
    policy=st.sampled_from(POLICIES),
    ordering=st.sampled_from(sorted(ORDERINGS)),
    with_llm=st.booleans(),
)
def test_never_overflows_pinned_intact_deterministic(sess, budget, window, policy, ordering,
                                                     with_llm) -> None:  # fmt: skip
    q, items = sess
    req = AssemblyRequest(request_id="r", query=q, items=items, model_window=window,
                          budget=budget)  # fmt: skip
    comps = default_compressors(BM25Scorer(), llm_fn=FakeLLM() if with_llm else None,
                                cache_dir=None)  # fmt: skip
    runs = []
    for _ in range(2):
        try:
            runs.append(assemble(req, TOK, get_policy(policy), compressors=comps,
                                 ordering=ORDERINGS[ordering], trace_store=None))  # fmt: skip
        except BudgetError:
            runs.append(None)
    a, b = runs
    if a is None:  # only allowed when the pinned items + reserve really cannot fit
        assert b is None
        return
    check_result(req, a)
    assert a.model_dump(exclude={"latency_ms"}) == b.model_dump(exclude={"latency_ms"})  # type: ignore[union-attr]
    for name in BASELINES:
        check_result(req, BASELINES[name](req, TOK, trace_store=None))
