"""Budget allocation: core arithmetic, output reserve, need classifier, policies, registry."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from assembler.budget import (
    POLICIES,
    AnswerType,
    BudgetError,
    DynamicPolicy,
    GlobalPolicy,
    NeedClass,
    OutputReservePolicy,
    StaticPolicy,
    classify_answer_type,
    classify_need,
    compute_available,
    get_policy,
    plan_budget,
    safety_margin,
)
from assembler.schema import AssemblyRequest, ContextItem, Priority, ScoredItem, Source, make_item
from assembler.template import DEFAULT_TEMPLATE
from assembler.tokenizer import get_tokenizer

TOK = get_tokenizer("o200k_base")
SCORED_SOURCES = [Source.system, Source.history, Source.memory, Source.retrieval, Source.tool]
_BASE = {
    s: make_item(TOK, id=f"{s.value}-x", source=s, content=f"{s.value} item", created_at=1)
    for s in SCORED_SOURCES
}
KNOWLEDGE_Q = "Which magazine was started first, Arthur's Magazine or First for Women?"
FOLLOW_UP_Q = "As I said earlier, can you go back to that?"
MIXED_Q = "hi there"
# hand-built items carry utility scores only, so pin the floor these tests were written for
ADAPTIVE = DynamicPolicy(relevance_floor=0.3)


def _request(query: str = KNOWLEDGE_Q, items: Sequence[ContextItem] = (), **kw) -> AssemblyRequest:
    fields = {"request_id": "r", "query": query, "items": list(items), "model_window": 128_000}
    fields["budget"] = 4000
    fields.update(kw)
    return AssemblyRequest(**fields)


def _scored(spec: dict[Source, list[tuple[float, int]]]) -> dict[Source, list[ScoredItem]]:
    return {s: [ScoredItem(_BASE[s], sc, w) for sc, w in items] for s, items in spec.items()}


# 1. core arithmetic


def test_compute_available_formula() -> None:
    got = compute_available(
        budget=4000, model_window=128_000, output_reserve=64, pinned_tokens=330, safety_margin=40
    )
    assert got == 4000 - 330 - 40  # reserve comes out of the window, not the prompt budget


def test_brief_example_fits() -> None:
    # 3712 used + 512 reserved against a 4000 budget (the brief's manifest) must be feasible
    a = compute_available(
        budget=4000, model_window=8000, output_reserve=512, pinned_tokens=0, safety_margin=0
    )
    assert a == 4000 and a >= 3712


def test_window_minus_reserve_caps_budget() -> None:
    got = compute_available(
        budget=10_000, model_window=8000, output_reserve=500, pinned_tokens=0, safety_margin=0
    )
    assert got == 7500
    got = compute_available(
        budget=7600, model_window=8000, output_reserve=500, pinned_tokens=0, safety_margin=0
    )
    assert got == 7500  # budget below the window, but window - reserve is tighter


def test_exactly_zero_is_allowed() -> None:
    got = compute_available(
        budget=400, model_window=8000, output_reserve=600, pinned_tokens=360, safety_margin=40
    )
    assert got == 0


def test_budget_error_when_pinned_exceed_budget() -> None:
    with pytest.raises(BudgetError, match="pinned items exceed budget"):
        compute_available(
            budget=500, model_window=128_000, output_reserve=64, pinned_tokens=480, safety_margin=40
        )


def test_budget_error_when_pinned_plus_reserve_exceed_window() -> None:
    with pytest.raises(BudgetError, match=r"pinned items \+ reserve exceed window"):
        compute_available(
            budget=900, model_window=1000, output_reserve=512, pinned_tokens=600, safety_margin=0
        )


def test_budget_error_never_drops_pinned_via_plan() -> None:
    big = make_item(
        TOK,
        id="sys",
        source=Source.system,
        content="rule " * 3000,
        created_at=0,
        priority=Priority.pinned,
    )
    req = _request(items=[big], model_window=2000, budget=2000)
    with pytest.raises(BudgetError):
        plan_budget(req, TOK, {}, StaticPolicy())


@pytest.mark.parametrize("field", ["output_reserve", "pinned_tokens", "safety_margin"])
def test_negative_inputs_rejected(field: str) -> None:
    kw = {"output_reserve": 0, "pinned_tokens": 0, "safety_margin": 0, field: -1}
    with pytest.raises(ValueError):
        compute_available(budget=1000, model_window=1000, **kw)


@settings(max_examples=300)
@given(
    budget=st.integers(1, 200_000),
    window=st.integers(1, 200_000),
    reserve=st.integers(0, 5000),
    pinned=st.integers(0, 50_000),
    margin=st.integers(0, 200),
)
def test_available_never_overflows(budget, window, reserve, pinned, margin) -> None:
    try:
        a = compute_available(
            budget=budget,
            model_window=window,
            output_reserve=reserve,
            pinned_tokens=pinned,
            safety_margin=margin,
        )
    except BudgetError:
        assert pinned + margin > budget or pinned + reserve + margin > window
    else:
        assert a >= 0
        used = a + pinned + margin  # a prompt that fills every available token
        assert used <= budget  # invariant 1: prompt within budget
        assert used + reserve <= window  # invariant 2: prompt + reserve within window
        assert used == budget or used + reserve == window  # and nothing is wasted


# template overhead (safety margin)


def test_safety_margin_is_rendered_not_guessed() -> None:
    empty = DEFAULT_TEMPLATE.render([("system", ""), ("user", "")])
    assert safety_margin(TOK) == TOK.count(empty) + 2 * DEFAULT_TEMPLATE.boundary_slack_per_message


@settings(max_examples=300, deadline=None)
@given(a=st.text(max_size=200), b=st.text(max_size=200))
def test_rendered_prompt_within_margin(a: str, b: str) -> None:
    """The guarantee the budget relies on: rendered <= contents + margin."""
    rendered = DEFAULT_TEMPLATE.render([("system", a), ("user", b)])
    assert TOK.count(rendered) <= TOK.count(a) + TOK.count(b) + safety_margin(TOK)


# 2. output reserve


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Who directed Doctor Strange?", AnswerType.factoid),
        ("The Oberoi family's hotel company has a head office in what city?", AnswerType.factoid),
        ("Were Scott Derrickson and Ed Wood of the same nationality?", AnswerType.factoid),
        ("Why was my refund rejected?", AnswerType.explanation),
        ("Can you explain how two-factor authentication works?", AnswerType.explanation),
        ("I need some help with my account please", AnswerType.default),
    ],
)
def test_classify_answer_type(query: str, expected: AnswerType) -> None:
    assert classify_answer_type(query) is expected


@pytest.mark.parametrize(
    ("query", "tokens"),
    [("Who directed Doctor Strange?", 64), ("Why did my order fail?", 256), ("hello", 512)],
)
def test_reserve_by_answer_type(query: str, tokens: int) -> None:
    d = OutputReservePolicy().decide(_request(query))
    assert d.tokens == tokens and d.mode == "by_answer_type" and d.answer_type is not None


def test_reserve_fixed_explicit_and_cap() -> None:
    assert OutputReservePolicy(mode="fixed", fixed_tokens=300).decide(_request()).tokens == 300
    explicit = OutputReservePolicy().decide(_request(output_reserve=123))
    assert (explicit.tokens, explicit.mode) == (123, "explicit")
    capped = OutputReservePolicy(max_window_fraction=0.25).decide(
        _request("hello", model_window=1000, budget=1000)
    )
    assert (capped.tokens, capped.requested, capped.capped) == (250, 512, True)


def test_reserve_recorded_in_plan_trace() -> None:
    req = _request(items=[_BASE[Source.retrieval]])
    plan = plan_budget(req, TOK, _scored({Source.retrieval: [(0.9, 100)]}), StaticPolicy())
    trace = plan.trace()
    assert trace["reserve"]["tokens"] == 64 and trace["reserve"]["answer_type"] == "factoid"
    assert trace["available"] == 4000 - plan.pinned_tokens - plan.safety_margin
    json.dumps(trace)  # serialisable for /traces


# need classifier


@pytest.mark.parametrize(
    ("query", "need"),
    [
        (KNOWLEDGE_Q, NeedClass.knowledge),
        ("Were Scott Derrickson and Ed Wood of the same nationality?", NeedClass.knowledge),
        ("WLMW is licensed to a city in which county?", NeedClass.knowledge),
        ("A relative of the emu is native to which continent?", NeedClass.knowledge),
        (FOLLOW_UP_Q, NeedClass.follow_up),
        ("And what about him?", NeedClass.follow_up),
        ("What did you say about it before?", NeedClass.follow_up),
        ("tell me more about it", NeedClass.follow_up),
        (MIXED_Q, NeedClass.mixed),
        ("As I mentioned, which year did Arthur's Magazine start?", NeedClass.mixed),
    ],
)
def test_classify_need(query: str, need: NeedClass) -> None:
    assert classify_need(query).need is need


def test_similarity_fn_can_flip_to_follow_up() -> None:
    q = "the second one please"
    assert classify_need(q).need is not NeedClass.follow_up
    d = classify_need(q, ["show me the order list"], similarity_fn=lambda q, turns: 0.9)
    assert d.need is NeedClass.follow_up
    assert any("similar_to_recent_turn" in c for c in d.cues)


def test_classifier_is_deterministic() -> None:
    assert classify_need(KNOWLEDGE_Q) == classify_need(KNOWLEDGE_Q)


# 3-6. policies

ITEM = st.tuples(st.floats(0, 1, allow_nan=False), st.integers(0, 3000))
SPEC = st.dictionaries(st.sampled_from(SCORED_SOURCES), st.lists(ITEM, max_size=12), max_size=5)
QUERY = st.sampled_from([KNOWLEDGE_Q, FOLLOW_UP_Q, MIXED_Q])
POLICY = st.sampled_from([StaticPolicy(), ADAPTIVE, GlobalPolicy()])


@settings(max_examples=400, deadline=None)
@given(spec=SPEC, available=st.integers(0, 20_000), query=QUERY, policy=POLICY)
def test_allocation_sums_within_available(spec, available, query, policy) -> None:
    alloc = policy.allocate(_request(query), _scored(spec), available)
    assert all(isinstance(v, int) and v >= 0 for v in alloc.per_source.values())
    assert alloc.total <= available
    assert set(alloc.per_source) <= set(SCORED_SOURCES)


@settings(max_examples=400, deadline=None)
@given(spec=SPEC, available=st.integers(0, 20_000), query=QUERY)
def test_redistribution_respects_demand(spec, available, query) -> None:
    """A source never gets more than its demand unless every demand is met. Budget is never
    wasted while demand is unmet, and no source gets more than it has."""
    policy = ADAPTIVE
    scored = _scored(spec)
    alloc = policy.allocate(_request(query), scored, available).per_source
    floor = policy.floor
    demand = {s: sum(si.weight for si in v if si.score >= floor) for s, v in scored.items() if v}
    total = {s: sum(si.weight for si in v) for s, v in scored.items() if v}
    present = list(demand)
    all_met = all(alloc.get(s, 0) >= demand[s] for s in present)
    for s in present:
        if alloc.get(s, 0) > demand[s]:
            assert all_met
        assert alloc.get(s, 0) <= total[s]
    if sum(demand.values()) >= available:
        assert sum(alloc.values()) == available  # nothing wasted
    else:
        assert all_met


def test_static_renormalises_over_present_sources() -> None:
    scored = _scored({Source.history: [(0.5, 10)], Source.retrieval: [(0.5, 10)]})
    alloc = StaticPolicy().allocate(_request(), scored, 6500).per_source
    assert alloc == {Source.history: 3000, Source.retrieval: 3500}  # 30:35 of 6500


def test_static_system_share_only_for_non_pinned_system_items() -> None:
    pinned_sys = make_item(
        TOK, id="p", source=Source.system, content="x", created_at=0, priority=Priority.pinned
    )
    scored = {
        Source.system: [ScoredItem.of(pinned_sys, 1.0)],
        Source.retrieval: [ScoredItem(_BASE[Source.retrieval], 0.5, 10)],
    }
    alloc = StaticPolicy().allocate(_request(), scored, 1000).per_source
    assert alloc == {Source.retrieval: 1000}


def test_knowledge_vs_follow_up_shift() -> None:
    plenty = [(0.9, 5000)]
    scored = _scored({s: plenty for s in SCORED_SOURCES})
    know = ADAPTIVE.allocate(_request(KNOWLEDGE_Q), scored, 4000)
    follow = ADAPTIVE.allocate(_request(FOLLOW_UP_Q), scored, 4000)
    assert know.explanation["need"]["need"] == "knowledge"
    assert follow.explanation["need"]["need"] == "follow_up"
    k, f = know.per_source, follow.per_source
    assert k[Source.retrieval] == 2200 and k[Source.history] == 600  # 55% / 15%
    assert f[Source.history] == 1800 and f[Source.retrieval] == 1000  # 45% / 25%


def test_adaptive_redistributes_unused_share() -> None:
    """Memory has little relevant content, so its unused share flows to sources with unmet
    relevant demand, proportionally to that demand."""
    scored = _scored(
        {
            Source.memory: [(0.9, 50), (0.1, 500)],  # demand 50, share target 400
            Source.retrieval: [(0.9, 3000)],
            Source.history: [(0.9, 1000)],
        }
    )
    a = ADAPTIVE.allocate(_request(KNOWLEDGE_Q), scored, 4000)
    assert a.per_source[Source.memory] == 50
    assert sum(a.per_source.values()) == 4000
    assert a.explanation["redistributed"]["retrieval"] > 0


def test_adaptive_surplus_goes_below_floor_only_when_all_met() -> None:
    scored = _scored({Source.retrieval: [(0.9, 100), (0.05, 400)], Source.history: [(0.9, 50)]})
    a = ADAPTIVE.allocate(_request(KNOWLEDGE_Q), scored, 4000)
    assert a.per_source == {Source.retrieval: 500, Source.history: 50}
    assert a.explanation["unused"] == 4000 - 550


def test_global_policy_has_no_quotas() -> None:
    a = GlobalPolicy().allocate(_request(), _scored({Source.history: [(0.5, 10)]}), 1000)
    assert a.per_source == {} and a.enforce_quotas is False


def test_policies_are_deterministic() -> None:
    scored = _scored({s: [(0.4, 700), (0.8, 300)] for s in SCORED_SOURCES})
    for name in POLICIES:
        p = get_policy(name)
        a1 = p.allocate(_request(), scored, 3333)
        a2 = p.allocate(_request(), scored, 3333)
        assert a1 == a2


# 7. registry


def test_registry_lists_policies_with_serialisable_params() -> None:
    assert set(POLICIES) == {"static", "adaptive", "global"}
    for spec in POLICIES.values():
        json.dumps(spec.default_params)
        assert spec.description
    assert POLICIES["static"].default_params["shares"]["retrieval"] == 0.35


def test_get_policy_with_overrides_and_unknown() -> None:
    p = get_policy("static", shares={Source.retrieval: 1.0})
    assert isinstance(p, StaticPolicy)
    with pytest.raises(ValueError, match="unknown policy"):
        get_policy("nope")
    with pytest.raises(ValueError):
        get_policy("static", shares={Source.retrieval: 0.0})
