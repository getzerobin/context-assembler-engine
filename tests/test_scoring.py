"""Scoring: relevance scorers, recency, source prior, utility, dedup, packing weights."""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from assembler.budget import POLICIES, DynamicPolicy, get_policy
from assembler.schema import AssemblyRequest, ContextItem, Priority, Source, make_item
from assembler.scoring import (
    DEFAULT_BM25_WEIGHT,
    DEFAULT_RELEVANCE_FLOORS,
    BM25Scorer,
    CachedEncoder,
    CrossEncoderScorer,
    EmbeddingDeduplicator,
    EmbeddingScorer,
    HybridScorer,
    MinHashDeduplicator,
    Scorer,
    ScoringParams,
    SourcePrior,
    UtilityScorer,
    UtilityWeights,
    min_max,
    recency_scores,
    score_items,
    terms,
    zscore,
)
from assembler.template import DEFAULT_TEMPLATE, ITEM_BOUNDARY_SLACK, item_weight, render_item
from assembler.tokenizer import get_tokenizer

TOK = get_tokenizer("o200k_base")
QUERY = "Which magazine was started first, Arthur's Magazine or First for Women?"
FIXTURE = Path(__file__).parent / "fixtures" / "hotpot_dev50.json"
ARTHUR = (
    "Arthur's Magazine\nArthur's Magazine (1844-1846) was an American literary periodical "
    "published in Philadelphia in the 19th century, edited by T.S. Arthur."
)


def _item(id_: str, source: Source, content: str, created_at: int | datetime = 0, **kw):
    return make_item(TOK, id=id_, source=source, content=content, created_at=created_at, **kw)


def _request(items: list[ContextItem], query: str = QUERY) -> AssemblyRequest:
    return AssemblyRequest(
        request_id="r", query=query, items=items, model_window=128_000, budget=4000
    )


def _session() -> list[ContextItem]:
    return [
        _item("sys-prompt", Source.system, "You are helpful.", priority=Priority.pinned),
        _item("user-turn", Source.user_turn, QUERY, 10, priority=Priority.pinned),
        _item("doc-00", Source.retrieval, ARTHUR, 10),
        _item("doc-01", Source.retrieval, "First for Women\nFirst for Women is a woman's "
              "magazine published by Bauer Media Group, started in 1989.", 10),
        _item("doc-02", Source.retrieval, "Pinewood Studios\nA British film studio.", 10),
        _item("hist-000", Source.history, "Hi, my parcel has not arrived yet.", 0,
              metadata={"role": "user"}),
        _item("hist-001", Source.history, "Sorry to hear that, let me check the tracking.", 1,
              metadata={"role": "assistant"}),
        _item("mem-00", Source.memory, "Prefers email contact.", -5),
        _item("tool-0", Source.tool, '{"tool": "web_search", "results": []}', 10,
              metadata={"tool_name": "web_search"}),
        _item("tool-1", Source.tool, '{"tool": "account_lookup", "plan": "basic"}', 6,
              metadata={"tool_name": "account_lookup"}),
    ]  # fmt: skip


def _fake_encode(texts: Sequence[str]) -> np.ndarray:
    """Deterministic bag-of-words hashing encoder: no model, no network."""
    out = np.zeros((len(texts), 64))
    for i, t in enumerate(texts):
        for w in terms(t):
            out[i, int.from_bytes(w.encode()[:4].ljust(4, b"_"), "little") % 64] += 1.0
    return out


# relevance scorers


def test_terms_and_min_max() -> None:
    assert terms("Which magazine was started FIRST?") == ["magazine", "started", "first"]
    assert min_max([2.0, 4.0, 3.0]) == [0.0, 1.0, 0.5]
    assert min_max([3.0, 3.0]) == [1.0, 1.0]  # every item matches equally
    assert min_max([0.0, 0.0]) == [0.0, 0.0]
    assert min_max([]) == []


def test_bm25_ranks_matching_documents_first() -> None:
    items = [it for it in _session() if it.source is Source.retrieval]
    s = BM25Scorer().score(QUERY, items)
    assert s[0] > s[2] and s[1] > s[2]
    assert max(s) == 1.0 and min(s) == 0.0


def test_bm25_degenerate_inputs() -> None:
    items = [_item("a", Source.memory, "xyz"), _item("b", Source.memory, "")]
    assert BM25Scorer().score("magazine", items) == [0.0, 0.0]
    assert BM25Scorer().score("the of and", items) == [0.0, 0.0]  # stopwords only
    assert BM25Scorer().score("magazine", []) == []
    assert BM25Scorer().score("x", [_item("e", Source.memory, "")]) == [0.0]


def test_embedding_scorer_rescales_cosine() -> None:
    enc = CachedEncoder(lambda ts: np.array([[1.0, 0.0] if "a" in t else [0.0, 1.0] for t in ts]))
    items = [_item("x", Source.memory, "a"), _item("y", Source.memory, "b")]
    assert EmbeddingScorer(enc).score("a", items) == pytest.approx([1.0, 0.5])
    enc2 = CachedEncoder(lambda ts: np.array([[1.0, 0.0] if t == "q" else [-1.0, 0.0] for t in ts]))
    assert EmbeddingScorer(enc2).score("q", [_item("z", Source.memory, "w")]) == [0.0]


def test_cached_encoder_batches_only_new_texts() -> None:
    calls: list[int] = []

    def encode(texts: Sequence[str]) -> np.ndarray:
        calls.append(len(texts))
        return _fake_encode(texts)

    enc = CachedEncoder(encode)
    enc(["a b", "c d", "a b"])
    enc(["a b", "e f"])
    assert calls == [2, 1]
    assert np.isclose(np.linalg.norm(enc(["a b"])[0]), 1.0)
    with pytest.raises(ValueError):
        CachedEncoder(lambda ts: np.zeros(3))(["x"])


def test_cached_encoder_disk_cache_survives_restart(tmp_path: Path) -> None:
    calls: list[int] = []

    def encode(texts: Sequence[str]) -> np.ndarray:
        calls.append(len(texts))
        return _fake_encode(texts)

    db = tmp_path / "emb.sqlite"
    first = CachedEncoder(encode, db)(["alpha beta", "gamma"])
    again = CachedEncoder(encode, db)  # a new process would look like this
    second = again(["gamma", "alpha beta"])
    assert calls == [2] and again.disk_hits == 2
    assert np.allclose(first[::-1], second, atol=1e-6)


def test_hybrid_mixes_bm25_and_embedding() -> None:
    items = [it for it in _session() if it.source is Source.retrieval]
    emb = EmbeddingScorer(CachedEncoder(_fake_encode))
    bm, em = BM25Scorer().score(QUERY, items), emb.score(QUERY, items)
    hy = HybridScorer(embedding=emb, bm25_weight=0.5).score(QUERY, items)
    assert hy == pytest.approx([0.5 * a + 0.5 * b for a, b in zip(bm, em, strict=True)])
    default = HybridScorer(embedding=emb).score(QUERY, items)  # DEV winner: 0.2
    assert default == pytest.approx([0.2 * a + 0.8 * b for a, b in zip(bm, em, strict=True)])
    with pytest.raises(ValueError):
        HybridScorer(embedding=emb, bm25_weight=1.5)


def test_cross_encoder_only_rescores_retrieval() -> None:
    ce = CrossEncoderScorer(lambda pairs: [10.0 if "Pinewood" in d else -10.0 for _, d in pairs])
    sc = UtilityScorer(cross_encoder=ce).score(_request(_session()), TOK)
    assert sc.breakdown["doc-02"].relevance > 0.99  # the reranker's favourite
    assert sc.breakdown["doc-00"].relevance < 0.01
    plain = UtilityScorer().score(_request(_session()), TOK)
    assert sc.breakdown["hist-000"].relevance == plain.breakdown["hist-000"].relevance
    assert sc.explanation["cross_encoder"] == "cross_encoder"


def test_history_is_also_scored_against_the_last_two_turns() -> None:
    items = [
        _item("user-turn", Source.user_turn, "And what about the refund?", 5,
              priority=Priority.pinned),
        _item("hist-000", Source.history, "My blender order arrived broken.", 0),
        _item("hist-001", Source.history, "Unrelated chat on the weather.", 1),
        _item("hist-002", Source.history, "I would like to return the broken blender.", 3),
        _item("hist-003", Source.history, "Sure, I can start a return for the blender.", 4),
    ]  # fmt: skip
    req = _request(items, query="And what about the refund?")
    with_ctx = UtilityScorer().score(req, TOK).breakdown
    no_ctx = UtilityScorer(history_context_turns=0).score(req, TOK).breakdown
    assert no_ctx["hist-000"].relevance == 0.0  # shares no word with the query
    assert with_ctx["hist-000"].relevance > 0.5  # but matches the open thread
    assert with_ctx["hist-001"].relevance == 0.0
    # the context turns themselves keep their query score (they would match themselves)
    assert with_ctx["hist-003"].relevance == no_ctx["hist-003"].relevance


# recency and prior


def test_recency_turns_days_and_static_retrieval() -> None:
    items = [
        _item("user-turn", Source.user_turn, "q", 20, priority=Priority.pinned),
        _item("h-new", Source.history, "x", 20),
        _item("h-old", Source.history, "x", 10),
        _item("t-old", Source.tool, "x", 17),
        _item("m", Source.memory, "x", -90),
        _item("d", Source.retrieval, "x", 0),
    ]
    hl = {Source.history: 10.0, Source.tool: 3.0, Source.memory: 180.0}
    r = recency_scores(items, hl)
    assert r["h-new"] == 1.0
    assert r["h-old"] == pytest.approx(math.exp(-1))
    assert r["t-old"] == pytest.approx(math.exp(-1))
    assert r["m"] == pytest.approx(math.exp(-0.5))  # 90 days, half-life param 180
    assert r["d"] == 1.0


def test_recency_with_datetimes() -> None:
    now = datetime(2026, 1, 31, 12)
    items = [
        _item("user-turn", Source.user_turn, "q", now, priority=Priority.pinned),
        _item("m", Source.memory, "x", now - timedelta(days=30)),
        _item("h", Source.history, "x", now - timedelta(hours=5)),
    ]
    r = recency_scores(items, {Source.memory: 30.0, Source.history: 5.0})
    assert r["m"] == pytest.approx(math.exp(-1)) and r["h"] == pytest.approx(math.exp(-1))


def test_tool_from_current_turn_has_higher_prior() -> None:
    sc = score_items(_request(_session()), TOK)
    assert sc.breakdown["tool-0"].source_prior == 0.6  # created on the current turn (10)
    assert sc.breakdown["tool-1"].source_prior == 0.3
    p = SourcePrior()
    assert (p.memory, p.retrieval, p.history) == (0.5, 0.5, 0.4)


# utility


def test_defaults_and_weighted_sum() -> None:
    assert UtilityWeights().normalised() == pytest.approx((1.0, 0.0, 0.0))  # DEV re-tune (M7)
    w = UtilityWeights(relevance=2, recency=1, source_prior=1)
    b = UtilityScorer(weights=w).score(_request(_session()), TOK).breakdown["hist-001"]
    expect = 0.5 * b.relevance + 0.25 * b.recency + 0.25 * b.source_prior
    assert b.utility == pytest.approx(expect, abs=1e-6)  # rounded to 6 decimals


def test_scoring_params_are_exposed_in_policy_params() -> None:
    for spec in POLICIES.values():
        sp = spec.default_params["scoring"]
        assert sp["utility_weights"] == {"relevance": 1.0, "recency": 0.0, "source_prior": 0.0}
        assert (sp["relevance"], sp["bm25_weight"], sp["cross_encoder"]) == ("hybrid", 0.2, False)
        assert sp["relevance_floors"] == DEFAULT_RELEVANCE_FLOORS
    pol = get_policy(
        "adaptive",
        scoring={"utility_weights": {"relevance": 1, "recency": 0, "source_prior": 0}},
    )
    assert pol.scoring.utility_weights.normalised() == (1.0, 0.0, 0.0)  # type: ignore[attr-defined]


def test_relevance_floor_is_per_scorer() -> None:
    assert ScoringParams().relevance_floor == DEFAULT_RELEVANCE_FLOORS["hybrid"]
    assert ScoringParams(relevance="bm25").relevance_floor == DEFAULT_RELEVANCE_FLOORS["bm25"]
    ce = ScoringParams(cross_encoder=True)
    assert ce.scorer_key == "hybrid+cross_encoder"
    assert ce.relevance_floor == DEFAULT_RELEVANCE_FLOORS["hybrid+cross_encoder"]
    with pytest.raises(ValueError):
        _ = ScoringParams(relevance_floors={}).relevance_floor
    # the adaptive policy reads the floor of its scorer unless overridden
    assert DynamicPolicy().floor == DEFAULT_RELEVANCE_FLOORS["hybrid"]
    assert (
        DynamicPolicy(scoring=ScoringParams(relevance="bm25")).floor
        == DEFAULT_RELEVANCE_FLOORS["bm25"]
    )
    assert DynamicPolicy(relevance_floor=0.5).floor == 0.5


def test_floors_match_the_dev_calibration_file() -> None:
    path = Path("results/relevance_floors_dev.json")
    if not path.exists():
        pytest.skip("run python -m eval.tune_weights --relevance-report")
    cal = json.loads(path.read_text(encoding="utf-8"))
    assert cal["split"] == "dev"
    assert DEFAULT_RELEVANCE_FLOORS["bm25"] == cal["floors"]["bm25"]
    assert DEFAULT_RELEVANCE_FLOORS["embedding"] == cal["floors"]["embedding"]
    assert DEFAULT_RELEVANCE_FLOORS["hybrid"] == cal["floors"][f"hybrid@{DEFAULT_BM25_WEIGHT}"]
    assert cal["winner"] == f"hybrid@{DEFAULT_BM25_WEIGHT}"


def test_relevance_is_z_scored_per_request() -> None:
    assert zscore([1.0, 2.0, 3.0]) == pytest.approx([-1.2247449, 0.0, 1.2247449])
    assert zscore([0.4, 0.4]) == [0.0, 0.0]
    assert zscore([]) == []
    sc = score_items(_request(_session()), TOK)
    zs = [b.relevance_z for b in sc.breakdown.values()]
    assert abs(sum(zs)) < 1e-4
    for si in sc.ranked():
        assert si.relevance == sc.breakdown[si.item.id].relevance_z
    # scale-free: rescaling every relevance leaves the z-scores unchanged
    assert zscore([0.1, 0.5, 0.9]) == zscore([10.0, 50.0, 90.0])


def test_adaptive_demand_uses_normalised_relevance() -> None:
    sc = score_items(_request(_session()), TOK)
    req = _request(_session())
    floor = 0.5
    alloc = DynamicPolicy(relevance_floor=floor).allocate(req, sc.by_source, 100_000)
    demand = alloc.explanation["demand"]
    for src, items in sc.by_source.items():
        expect = sum(si.weight for si in items if si.relevance >= floor)  # type: ignore[operator]
        assert demand.get(src.value, 0) == expect


def test_pinned_and_user_turn_are_not_scored() -> None:
    ids = {si.item.id for si in score_items(_request(_session()), TOK).ranked()}
    assert "sys-prompt" not in ids and "user-turn" not in ids and len(ids) == 8


def test_relevant_documents_rank_first_in_retrieval() -> None:
    sc = score_items(_request(_session()), TOK)
    assert [si.item.id for si in sc.by_source[Source.retrieval]][-1] == "doc-02"


def test_validation() -> None:
    with pytest.raises(ValueError):
        UtilityWeights(relevance=0, recency=0, source_prior=0)
    with pytest.raises(ValueError):
        SourcePrior(memory=1.5)
    with pytest.raises(ValueError):
        UtilityScorer(half_life={Source.history: 0})


def test_broken_relevance_scorer_is_rejected() -> None:
    class Bad:
        name = "bad"

        def score(self, query: str, items: Sequence[ContextItem]) -> list[float]:
            return [2.0] * len(items)

    assert isinstance(Bad(), Scorer)
    with pytest.raises(ValueError, match="contract"):
        UtilityScorer(relevance=Bad()).score(_request(_session()), TOK)


def test_trace_is_json_serialisable() -> None:
    tr = score_items(_request(_session()), TOK).trace()
    assert tr["relevance"] == "bm25" and {"doc-00", "hist-000"} <= set(tr["items"])
    json.dumps(tr)


# near-duplicates


def _with_copy(extra: list[ContextItem]) -> list[ContextItem]:
    return [*_session(), *extra]


def test_minhash_drops_the_lower_scoring_copy() -> None:
    copy = _item("tool-9", Source.tool, ARTHUR + " (Wikipedia)", 2)
    sc = score_items(_request(_with_copy([copy])), TOK)
    assert sc.duplicates == {"tool-9": "doc-00"}
    assert "tool-9" not in {si.item.id for si in sc.ranked()}
    assert sc.breakdown["tool-9"].duplicate_of == "doc-00"


def test_duplicate_of_a_pinned_item_is_dropped() -> None:
    pinned_text = "Always verify the customer's identity before discussing any order details."
    items = [
        _item("sys-safety", Source.system, pinned_text, priority=Priority.pinned),
        _item("mem-07", Source.memory, pinned_text, -3),
    ]
    sc = score_items(_request(items), TOK)
    assert sc.duplicates == {"mem-07": "sys-safety"}


def test_history_gets_exact_dedup_only() -> None:
    reply = (
        "Thanks for waiting. I have checked your order and the parcel left our warehouse "
        "on Monday; it should arrive within three working days."
    )
    near = reply + " Cheers."  # Jaccard of 3-shingles ~0.96
    items = [
        _item("hist-001", Source.history, reply, 1),
        _item("hist-005", Source.history, near, 5),  # near-duplicate: kept (details matter)
        _item("hist-009", Source.history, "  " + reply.replace(" ", "  ") + " ", 9),  # exact
    ]
    sc = score_items(_request(items, query="parcel"), TOK)
    assert set(sc.duplicates) == {"hist-001"} or set(sc.duplicates) == {"hist-009"}
    assert "hist-005" not in sc.duplicates
    # the same near-duplicate pair *is* merged when it is memory or tool content
    mem = [_item("mem-01", Source.memory, reply, -1), _item("mem-02", Source.memory, near, -2)]
    assert len(score_items(_request(mem, query="parcel"), TOK).duplicates) == 1


def test_short_items_are_never_deduplicated() -> None:
    items = [
        _item("m1", Source.memory, "Prefers email."),
        _item("m2", Source.memory, "Prefers email."),
    ]
    assert score_items(_request(items), TOK).duplicates == {}


def test_dedup_can_be_disabled_or_embedding_based() -> None:
    copy = _item("tool-9", Source.tool, ARTHUR, 2)
    assert UtilityScorer(dedup=None).score(_request(_with_copy([copy])), TOK).duplicates == {}
    emb_dedup = EmbeddingDeduplicator(CachedEncoder(_fake_encode), threshold=0.95)
    sc = UtilityScorer(dedup=emb_dedup).score(_request(_with_copy([copy])), TOK)
    assert sc.duplicates == {"tool-9": "doc-00"}


def test_minhash_similarity_is_deterministic() -> None:
    items = [_item("a", Source.memory, ARTHUR), _item("b", Source.memory, ARTHUR + " Extra.")]
    pairs = {MinHashDeduplicator(seed=s).similar_pairs(items) == {(0, 1)} for s in (1, 2, 42)}
    assert pairs == {True}
    assert MinHashDeduplicator().similar_pairs(items) == MinHashDeduplicator().similar_pairs(items)


# packing weights


def test_weight_counts_the_rendered_item() -> None:
    for si in score_items(_request(_session()), TOK).ranked():
        assert si.weight == TOK.count(render_item(si.item)) + ITEM_BOUNDARY_SLACK
        assert si.weight > si.item.token_count  # label and separator are paid for


def test_render_labels() -> None:
    s = {it.id: it for it in _session()}
    assert render_item(s["hist-001"]).startswith("[hist-001] assistant: ")
    assert render_item(s["doc-00"]).startswith("[doc-00] document:\n")
    assert render_item(s["tool-0"]).startswith("[tool-0] tool output (web_search):\n")
    assert render_item(s["mem-00"]).endswith("\n\n")
    assert item_weight(TOK, s["mem-00"], "short") < item_weight(TOK, s["mem-00"])


_text = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=80)


@settings(max_examples=200, deadline=None)
@given(contents=st.lists(_text, min_size=1, max_size=8), seed=st.integers(0, 2**16))
def test_weights_cover_the_concatenated_prompt(contents: list[str], seed: int) -> None:
    """Summed item weights never under-count the items rendered back to back inside a
    message, even though BPE merges across boundaries."""
    rng = random.Random(seed)
    srcs = [Source.history, Source.memory, Source.retrieval, Source.tool]
    items = [
        _item(f"i{i}", rng.choice(srcs), c, i, metadata={"role": "user", "tool_name": "t"})
        for i, c in enumerate(contents)
    ]
    body = "".join(render_item(it) for it in items)
    rendered = DEFAULT_TEMPLATE.render([("system", ""), ("user", body)])
    margin = DEFAULT_TEMPLATE.overhead(TOK)
    assert TOK.count(rendered) <= sum(item_weight(TOK, it) for it in items) + margin


# determinism, invariance, range


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 2**16))
def test_deterministic_and_input_order_invariant(seed: int) -> None:
    items = _with_copy([_item("tool-9", Source.tool, ARTHUR, 2)])
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    a = score_items(_request(items), TOK)
    b = score_items(_request(shuffled), TOK)
    assert [si.item.id for si in a.ranked()] == [si.item.id for si in b.ranked()]
    assert a.breakdown == b.breakdown and a.duplicates == b.duplicates


@settings(max_examples=100, deadline=None)
@given(
    contents=st.lists(_text, min_size=1, max_size=10),
    query=_text,
    w=st.tuples(*(st.floats(0, 5) for _ in range(3))).filter(lambda t: sum(t) > 0.01),
)
def test_scores_always_in_unit_interval(contents: list[str], query: str, w) -> None:
    srcs = [Source.history, Source.memory, Source.retrieval, Source.tool]
    items = [_item(f"i{i}", srcs[i % 4], c, -i) for i, c in enumerate(contents)]
    scorer = UtilityScorer(weights=UtilityWeights(relevance=w[0], recency=w[1], source_prior=w[2]))
    sc = scorer.score(_request(items, query=query), TOK)
    assert all(0.0 <= b.relevance <= 1.0 for b in sc.breakdown.values())
    assert all(0.0 <= b.recency <= 1.0 for b in sc.breakdown.values())
    assert all(0.0 <= si.score <= 1.0 and si.weight >= 1 for si in sc.ranked())


# gold paragraphs on real HotpotQA questions (50 DEV questions, committed fixture)

GOLD_TOP4_FLOOR = 0.60


def _both_gold_in_top4(scorer: Scorer) -> float:
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))
    hits = 0
    for r in rows:
        items = [_item(d["id"], Source.retrieval, d["content"]) for d in r["docs"]]
        req = _request(items, query=r["query"])
        sc = UtilityScorer(relevance=scorer).score(req, TOK)
        top4 = [si.item.id for si in sc.by_source[Source.retrieval][:4]]
        hits += all(g in top4 for g in r["gold_doc_ids"])
    return hits / len(rows)


def test_gold_paragraphs_rank_in_top4_bm25() -> None:
    rate = _both_gold_in_top4(BM25Scorer())
    print(f"\nBM25: both gold paragraphs in top-4 for {rate:.0%} of 50 dev questions")
    assert rate >= GOLD_TOP4_FLOOR


def _local_embedding() -> EmbeddingScorer | None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download inside the test suite
    try:
        return EmbeddingScorer.from_pretrained()
    except Exception:
        return None


def test_gold_paragraphs_rank_in_top4_hybrid() -> None:
    emb = _local_embedding()
    if emb is None:
        pytest.skip("sentence-transformers model not available offline")
    rate = _both_gold_in_top4(HybridScorer(embedding=emb))
    print(f"\nhybrid: both gold paragraphs in top-4 for {rate:.0%} of 50 dev questions")
    assert rate >= GOLD_TOP4_FLOOR
