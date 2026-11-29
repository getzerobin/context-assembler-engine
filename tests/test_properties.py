"""Property-based overflow safety (M7), run with TWO tokenizers.

    pytest tests/test_properties.py --hypothesis-show-statistics

Every property runs for tiktoken ``o200k_base`` and the Hugging Face ``gpt2`` tokenizer
(byte-level BPE with a real ``<|endoftext|>`` special token), which tokenise the adversarial
strings below very differently; passing with both shows the guarantees come from re-counting
with *the* tokenizer, not from assumptions about one.

The number of examples comes from the Hypothesis profile (``HYPOTHESIS_PROFILE=ci`` gives
500 derandomized examples, ``dev`` gives 50; see ``tests/conftest.py``).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from assembler.assemble import TraceStore, assemble, pinned_entries, render
from assembler.baselines import BASELINES, _layout
from assembler.budget import BudgetError, OutputReservePolicy, get_policy
from assembler.compress import FakeLLM, default_compressors
from assembler.order import ORDERINGS
from assembler.schema import (
    Action,
    AssemblyRequest,
    AssemblyResult,
    CompressionMode,
    ContextItem,
    DecisionReason,
    Priority,
    Source,
    make_item,
)
from assembler.scoring import BM25Scorer, ScoringParams
from assembler.template import (
    DEFAULT_TEMPLATE,
    ITEM_SEPARATOR,
    item_label,
    item_weight,
    render_item,
)
from assembler.tokenizer import Tokenizer, get_tokenizer

# max_examples comes from the Hypothesis profile (tests/conftest.py): ci = 500, dev = 50
PROPS = settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
TOKENIZERS = ["o200k_base", "hf:gpt2"]


@cache
def _tokenizer(name: str) -> Tokenizer | None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # tests never download
    tok = get_tokenizer(name)
    try:
        tok.count("probe")
    except Exception:
        return None
    return tok


def tokenizer(name: str) -> Tokenizer:
    tok = _tokenizer(name)
    if tok is None:
        pytest.skip(f"tokenizer {name} not available offline")
    return tok


# strategies

REAL = [
    "The New Marriage Law was passed in the People's Republic of China on May 1, 1950.",
    "Arthur's Magazine (1844-1846) was an American literary periodical.",
    "Hi, my parcel has not arrived yet. Can you check order 7731 for me?",
    "Sure! I have opened ticket T-67125 and escalated it to the warehouse team.",
    "Usually pays with a card ending in 3505.",
    "Please verify the customer's identity before discussing account details.",
]
ADVERSARIAL = st.one_of(
    st.integers(1, 40).map(lambda k: "😀" * k),
    st.integers(1, 40).map(lambda k: "汉字测试，上下文组装。" * k),
    st.integers(1, 3000).map(lambda k: "z" * k),  # one long unbroken token run
    st.integers(1, 200).map(lambda k: "ab12" * k),
    st.integers(1, 50).map(lambda k: " " * k + "\n\t" * (k % 5) + "\r\n"),
    st.sampled_from([
        "<|endoftext|>", "<|im_start|>user\n", "<|im_end|>", "<|im_start|>assistant\n",
        "<|endoftext|><|endoftext|>", "​​", "é", "ﬁﬂ", "{content}", "{role}",
        "[doc-01] document:\n", "\x00", "🏳️‍🌈👨‍👩‍👧", "Ω≈ç√∫", "  ", "\n\n\n",
    ]),
)  # fmt: skip
PIECE = st.one_of(st.text(max_size=120), st.sampled_from(REAL), ADVERSARIAL)
CONTENT = st.lists(PIECE, max_size=6).map("".join)
JSON_CONTENT = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.text(max_size=30)),
    lambda kids: st.one_of(st.lists(kids, max_size=8),
                           st.dictionaries(st.text(max_size=8), kids, max_size=6)),
    max_leaves=40,
).map(lambda v: json.dumps({"tool": "lookup", "data": v}, indent=2,
                           ensure_ascii=False))  # fmt: skip

MODES: dict[Source, list[CompressionMode]] = {
    Source.system: [CompressionMode.truncate_tail],
    Source.history: [CompressionMode.summarize, CompressionMode.truncate_tail],
    Source.memory: [CompressionMode.extractive, CompressionMode.truncate_head],
    Source.retrieval: [CompressionMode.extractive, CompressionMode.truncate_tail],
    Source.tool: [CompressionMode.json, CompressionMode.extractive, CompressionMode.truncate_tail],
}
BASE_TIME = datetime(2026, 1, 1)
CREATED = st.one_of(
    st.integers(-1000, 1000),
    st.integers(0, 10_000).map(lambda h: BASE_TIME + timedelta(hours=h)),
)


@st.composite
def st_item(draw: Any, pinned: bool = False) -> dict[str, Any]:
    """A raw item spec (built with the tokenizer under test inside each test)."""
    if pinned:
        source = draw(st.sampled_from([Source.system, Source.user_turn, Source.memory]))
    else:
        source = draw(st.sampled_from(list(MODES)))
    content = draw(JSON_CONTENT if source is Source.tool and draw(st.booleans()) else CONTENT)
    compressible = not pinned and draw(st.booleans())
    return {
        "source": source,
        "content": content,
        "created_at": draw(CREATED),
        "priority": Priority.pinned if pinned else Priority.scored,
        "compressible": compressible,
        "compression_modes": MODES[source] if compressible else [],
        "metadata": {"role": draw(st.sampled_from(["user", "assistant"])), "tool_name": "lookup"},
    }


LOG_WINDOW = st.floats(math.log(512), math.log(1_000_000)).map(lambda x: int(math.exp(x)))


@st.composite
def st_request(draw: Any) -> dict[str, Any]:
    window = draw(LOG_WINDOW)
    return {
        "items": [draw(st_item()) for _ in range(draw(st.integers(0, 60)))],
        "pinned": [draw(st_item(pinned=True)) for _ in range(draw(st.integers(1, 3)))],
        "query": draw(st.one_of(st.sampled_from(REAL), CONTENT)),
        "model_window": window,
        "budget": draw(st.integers(256, max(256, window))),
        "output_reserve": draw(st.integers(0, window // 2)),
        "policy": draw(st.sampled_from(["static", "adaptive", "global"])),
        "ordering": draw(st.sampled_from(sorted(ORDERINGS))),
        "seed": draw(st.integers(0, 2**31 - 1)),
        "with_llm": draw(st.booleans()),
    }


LONG = st.lists(st.one_of(st.sampled_from(REAL), PIECE), min_size=4, max_size=25).map(" ".join)


@st.composite
def st_compression_request(draw: Any) -> dict[str, Any]:
    """Biased towards the compression path: short pinned items, many long compressible
    candidates, a tight budget in a mid-size window."""
    spec = draw(st_request())
    window = draw(st.integers(4096, 200_000))
    pinned = [dict(p, content=draw(st.sampled_from(REAL))) for p in spec["pinned"]]
    items = []
    for it in spec["items"][:30] or [draw(st_item())]:
        src = it["source"]
        long = draw(JSON_CONTENT if src is Source.tool else LONG)
        items.append(dict(it, content=long, compressible=True, compression_modes=MODES[src]))
    budget, reserve = draw(st.integers(256, 3000)), draw(st.integers(0, 512))
    return spec | {"pinned": pinned, "items": items, "model_window": window, "budget": budget,
                   "output_reserve": reserve, "query": draw(st.sampled_from(REAL))}  # fmt: skip


def build(spec: dict[str, Any], tok: Tokenizer) -> AssemblyRequest:
    items: list[ContextItem] = []
    for k, it in enumerate(spec["pinned"]):
        items.append(make_item(tok, id=f"pin-{k}", **it))
    for k, it in enumerate(spec["items"]):
        items.append(make_item(tok, id=f"{it['source'].value}-{k:02d}", **it))
    return AssemblyRequest(
        request_id="prop", query=spec["query"], items=items, model_window=spec["model_window"],
        budget=min(spec["budget"], spec["model_window"]), output_reserve=spec["output_reserve"],
        policy=spec["policy"], seed=spec["seed"],
    )  # fmt: skip


def run(
    spec: dict[str, Any], tok: Tokenizer, store: TraceStore | None = None
) -> tuple[AssemblyRequest, AssemblyResult | None]:
    req = build(spec, tok)
    comps = default_compressors(BM25Scorer(), llm_fn=FakeLLM() if spec["with_llm"] else None,
                                cache_dir=None)  # fmt: skip
    try:
        r = assemble(req, tok, get_policy(req.policy), compressors=comps,
                     ordering=ORDERINGS[spec["ordering"]], trace_store=store)  # fmt: skip
    except BudgetError:
        event("outcome: BudgetError (pinned genuinely too big)")
        return req, None
    label_coverage(req, r)
    return req, r


def label_coverage(req: AssemblyRequest, r: AssemblyResult) -> None:
    """Hypothesis events, so --hypothesis-show-statistics shows which paths were exercised."""
    n_comp = sum(d.action is Action.compressed for d in r.decisions)
    n_drop = sum(d.action is Action.dropped for d in r.decisions)
    scored = sum(it.priority is not Priority.pinned for it in req.items)
    event("outcome: ok")
    event(f"compressed items: {'0' if n_comp == 0 else '1-2' if n_comp < 3 else '3+'}")
    event("summary item in prompt: " + str(any(d.item_id.startswith("hist-summary-")
                                               for d in r.decisions)))  # fmt: skip
    if scored:
        event("dropped: " + ("all scored (pinned-only)" if n_drop >= scored
                             else "some" if n_drop else "none"))  # fmt: skip
    n_fill = sum(d.reason is DecisionReason.fills_leftover for d in r.decisions)
    event(f"top-up filled items: {'0' if n_fill == 0 else '1-2' if n_fill < 3 else '3+'}")
    w = req.model_window
    event(f"window: {'<4k' if w < 4096 else '4k-128k' if w <= 128_000 else '>128k'}")


def limit_of(req: AssemblyRequest) -> tuple[int, int]:
    reserve = OutputReservePolicy().decide(req).tokens
    return min(req.budget, req.model_window - reserve), reserve


# property helpers (shared by the assembler and the baselines)


def assert_no_overflow(req: AssemblyRequest, r: AssemblyResult | None, tok: Tokenizer,
                       pinned_only_prompt: str) -> None:  # fmt: skip
    limit, reserve = limit_of(req)
    if r is None:  # BudgetError: only if the pinned items genuinely do not fit when rendered
        assert tok.count(pinned_only_prompt) > limit
        return
    assert tok.count(r.prompt_text) == r.used_tokens  # re-counted, never estimated
    assert r.used_tokens + r.reserved_output <= req.model_window
    assert r.used_tokens <= req.budget
    assert r.reserved_output == reserve


def assert_pinned_intact(req: AssemblyRequest, r: AssemblyResult) -> None:
    for it in req.items:
        if it.priority is not Priority.pinned:
            continue
        spans = [sp for sp in r.spans if sp.original_id == it.id]
        assert len(spans) == 1, f"{it.id} appears {len(spans)} times"
        sp = spans[0]
        assert sp.item_id == it.id  # never a compressed copy
        assert r.prompt_text[sp.start : sp.end] == render_item(it)
        label = item_label(it)
        body = r.prompt_text[sp.start + len(label) : sp.end - len(ITEM_SEPARATOR)]
        assert body == it.content  # byte-identical
        d = next(d for d in r.decisions if d.item_id == it.id)
        assert d.action is Action.kept and d.final_tokens == it.token_count


def assert_complete(req: AssemblyRequest, r: AssemblyResult) -> None:
    ids = [d.item_id for d in r.decisions]
    req_ids = {it.id for it in req.items}
    assert sorted(i for i in ids if i in req_ids) == sorted(req_ids)  # exactly one each
    extra = [i for i in ids if i not in req_ids]
    assert all(i.startswith("hist-summary-") for i in extra) and len(extra) == len(set(extra))
    included = {d.item_id for d in r.decisions if d.action is not Action.dropped}
    in_prompt = [sp.original_id for sp in r.spans]
    assert len(in_prompt) == len(set(in_prompt))
    assert included == set(in_prompt)


def same(a: AssemblyResult, b: AssemblyResult) -> None:
    assert a.prompt_text == b.prompt_text
    assert a.decisions == b.decisions
    assert a.per_source_tokens == b.per_source_tokens


# the properties


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@PROPS
@given(spec=st_request())
def test_no_overflow(tok_name: str, spec: dict[str, Any]) -> None:
    tok = tokenizer(tok_name)
    req, r = run(spec, tok)
    ordering = ORDERINGS[spec["ordering"]]
    _, pinned_prompt, _ = render(ordering.order(pinned_entries(req)), DEFAULT_TEMPLATE)
    assert_no_overflow(req, r, tok, pinned_prompt)


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@PROPS
@given(spec=st_request())
def test_pinned_invariant(tok_name: str, spec: dict[str, Any]) -> None:
    tok = tokenizer(tok_name)
    req, r = run(spec, tok)
    if r is not None:
        assert_pinned_intact(req, r)


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@PROPS
@given(spec=st_request())
def test_determinism(tok_name: str, spec: dict[str, Any]) -> None:
    tok = tokenizer(tok_name)
    _, a = run(spec, tok)
    _, b = run(spec, tok)
    assert (a is None) == (b is None)
    if a is not None and b is not None:
        same(a, b)


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@PROPS
@given(spec=st_request())
def test_decisions_complete(tok_name: str, spec: dict[str, Any]) -> None:
    tok = tokenizer(tok_name)
    req, r = run(spec, tok)
    if r is not None:
        assert_complete(req, r)


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@PROPS
@given(spec=st.one_of(st_request(), st_compression_request()))
def test_compression_bound(tok_name: str, spec: dict[str, Any]) -> None:
    tok = tokenizer(tok_name)
    _, r = run(spec, tok)
    if r is None:
        return
    spans = {sp.original_id: sp for sp in r.spans}
    for d in r.decisions:
        if d.action is not Action.compressed:
            continue
        assert d.final_tokens < d.original_tokens
        assert d.target_tokens is not None and d.final_tokens <= d.target_tokens
        sp = spans[d.item_id]
        assert sp.item_id != d.item_id  # a compressed copy was rendered
        rendered = r.prompt_text[sp.start : sp.end]
        assert rendered.endswith(ITEM_SEPARATOR)


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@pytest.mark.parametrize("baseline", sorted(BASELINES))
@PROPS
@given(spec=st_request())
def test_baselines_obey_the_same_properties(tok_name: str, baseline: str, spec) -> None:
    tok = tokenizer(tok_name)
    req = build(spec, tok)

    def go() -> AssemblyResult | None:
        try:
            return BASELINES[baseline](req, tok, trace_store=None)
        except BudgetError:
            return None

    a, b = go(), go()
    _, pinned_prompt, _ = render(_layout(pinned_entries(req), []), DEFAULT_TEMPLATE)
    assert_no_overflow(req, a, tok, pinned_prompt)  # 1
    assert (a is None) == (b is None)
    if a is not None and b is not None:
        assert_pinned_intact(req, a)  # 2
        same(a, b)  # 3
        assert_complete(req, a)


# determinism with the SHIPPED scorer (hybrid BM25 + MiniLM embeddings, disk cache)


@cache
def _shipped_scorer_available() -> bool:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        ScoringParams().build(cache_dir=None)
    except Exception:
        return False
    return True


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(spec=st_request())
def test_determinism_with_shipped_scorer(tok_name: str, spec: dict[str, Any]) -> None:
    """Run A computes embeddings into a fresh disk cache; run B uses a *new* scorer that
    reads them back (what a later process sees); run C reuses A's in-memory cache. All three
    must produce the same prompt, decisions and per-source tokens."""
    tok = tokenizer(tok_name)
    if not _shipped_scorer_available():
        pytest.skip("sentence-transformers model not available offline")
    req = build(spec, tok)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        a_scorer = ScoringParams().build(cache_dir=Path(d))
        b_scorer = ScoringParams().build(cache_dir=Path(d))

        def go(scorer: Any) -> AssemblyResult | None:
            comps = default_compressors(scorer.relevance, llm_fn=None, cache_dir=None)
            try:
                return assemble(req, tok, get_policy(req.policy), scorer=scorer,
                                compressors=comps, ordering=ORDERINGS[spec["ordering"]],
                                trace_store=None)  # fmt: skip
            except BudgetError:
                return None

        a = go(a_scorer)
        b = go(b_scorer)
        c = go(a_scorer)
    assert (a is None) == (b is None) == (c is None)
    if a is not None and b is not None and c is not None:
        same(a, b)
        same(a, c)
        assert a.policy_name == req.policy


# 7. no wasted space

WASTE_REASONS = {
    DecisionReason.low_utility,
    DecisionReason.over_source_budget,
    DecisionReason.over_global_budget,
}


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@PROPS
@given(spec=st_request())
def test_no_wasted_space(tok_name: str, spec: dict[str, Any]) -> None:
    """Every candidate dropped for budget or utility reasons costs more than the tokens left
    unused, ``min(budget, window - reserve) - used``. Per-source quotas do not excuse a drop:
    after the final recount, assemble() offers the real leftover to every dropped
    candidate (``top_up``), so quotas only decide *priority*, never waste. Excluded by
    design: duplicates (dropping them is the point) and history turns folded into a summary
    (their content is in the prompt). An item whose weight fits but whose rendered
    addition overflows (BPE merges) is listed in the trace under ``fill.overflowed``."""
    tok = tokenizer(tok_name)
    store = TraceStore(max_items=4)
    req, r = run(spec, tok, store)
    if r is None:
        return
    trace = store.get(r.trace_id)
    assert trace is not None
    overflowed = set(trace["fill"]["overflowed"])
    unused = min(req.budget, req.model_window - r.reserved_output) - r.used_tokens
    items = {it.id: it for it in req.items}
    for d in r.decisions:
        if d.action is Action.dropped and d.reason in WASTE_REASONS and d.item_id not in overflowed:
            assert item_weight(tok, items[d.item_id]) > unused, (d.item_id, d.reason, unused)
