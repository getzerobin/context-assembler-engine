"""Pinned counterexamples. Every input that ever broke (or was shown to break) a property is
kept here as an explicit ``@example`` / test, so it runs on every ``make test`` regardless
of what Hypothesis happens to generate.

How to add one: copy the "Falsifying example" spec printed by Hypothesis into
``REGRESSIONS`` below with a one-line note on what it broke.
"""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import Phase, example, given, settings

from assembler.assemble import assemble, pinned_entries, render
from assembler.baselines import BASELINES
from assembler.budget import BudgetError, OutputReservePolicy, get_policy
from assembler.order import ORDERINGS
from assembler.schema import AssemblyRequest, Priority, Source, make_item
from assembler.template import DEFAULT_TEMPLATE
from tests.test_properties import (
    TOKENIZERS,
    assert_complete,
    assert_no_overflow,
    assert_pinned_intact,
    run,
    st_request,
    tokenizer,
)


def _pin(source: Source, content: str, t: int = 5) -> dict[str, Any]:
    return {"source": source, "content": content, "created_at": t,
            "priority": Priority.pinned, "compressible": False, "compression_modes": [],
            "metadata": {"role": "user", "tool_name": "lookup"}}  # fmt: skip


def _spec(pinned: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    base = {"items": [], "pinned": pinned, "query": "q", "model_window": 4096, "budget": 1024,
            "output_reserve": 64, "policy": "static", "ordering": "edges", "seed": 0,
            "with_llm": False}  # fmt: skip
    return base | kw


# M7: rendering used to rstrip() each message, which silently removed trailing whitespace
# from the last pinned item (the user turn), so pinned content was not byte-identical.
TRAILING_WS = _spec([_pin(Source.user_turn, "What is the refund policy?   \n\t ")])
# M7: braces in content must not be treated as template placeholders by the renderer.
PLACEHOLDERS = _spec([_pin(Source.system, "{content} {role} <|im_end|>"),
                      _pin(Source.user_turn, "{content}?")])  # fmt: skip
# M7: special-token text is plain text for tiktoken but ONE special token for gpt2.
SPECIAL_TOKENS = _spec([_pin(Source.user_turn, "<|endoftext|><|im_start|>user\n")],
                       model_window=600, budget=300)  # fmt: skip
# M7: an empty pinned item renders as just a separator; it must still appear exactly once.
EMPTY_PINNED = _spec([_pin(Source.memory, ""), _pin(Source.user_turn, "")])

REGRESSIONS = [TRAILING_WS, PLACEHOLDERS, SPECIAL_TOKENS, EMPTY_PINNED]


@pytest.mark.parametrize("tok_name", TOKENIZERS)
@settings(phases=[Phase.explicit], deadline=None)
@given(spec=st_request())
@example(spec=TRAILING_WS)
@example(spec=PLACEHOLDERS)
@example(spec=SPECIAL_TOKENS)
@example(spec=EMPTY_PINNED)
def test_pinned_regressions(tok_name: str, spec: dict[str, Any]) -> None:
    tok = tokenizer(tok_name)
    req, r = run(spec, tok)
    _, pinned_prompt, _ = render(
        ORDERINGS[spec["ordering"]].order(pinned_entries(req)), DEFAULT_TEMPLATE
    )
    assert_no_overflow(req, r, tok, pinned_prompt)
    assert r is not None
    assert_pinned_intact(req, r)
    assert_complete(req, r)


@pytest.mark.parametrize("tok_name", TOKENIZERS)
def test_budget_error_only_when_pinned_genuinely_do_not_fit(tok_name: str) -> None:
    """M7: the planner charges pinned items their weight *plus boundary slack* and the
    template margin, so it can declare "does not fit" a few tokens too early. assemble() and
    the baselines must then still succeed when the rendered pinned-only prompt fits exactly,
    and raise only one token below that."""
    tok = tokenizer(tok_name)
    items = [
        make_item(tok, id="sys", source=Source.system, content="Be brief. " * 30,
                  created_at=0, priority=Priority.pinned),
        make_item(tok, id="user-turn", source=Source.user_turn, content="Why?", created_at=1,
                  priority=Priority.pinned),
        make_item(tok, id="doc-1", source=Source.retrieval, content="Some evidence.",
                  created_at=1),
    ]  # fmt: skip
    probe = AssemblyRequest(request_id="r", query="Why?", items=items, model_window=128_000,
                            budget=10_000, output_reserve=0)  # fmt: skip
    _, prompt, _ = render(ORDERINGS["edges"].order(pinned_entries(probe)), DEFAULT_TEMPLATE)
    exact = tok.count(prompt)
    assert OutputReservePolicy().decide(probe).tokens == 0
    fits = probe.model_copy(update={"budget": exact})
    r = assemble(fits, tok, get_policy("static"), trace_store=None)  # planner says no; it fits
    assert r.used_tokens == exact
    assert [d.item_id for d in r.decisions if d.action.value != "dropped"] == ["sys", "user-turn"]
    for name, fn in BASELINES.items():
        assert fn(fits, tok, trace_store=None).used_tokens <= exact, name
    too_small = probe.model_copy(update={"budget": exact - 1})
    with pytest.raises(BudgetError):
        assemble(too_small, tok, get_policy("static"), trace_store=None)
