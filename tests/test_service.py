"""The HTTP service: POST /assemble, GET /policies, GET /traces/{id}."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from assembler.assemble import TraceStore
from assembler.scoring import BM25Scorer, UtilityScorer
from assembler.tokenizer import get_tokenizer
from eval.make_sessions import load_sessions
from service.api import create_app

TOK = get_tokenizer("o200k_base")
SESSIONS = load_sessions(Path(__file__).parent / "fixtures" / "sessions5.jsonl", TOK)
MANIFEST_KEYS = {"trace_id", "budget", "used", "reserved_output", "included", "dropped"}


def client(store: TraceStore | None = None) -> TestClient:
    app = create_app(
        tokenizer=TOK,
        scorer_factory=lambda: UtilityScorer(relevance=BM25Scorer()),
        trace_store=store if store is not None else TraceStore(max_items=50),
    )
    return TestClient(app)


def body(i: int = 0, budget: int = 1500, **extra: Any) -> dict[str, Any]:
    items = [
        it.model_dump(mode="json", exclude={"token_count", "tokenizer_name"})
        for it in SESSIONS[i].request.items
    ]
    return {"items": items, "budget": budget, **extra}


def test_policies_lists_every_policy_with_params() -> None:
    r = client().get("/policies")
    assert r.status_code == 200
    d = r.json()
    names = {p["name"] for p in d["policies"]}
    assert names == {"static", "adaptive", "global"}
    static = next(p for p in d["policies"] if p["name"] == "static")
    assert static["params"] and static["description"]
    assert set(d["orderings"]) == {"arrival", "relevance_desc", "edges"}
    assert d["default_policy"] in names and d["default_ordering"] in d["orderings"]


@pytest.mark.parametrize("policy", ["static", "adaptive", "global"])
@pytest.mark.parametrize("budget", [600, 1500, 6000])
def test_assemble_returns_prompt_and_manifest_within_budget(policy: str, budget: int) -> None:
    b = body(1, budget, policy=policy)
    r = client().post("/assemble", json=b)
    assert r.status_code == 200, r.text
    d = r.json()
    assert MANIFEST_KEYS <= set(d)
    assert d["used"] <= budget and d["used"] == TOK.count(d["prompt"])  # server recount
    for inc in d["included"]:
        assert set(inc) == {"id", "source", "tokens", "score", "action"}
        assert inc["action"] in {"kept", "compressed"}
    for drop in d["dropped"]:
        assert set(drop) == {"id", "reason", "score"} and drop["reason"]
    seen = [x["id"] for x in d["included"]] + [x["id"] for x in d["dropped"]]
    assert sorted(seen) == sorted(it["id"] for it in b["items"])  # every item, exactly once
    assert d["messages"][-1]["role"] == "user"
    turn = next(it for it in b["items"] if it["source"] == "user_turn")
    assert d["messages"][-1]["content"].rstrip().endswith(turn["content"].rstrip())  # last
    assert sum(d["per_source_tokens"].values()) <= d["used"]


def test_assemble_is_deterministic_and_traceable() -> None:
    c = client()
    a = c.post("/assemble", json=body(2, 1200)).json()
    b = c.post("/assemble", json=body(2, 1200)).json()
    assert a["trace_id"] == b["trace_id"] and a["prompt"] == b["prompt"]
    t = c.get(f"/traces/{a['trace_id']}")
    assert t.status_code == 200
    tr = t.json()
    assert tr["trace_id"] == a["trace_id"] and tr["policy"] == "adaptive"
    assert c.get("/traces/does-not-exist").status_code == 404


def test_empty_trace_store_is_not_replaced(tmp_path: Path) -> None:
    """Regression: an empty TraceStore is falsy (__len__ == 0); ``store or default`` used to
    swap the caller's sqlite-backed store for a fresh in-memory one."""
    store = TraceStore(sqlite_path=tmp_path / "t.sqlite")
    assert len(store) == 0
    tid = client(store).post("/assemble", json=body(0)).json()["trace_id"]
    assert tid in store


def test_traces_survive_a_restart_with_sqlite(tmp_path: Path) -> None:
    db = tmp_path / "traces.sqlite"
    tid = client(TraceStore(sqlite_path=db)).post("/assemble", json=body(0)).json()["trace_id"]
    fresh = client(TraceStore(sqlite_path=db))  # a new process reading the same file
    assert fresh.get(f"/traces/{tid}").json()["trace_id"] == tid


def test_client_cannot_supply_token_counts() -> None:
    b = body(0)
    b["items"][0]["token_count"] = 1  # an attempt to under-report
    r = client().post("/assemble", json=b)
    assert r.status_code == 422


def test_include_prompt_false_returns_only_the_manifest() -> None:
    d = client().post("/assemble", json=body(0, include_prompt=False)).json()
    assert d["prompt"] is None and d["messages"] is None and MANIFEST_KEYS <= set(d)


def test_policy_params_override_defaults() -> None:
    shares = {"system": 0.1, "history": 0.1, "memory": 0.1, "retrieval": 0.6, "tool": 0.1}
    b = body(1, 1500, policy="static", policy_params={"shares": shares})
    assert client().post("/assemble", json=b).status_code == 200
    bad = body(1, 1500, policy="static", policy_params={"no_such_param": 1})
    assert client().post("/assemble", json=bad).status_code == 422


@pytest.mark.parametrize(
    "change, fragment",
    [
        ({"policy": "nope"}, "unknown policy"),
        ({"ordering": "nope"}, "unknown ordering"),
        ({"budget": 0}, "budget"),
    ],
)
def test_bad_requests_are_422(change: dict[str, Any], fragment: str) -> None:
    r = client().post("/assemble", json=body(0, **change))
    assert r.status_code == 422 and fragment in r.text


def test_unpinned_user_turn_is_rejected() -> None:
    b = body(0)
    turn = next(it for it in b["items"] if it["source"] == "user_turn")
    turn["priority"] = "scored"
    r = client().post("/assemble", json=b)
    assert r.status_code == 422 and "must be pinned" in r.text


def test_pinned_items_that_cannot_fit_give_a_clear_error() -> None:
    b = body(0, budget=40)  # the system prompt alone is larger than 40 tokens
    r = client().post("/assemble", json=b)
    assert r.status_code == 422
    assert r.json()["detail"]["error"] == "pinned_items_do_not_fit"


def test_scorer_is_built_once_at_startup() -> None:
    built: list[int] = []

    def factory() -> UtilityScorer:
        built.append(1)
        return UtilityScorer(relevance=BM25Scorer())

    app = create_app(tokenizer=TOK, scorer_factory=factory, trace_store=TraceStore())
    with TestClient(app) as c:  # the context manager runs the lifespan (start-up)
        assert built == [1]
        c.post("/assemble", json=body(0))
        c.post("/assemble", json=body(1))
    assert built == [1]
