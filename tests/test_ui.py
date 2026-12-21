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


# Playground: a request typed into the page, run through the POST /assemble path.

from assembler.schema import ChatMessage  # noqa: E402
from eval.llm import CachedLLM, Completion, OllamaChat  # noqa: E402
from service.core import AssembleError  # noqa: E402
from ui.inspect_core import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    EXAMPLE_QUESTION,
    EXAMPLE_ROWS,
    Answer,
    AskBlocked,
    ask_model,
    error_parts,
    playground_body,
    rows_from_session,
    run_playground,
)


def example(budget: int = 1000, **kw: object) -> object:
    return playground_body(
        EXAMPLE_QUESTION, DEFAULT_SYSTEM_PROMPT, list(EXAMPLE_ROWS), budget, **kw
    )


def test_playground_body_from_table_rows() -> None:
    rows = [*EXAMPLE_ROWS, {"source": "memory", "content": "   "},  # blank content: skipped
            {"source": "memory", "content": "Lives in Lyon.", "created_at": float("nan"),
             "compressible": None, "token_count": 1, "tokens": 1}]  # fmt: skip
    body = playground_body("Where?", "Be brief.", rows, 800, output_reserve=40)
    items = {it.id: it for it in body.items}
    assert set(items) == {"sys", "q", "hist-1", "mem-1", "doc-1", "doc-2", "tool-1", "memory-7"}
    assert items["sys"].priority.value == "pinned" and items["q"].priority.value == "pinned"
    assert items["q"].source.value == "user_turn" and items["q"].created_at == 3  # newest turn
    assert items["hist-1"].metadata == {"role": "user"}
    assert items["tool-1"].metadata == {"tool_name": "order_lookup"}
    assert items["doc-1"].compressible and items["doc-1"].compression_modes
    assert not items["memory-7"].compressible and items["memory-7"].created_at == 0
    assert body.budget == 800 and body.output_reserve == 40


def test_playground_ignores_table_token_counts_the_server_counts() -> None:
    rows = [{**EXAMPLE_ROWS[2], "token_count": 1}]  # a lying count is not even read
    ins = run_playground(playground_body("Capital?", "", rows, 500), "adaptive", TOK, SCORER)
    doc = next(d for d in ins.included if d["id"] == "doc-1")
    assert doc["original_tokens"] > 1


@pytest.mark.parametrize("method", METHODS)
def test_playground_runs_the_service_path(method: str) -> None:
    from fastapi.testclient import TestClient

    from service.api import create_app

    body = example(budget=260)
    ins = run_playground(body, method, TOK, SCORER)
    r = ins.result
    assert r.used_tokens <= 260 and sum(ins.per_source.values()) == r.used_tokens
    ids = sorted([d["id"] for d in ins.included] + [d["id"] for d in ins.dropped])
    assert ids == sorted(it.id for it in body.items)
    assert r.prompt_text.endswith("<|im_start|>assistant\n") and EXAMPLE_QUESTION in r.prompt_text
    if method in ("adaptive", "static", "global"):  # the same request over HTTP: same prompt
        app = create_app(tokenizer=TOK, scorer_factory=lambda: SCORER)
        with TestClient(app) as client:
            out = client.post("/assemble", json=body.model_copy(update={"policy": method})
                              .model_dump(mode="json")).json()  # fmt: skip
        assert out["prompt"] == r.prompt_text and out["used"] == r.used_tokens


def test_playground_validation_errors() -> None:
    with pytest.raises(AssembleError) as e:
        run_playground(example(budget=40), "adaptive", TOK, SCORER)  # system prompt alone > 40
    assert error_parts(e.value)[0] == "pinned_items_do_not_fit"
    with pytest.raises(AssembleError) as e:
        run_playground(example(budget=40), "truncate_oldest", TOK, SCORER)
    assert error_parts(e.value)[0] == "pinned_items_do_not_fit"
    cases = [
        ("", list(EXAMPLE_ROWS), "question"),
        ("Q?", [{"source": "user_turn", "content": "x"}], "source must be"),
        ("Q?", [{"source": "web", "content": "x"}], "source must be"),
        ("Q?", [{"source": "memory", "content": "x", "created_at": "soon"}], "turn number"),
        ("Q?", [{"source": "memory", "content": "x", "created_at": 1.5}], "whole turn"),
        ("Q?", [{"id": "a", "source": "memory", "content": "x"},
                {"id": "a", "source": "memory", "content": "y"}], "used twice"),
        ("Q?", [{"id": "q", "source": "memory", "content": "x"}], "used twice"),
    ]  # fmt: skip
    for question, rows, words in cases:
        with pytest.raises(AssembleError) as e:
            playground_body(question, "sys", rows, 500)
        code, message = error_parts(e.value)
        assert code == "invalid_row" and words in message, (rows, message)
    with pytest.raises(AssembleError):
        playground_body("Q?", "", [], 0)  # budget must be > 0
    with pytest.raises(ValueError):
        run_playground(example(), "nope", TOK, SCORER)


def test_rows_from_session_round_trip() -> None:
    s = SESSIONS[0]
    system, question, rows = rows_from_session(s)
    assert question == s.request.query and "Safety rules" in system
    assert len(rows) == sum(it.priority.value == "scored" for it in s.request.items)
    body = playground_body(question, system, rows, 2000)
    ins = run_playground(body, "adaptive", TOK, SCORER)
    assert ins.result.used_tokens <= 2000
    hist = next(it for it in body.items if it.source.value == "history")
    assert hist.metadata["role"] in ("user", "assistant")


class FakeChat:
    name = "ollama:fake"

    def __init__(self, fail: bool = False, num_ctx: int = 10_240) -> None:
        self.real = OllamaChat("fake", num_ctx=num_ctx)
        self.num_ctx, self.fail, self.calls = num_ctx, fail, 0

    def payload(self, messages: list[ChatMessage], max_tokens: int) -> dict[str, object]:
        return self.real.payload(messages, max_tokens)

    def complete(self, messages: list[ChatMessage], max_tokens: int) -> Completion:
        self.calls += 1
        if self.fail:
            raise ConnectionError("refused")
        return Completion(" Paris ", 88, 2, llm_ms=1500.0)


def test_ask_model_sends_the_exact_prompt_and_caches(tmp_path: Path) -> None:
    r = run_playground(example(), "adaptive", TOK, SCORER).result
    # Ollama's raw-mode prompt is byte for byte the assembled prompt
    assert OllamaChat("x").payload(r.messages, r.reserved_output)["prompt"] == r.prompt_text
    chat = FakeChat()
    llm = CachedLLM(chat, tmp_path)
    low = ask_model(r, llm, free_ram=lambda: 0.4)
    assert isinstance(low, AskBlocked) and low.reason == "low_memory" and chat.calls == 0
    a = ask_model(r, llm, free_ram=lambda: 8.0)
    assert isinstance(a, Answer) and a.text == "Paris" and not a.cached
    assert a.prompt_tokens == 88 and a.used_tokens == r.used_tokens and a.model_seconds == 1.5
    b = ask_model(r, llm, free_ram=lambda: 0.1)  # cached: no memory check, no call
    assert isinstance(b, Answer) and b.cached and chat.calls == 1


def test_ask_model_never_raises(tmp_path: Path) -> None:
    r = run_playground(example(), "adaptive", TOK, SCORER).result
    down = ask_model(r, CachedLLM(FakeChat(fail=True), tmp_path), free_ram=lambda: None)
    assert isinstance(down, AskBlocked) and down.reason == "error" and "Ollama" in down.message
    small = ask_model(r, CachedLLM(FakeChat(num_ctx=50), tmp_path / "s"), free_ram=lambda: 8.0)
    assert isinstance(small, AskBlocked) and small.reason == "too_long"


# Playground: documents from files

from ui.inspect_core import (  # noqa: E402
    DocumentError,
    chunk_text,
    document_rows,
    read_document,
)

DOC = (
    "Paris is the capital of France. It sits on the Seine.\n\n"
    + " ".join(f"Sentence number {i} is about the river and its bridges." for i in range(40))
    + "\n\nThe Louvre is the most visited museum in the world.\r\n\r\nBananas are yellow."
)


@pytest.mark.parametrize("max_tokens", [10, 40, 200])
def test_chunks_fit_and_keep_every_word(max_tokens: int) -> None:
    chunks = chunk_text(DOC, TOK, max_tokens)
    assert all(TOK.count(c) <= max_tokens for c in chunks)
    # token windows may cut mid-word, so compare the characters, not the spacing
    assert "".join("".join(chunks).split()) == "".join(DOC.split())
    assert chunk_text(DOC, TOK, max_tokens) == chunks  # deterministic


def test_chunks_split_on_paragraphs_when_they_fit() -> None:
    assert chunk_text("One.\n\nTwo.", TOK, 2) == ["One.", "Two."]
    assert chunk_text("One.\n\nTwo.", TOK, 100) == ["One.\n\nTwo."]
    assert chunk_text(" \n\n ", TOK, 100) == []
    long_word = "x" * 300  # no sentence break: split into token windows
    assert all(TOK.count(c) <= 20 for c in chunk_text(long_word, TOK, 20))
    with pytest.raises(ValueError):
        chunk_text("a", TOK, 0)


def test_document_rows_are_retrieval_chunks_with_unique_ids() -> None:
    rows = document_rows("My Notes (v1).md", DOC, TOK, 40, created_at=3)
    assert len(rows) > 1
    assert [r["id"] for r in rows] == [f"my-notes-v1-{n}" for n in range(1, len(rows) + 1)]
    assert {(r["source"], r["created_at"], r["compressible"]) for r in rows} == {
        ("retrieval", 3, True)
    }
    again = document_rows("my notes v1.txt", "Hello.", TOK, 40, taken_ids=[r["id"] for r in rows])
    assert again[0]["id"] == "my-notes-v1-v2-1"


def test_read_document() -> None:
    assert read_document("a.TXT", "\ufeffhé".encode()) == "hé"
    assert read_document("a.md", b"# T\n\nbody") == "# T\n\nbody"
    with pytest.raises(DocumentError, match="unsupported"):
        read_document("a.docx", b"")
    try:
        import pypdf  # noqa: F401
    except ImportError:
        with pytest.raises(DocumentError, match="pypdf"):
            read_document("a.pdf", b"%PDF-1.4")
    else:
        with pytest.raises(DocumentError, match="cannot read"):
            read_document("a.pdf", b"not a pdf")


def test_uploaded_document_assembles_and_the_relevant_chunk_wins() -> None:
    rows = document_rows("guide.txt", DOC, TOK, 40)
    body = playground_body("Which museum is the most visited?", DEFAULT_SYSTEM_PROMPT, rows,
                           300, "adaptive", "edges", 32)  # fmt: skip
    ins = run_playground(body, "adaptive", TOK, SCORER)
    kept = {d["id"] for d in ins.included}
    louvre = next(r["id"] for r in rows if "Louvre" in r["content"])
    assert louvre in kept
    assert ins.dropped  # the budget is far below the document, so most chunks are dropped


# Playground: auto system prompt

from ui.inspect_core import auto_system_prompt, doc_stem, document_title  # noqa: E402


def test_document_title() -> None:
    assert document_title("x.pdf", "\n  Bus Speeds: Summary Page 1\nmore") == "Bus Speeds: Summary"
    assert document_title("My_Report_2024.pdf", "  \n ") == "My Report 2024"
    assert len(document_title("x.txt", "a" * 200)) == 80
    assert doc_stem("dashboard-summary-12") == "dashboard-summary"
    assert doc_stem("doc-1") == "doc"


def test_auto_system_prompt_follows_documents_context_and_question() -> None:
    doc = document_rows("Dashboard_Summary.pdf", DOC, TOK, 40)
    titles = {doc_stem(doc[0]["id"]): "Bus Dashboard"}
    only_doc = auto_system_prompt(doc, "What is the CI threshold?", titles)
    assert only_doc.startswith('You answer questions about the document "Bus Dashboard".')
    assert "excerpts from that document;" in only_doc
    assert "memory" not in only_doc and "tool outputs" not in only_doc
    assert "one or two sentences" in only_doc

    mixed = auto_system_prompt(list(EXAMPLE_ROWS) + doc, "How is CI calculated?", titles)
    assert ("excerpts from that document, retrieved documents, earlier conversation turns, "
            "stored notes about the user and tool outputs") in mixed  # fmt: skip
    assert "at most three sentences" in mixed and "earlier turns are background" in mixed

    blank = [dict(r, content="") for r in EXAMPLE_ROWS]
    assert "The context contains" not in auto_system_prompt(blank, "Hi", titles)
    two = auto_system_prompt(doc + document_rows("b.txt", "Other.", TOK, 40), "x",
                             {**titles, "b": "B"})  # fmt: skip
    assert 'these documents: "Bus Dashboard"; "B".' in two
    assert auto_system_prompt(doc, "x", titles) == auto_system_prompt(doc, "x", titles)


def test_auto_system_prompt_assembles() -> None:
    doc = document_rows("guide.txt", DOC, TOK, 40)
    q = "Which museum is the most visited?"
    system = auto_system_prompt(doc, q, {"guide": "Guide"})
    ins = run_playground(playground_body(q, system, doc, 400, "adaptive", "edges", 32),
                         "adaptive", TOK, SCORER)  # fmt: skip
    assert ins.result.prompt_text.startswith(f"<|im_start|>system\n{system}")


# Research inspector: plain-language summaries

from ui.inspect_core import METHOD_HELP, METHOD_NAMES, evidence_counts, verdict  # noqa: E402


@pytest.mark.parametrize("method", METHODS)
def test_evidence_counts_match_the_recall_metrics(method: str) -> None:
    for budget in (600, 1000, 8000):
        ins = inspect_session(SESSIONS[0], budget, method, TOK, SCORER)
        kept, total = evidence_counts(ins)
        g = SESSIONS[0].gold
        assert total == len(set(g.gold_doc_ids) | set(g.relevant_memory_ids))
        level, text = verdict(ins)
        assert level == ("success" if kept == total else "error" if kept == 0 else "warning")
        assert (f"{kept} of {total}" in text) or level != "warning"
    assert method in METHOD_NAMES and method in METHOD_HELP


# Ask your documents: the steps of one "Ask"

from ui.inspect_core import pipeline_steps  # noqa: E402


def test_pipeline_steps_describe_the_run_in_numbers() -> None:
    rows = document_rows("guide.txt", DOC, TOK, 40)
    body = playground_body("Which museum is the most visited?", "Be brief.", rows,
                           400, "adaptive", "edges", 32)  # fmt: skip
    ins = run_playground(body, "adaptive", TOK, SCORER)
    steps = pipeline_steps(ins, "keyword matching (BM25)", None, "m", "Not asked here.")
    assert [s.title for s in steps] == [
        "Collect the context",
        "Rank the pieces by relevance",
        "Fit the best pieces into the budget",
        "Ask the model",
    ]
    assert f"{len(rows)} document chunks" in steps[0].detail
    assert "keyword matching (BM25)" in steps[1].detail
    kept = sum(1 for d in ins.included if d["source"] == "retrieval")
    assert f"kept {kept} piece" in steps[2].detail
    assert f"left out {len(ins.dropped)}" in steps[2].detail
    assert f"The prompt is {ins.result.used_tokens:,} tokens" in steps[2].detail
    assert (steps[3].status, steps[3].detail) == ("skipped", "Not asked here.")

    ok = Answer("Louvre", 10, 10, 2, 1.4, None, False)
    assert pipeline_steps(ins, "x", ok, "m")[3].status == "done"
    blocked = AskBlocked("low_memory", "free memory: 1.0 GB")
    last = pipeline_steps(ins, "x", blocked, "m")[3]
    assert last.status == "failed" and "free memory" in last.detail

    base = run_playground(body, "truncate_oldest", TOK, SCORER)
    assert "No scoring" in pipeline_steps(base, "x", None, "m")[1].detail
