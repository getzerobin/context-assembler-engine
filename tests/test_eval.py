"""Evaluation harness: HotpotQA metrics, the LLM cache, and a dry run of run_eval."""

from __future__ import annotations

from pathlib import Path

import pytest

from assembler.assemble import assemble
from assembler.budget import get_policy
from assembler.scoring import BM25Scorer, UtilityScorer
from assembler.tokenizer import get_tokenizer
from eval.llm import CachedLLM, Completion, DryRunLLM
from eval.make_sessions import load_sessions
from eval.metrics import (
    cost_usd,
    exact_match,
    f1,
    memory_recall,
    normalize_answer,
    paragraph_recall,
    sentence_recall,
)
from eval.run_eval import METHODS, estimate_full_run, evaluate, make_methods, summarize

TOK = get_tokenizer("o200k_base")
SESSIONS = load_sessions(Path(__file__).parent / "fixtures" / "sessions5.jsonl", TOK)


def test_hotpot_normalisation_em_f1() -> None:
    assert normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert exact_match("the Beatles", "Beatles") == 1.0
    assert exact_match("Beatles band", "Beatles") == 0.0
    assert f1("Beatles band", "the Beatles") == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    assert f1("yes", "no") == 0.0 and f1("no", "no") == 1.0
    assert f1("yes it is", "yes") == 0.0  # yes/no only match exactly (official rule)
    assert f1("", "Paris") == 0.0


def test_context_metrics_on_a_real_assembly() -> None:
    s = SESSIONS[0]
    req = s.request.model_copy(update={"budget": 8000})
    r = assemble(req, TOK, trace_store=None)
    assert paragraph_recall(r, s.gold.gold_doc_ids) == 1.0
    assert sentence_recall(r, s.gold.supporting_sentences) == 1.0
    assert memory_recall(r, s.gold.relevant_memory_ids) == 1.0
    small = assemble(s.request.model_copy(update={"budget": 400}), TOK, trace_store=None)
    assert 0.0 <= sentence_recall(small, s.gold.supporting_sentences) <= 1.0
    assert paragraph_recall(small, s.gold.gold_doc_ids) < 1.0  # 400 tokens cannot hold both


def test_cost() -> None:
    assert cost_usd(1_000_000, 0, 0.15, 0.60) == pytest.approx(0.15)
    assert cost_usd(0, 1_000_000, 0.15, 0.60) == pytest.approx(0.60)


class _Echo:
    name = "echo"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, max_tokens):  # type: ignore[no-untyped-def]
        self.calls += 1
        return Completion(f"answer {max_tokens}", 10, 2)


def test_llm_cache(tmp_path: Path) -> None:
    from assembler.schema import ChatMessage

    inner = _Echo()
    llm = CachedLLM(inner, tmp_path)  # type: ignore[arg-type]
    msgs = [ChatMessage(role="user", content="q")]
    a = llm.complete(msgs, 16)
    b = CachedLLM(inner, tmp_path).complete(msgs, 16)  # a fresh process reads the cache
    assert a.text == b.text and b.cached and inner.calls == 1
    llm.complete(msgs, 32)  # max_tokens is part of the key
    assert inner.calls == 2
    dry = CachedLLM(DryRunLLM(), tmp_path)
    assert dry.complete(msgs, 16).text == "" and not (tmp_path / "dry").exists()


def test_dry_run_evaluate_and_summary() -> None:
    scorer = UtilityScorer(relevance=BM25Scorer())
    assemblers = make_methods(TOK, scorer, "edges", compress=True)
    llm = CachedLLM(DryRunLLM(), Path("unused"))
    rows = evaluate(SESSIONS[:2], [1000, 4000], list(METHODS), TOK, assemblers, llm, workers=2)
    assert len(rows) == 2 * 2 * len(METHODS)
    for r in rows:
        assert r["used_tokens"] <= r["budget"]
        assert 0 <= r["paragraph_recall"] <= 1 and r["prediction"] == ""
        assert "f1" not in r  # no answers in a dry run
    summary = summarize(rows, (0.15, 0.60))
    assert {(s["method"], s["budget"]) for s in summary} == {
        (m, b) for m in METHODS for b in (1000, 4000)
    }
    est = estimate_full_run(summary, 500, (0.15, 0.60), 64)
    assert est["llm_calls"] == 500 * len(summary)
    assert est["hyp_usd_if_hosted"] <= est["hyp_usd_ceiling_if_every_answer_hits_the_reserve"]
    assert "llm_hours_wall" not in est  # no LLM time measured in a dry run
    assert all("hyp_usd_per_1k_if_hosted" in r for r in summary)


# local LLM (Ollama) and the matching tokenizer


def test_ollama_sends_the_exact_counted_prompt_in_raw_mode() -> None:
    from eval.llm import OllamaChat

    seen: list[tuple[str, dict]] = []

    def fake_post(url: str, body: dict, timeout: float) -> dict:
        seen.append((url, body))
        return {"response": " Paris", "prompt_eval_count": 123, "eval_count": 2}

    r = assemble(SESSIONS[0].request.model_copy(update={"budget": 2000}), TOK, trace_store=None)
    llm = OllamaChat("qwen2.5:3b-instruct", num_ctx=4096, host="localhost:1", post=fake_post)
    out = llm.complete(r.messages, r.reserved_output)
    url, body = seen[0]
    assert url == "http://localhost:1/api/generate"
    assert body["raw"] is True and body["prompt"] == r.prompt_text  # byte-identical
    opts = body["options"]
    assert opts["temperature"] == 0 and opts["num_ctx"] == 4096
    assert opts["num_predict"] == r.reserved_output and "<|im_end|>" in opts["stop"]
    assert (out.text, out.prompt_tokens, out.output_tokens) == (" Paris", 123, 2)
    assert out.llm_ms is not None


def test_eval_refuses_a_prompt_ollama_would_truncate() -> None:
    from eval.llm import OllamaChat

    def fake_post(url: str, body: dict, timeout: float) -> dict:
        return {"response": "x", "prompt_eval_count": 1, "eval_count": 1}

    scorer = UtilityScorer(relevance=BM25Scorer())
    assemblers = make_methods(TOK, scorer, "edges", compress=False)
    tiny = CachedLLM(OllamaChat("m", num_ctx=500, post=fake_post), Path("unused"))
    with pytest.raises(RuntimeError, match="num_ctx"):
        evaluate(SESSIONS[:1], [1000], ["static"], TOK, assemblers, tiny, workers=1)
    # with model_window = num_ctx the assembler itself keeps prompt + reserve inside it
    ok = CachedLLM(OllamaChat("m", num_ctx=1500, post=fake_post), Path("unused"))
    rows = evaluate(SESSIONS[:1], [4000], ["static"], TOK, assemblers, ok, 1, model_window=1500)
    assert rows[0]["used_tokens"] + rows[0]["reserved_output"] <= 1500


def test_stratified_subsample_is_seeded_and_keeps_shares() -> None:
    from eval.run_eval import stratified_subsample

    ids = [f"q{i}" for i in range(100)]
    key = {i: ("a" if n % 5 else "b") for n, i in enumerate(ids)}.__getitem__  # 80 a / 20 b
    a = stratified_subsample(ids, 30, key, seed=42)
    assert a == stratified_subsample(ids, 30, key, seed=42)
    assert len(a) == 30 and sum(key(i) == "b" for i in a) == 6
    assert a == [i for i in ids if i in set(a)]  # split order kept
    assert stratified_subsample(ids, 200, key, seed=1) == ids


def test_assembler_render_equals_qwen_chat_template() -> None:
    """Budgets are exact for the local model: the assembler's ChatML render is the string
    Qwen2.5's own chat template produces, and the assembler counts it with Qwen's tokenizer
    (special markers as single tokens)."""
    transformers = pytest.importorskip("transformers")
    try:
        hf = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    except Exception as exc:  # offline and not cached
        pytest.skip(f"Qwen tokenizer unavailable: {exc}")
    qtok = get_tokenizer("hf:Qwen/Qwen2.5-3B-Instruct")
    sessions = load_sessions(Path(__file__).parent / "fixtures" / "sessions5.jsonl", qtok)
    r = assemble(sessions[1].request.model_copy(update={"budget": 2000}), qtok, trace_store=None)
    msgs = [{"role": m.role, "content": m.content} for m in r.messages]
    ref = hf.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert r.prompt_text == ref
    assert r.used_tokens == len(hf.encode(ref, add_special_tokens=False)) <= 2000


def test_oracle_and_no_context_anchors() -> None:
    from assembler.schema import Priority

    scorer = UtilityScorer(relevance=BM25Scorer())
    assemblers = make_methods(TOK, scorer, "edges", compress=False)
    llm = CachedLLM(DryRunLLM(), Path("unused"))
    methods = ["static", "oracle", "no_context"]
    rows = evaluate(
        SESSIONS[:3], [1000, 4000], methods, TOK, assemblers, llm, 1, anchor_budgets=[4000]
    )
    assert {(r["method"], r["budget"]) for r in rows} == {
        ("static", 1000), ("static", 4000), ("oracle", 4000), ("no_context", 4000)
    }  # fmt: skip
    for r in rows:
        if r["method"] == "oracle":
            assert r["paragraph_recall"] == 1.0 and r["memory_recall"] <= 1.0
        if r["method"] == "no_context":
            assert r["paragraph_recall"] == 0.0 and r.get("tok_retrieval", 0) == 0
    pinned = sum(it.priority is Priority.pinned for it in SESSIONS[0].request.items)
    assert pinned >= 2


# long-run controls: budget order, checkpoint, deadline, failure stop, timeout logging


def _ollama(post):  # type: ignore[no-untyped-def]
    from eval.llm import OllamaChat

    return CachedLLM(OllamaChat("m", num_ctx=10_240, post=post), Path("unused-cache"))


def test_llm_calls_go_budget_by_budget_and_checkpoint(tmp_path: Path) -> None:
    import csv
    from datetime import datetime, timedelta

    seen: list[int] = []

    def post(url: str, body: dict, timeout: float) -> dict:
        seen.append(len(body["prompt"]))
        return {"response": "x", "prompt_eval_count": 1, "eval_count": 1}

    scorer = UtilityScorer(relevance=BM25Scorer())
    assemblers = make_methods(TOK, scorer, "edges", compress=False)
    ck, status = tmp_path / "rows.csv", {}
    llm = _ollama(post)
    llm.dir = tmp_path / "cache"  # isolated cache
    rows = evaluate(SESSIONS[:2], [1000, 4000], ["static", "truncate_oldest"], TOK, assemblers,
                    llm, 1, log_every=1, checkpoint=ck, status=status)  # fmt: skip
    assert status["stopped"] == "complete" and status["calls_done"] == 8 == len(rows)
    assert max(seen[:4]) < min(seen[4:])  # 1k prompts are all shorter than the 4k ones
    with ck.open(encoding="utf-8") as f:
        assert sum(1 for r in csv.DictReader(f) if r["f1"] != "") == 8
    # deadline already passed and 1k unfinished: nothing is asked
    status2: dict = {}
    llm2 = _ollama(post)
    llm2.dir = tmp_path / "cache2"
    evaluate(SESSIONS[:1], [1000], ["static"], TOK, assemblers, llm2, 1,
             stop_at=datetime.now() - timedelta(minutes=1), deadline_budgets=[1000],
             status=status2)  # fmt: skip
    assert status2["stopped"] == "deadline" and status2["calls_done"] == 0


def test_consecutive_failures_stop_the_run_and_timeouts_are_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import eval.llm as llm_mod

    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    calls: list[int] = []

    def post(url: str, body: dict, timeout: float) -> dict:
        calls.append(1)
        assert timeout == 180.0
        raise TimeoutError("timed out")

    scorer = UtilityScorer(relevance=BM25Scorer())
    assemblers = make_methods(TOK, scorer, "edges", compress=False)
    status: dict = {}
    llm = _ollama(post)
    llm.dir = tmp_path / "cache"
    rows = evaluate(SESSIONS[:3], [1000, 2000], ["static"], TOK, assemblers, llm, 1,
                    status=status)  # fmt: skip
    assert status["stopped"] == "failures" and status["failed"] == 3
    assert len(calls) == 3 * 3  # 3 calls x (1 attempt + 2 retries), then the run stops
    assert not any("f1" in r for r in rows) and not (tmp_path / "cache").exists()
    out = capsys.readouterr().out
    first = SESSIONS[0].gold.hotpot_id
    assert f"[timeout] {first} budget=1000 method=static attempt 1/3" in out
    assert "[abort] 3 consecutive failed calls" in out


def test_low_free_ram_stops_cleanly_after_three_calls(tmp_path: Path) -> None:
    calls: list[int] = []

    def post(url: str, body: dict, timeout: float) -> dict:
        calls.append(1)
        return {"response": "x", "prompt_eval_count": 1, "eval_count": 1}

    readings = iter([0.5, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5])  # one recovery resets the count
    scorer = UtilityScorer(relevance=BM25Scorer())
    assemblers = make_methods(TOK, scorer, "edges", compress=False)
    status: dict = {}
    llm = _ollama(post)
    llm.dir = tmp_path / "cache"
    rows = evaluate(SESSIONS[:3], [1000, 2000, 4000], ["static"], TOK, assemblers, llm, 1,
                    min_free_gb=1.0, free_ram=lambda: next(readings), status=status)  # fmt: skip
    assert status["stopped"] == "low_ram" and status["calls_done"] == 5 == len(calls)
    assert sum("f1" in r for r in rows) == 5  # every finished call is recorded and cached
    assert len(list((tmp_path / "cache").glob("*.json"))) == 5
    # no guard: the same readings never stop the run
    status2: dict = {}
    llm2 = _ollama(post)
    llm2.dir = tmp_path / "cache2"
    evaluate(SESSIONS[:3], [1000], ["static"], TOK, assemblers, llm2, 1,
             free_ram=lambda: 0.1, status=status2)  # fmt: skip
    assert status2["stopped"] == "complete"


def test_summary_cache_key_includes_the_model(tmp_path: Path) -> None:
    from assembler.compress import SummarizeCompressor
    from eval.llm import summarizer_fn

    class Named:
        def __init__(self, name: str, text: str) -> None:
            self.name, self.text = name, text

        def complete(self, messages, max_tokens):  # type: ignore[no-untyped-def]
            from eval.llm import Completion

            return Completion(self.text, None, 0)

    turns = [it for it in SESSIONS[0].request.items if it.source.value == "history"][:3]
    dry = SummarizeCompressor(summarizer_fn(Named("dry", "")), tmp_path)
    real = SummarizeCompressor(summarizer_fn(Named("ollama:m", "They discussed X.")), tmp_path)
    assert dry.model_id != real.model_id
    dry.summarize_turns(turns, 60, TOK)
    out = real.summarize_turns(turns, 60, TOK)  # same dir, same prompt: must not reuse ""
    assert "They discussed X." in out.content and real.llm_calls == 1


def test_gold_placement_moves_only_the_gold_inside_the_evidence_block() -> None:
    from assembler.order import EdgesOrdering
    from eval.ablations import GoldPlacement, evidence_positions

    scorer = UtilityScorer(relevance=BM25Scorer())
    s = SESSIONS[0]
    req = s.request.model_copy(update={"budget": 4000})
    gold = s.gold.gold_doc_ids

    def run(ordering):  # type: ignore[no-untyped-def]
        return assemble(req, TOK, get_policy("adaptive"), scorer=scorer, ordering=ordering,
                        trace_store=None)  # fmt: skip

    base = run(EdgesOrdering())
    kept = {d.item_id for d in base.decisions if d.action.value != "dropped"}
    n, _ = evidence_positions(base, gold)
    assert all(g in kept for g in gold) and n >= 4
    for where, expect in (("start", [0, 1]), ("middle", [(n - 2) // 2, (n - 2) // 2 + 1]),
                          ("end", [n - 2, n - 1])):  # fmt: skip
        r = run(GoldPlacement(where, gold))
        assert evidence_positions(r, gold) == (n, expect)
        assert {d.item_id for d in r.decisions if d.action.value != "dropped"} == kept
        last = max((d for d in r.decisions if d.position is not None), key=lambda d: d.position)
        assert last.source.value == "user_turn"  # the question is still last


def test_preventive_reset_every_n_new_calls_between_calls(tmp_path: Path) -> None:
    events: list[str] = []

    def post(url: str, body: dict, timeout: float) -> dict:
        events.append("call")
        return {"response": "x", "prompt_eval_count": 1, "eval_count": 1}

    scorer = UtilityScorer(relevance=BM25Scorer())
    assemblers = make_methods(TOK, scorer, "edges", compress=False)
    llm = _ollama(post)
    llm.dir = tmp_path / "cache"
    llm.llm.reset = lambda reason: events.append("reset")  # type: ignore[attr-defined]
    status: dict = {}
    evaluate(SESSIONS[:5], [1000], ["static"], TOK, assemblers, llm, 1, reset_every=2,
             status=status)  # fmt: skip
    assert status["stopped"] == "complete"
    # after the 2nd and 4th new call, never after the last one
    assert events == ["call", "call", "reset", "call", "call", "reset", "call"]
    # a resumed run: all cache hits, so no reset
    events.clear()
    evaluate(SESSIONS[:5], [1000], ["static"], TOK, assemblers, llm, 1, reset_every=2)
    assert events == []


def test_reset_ollama_logs_free_ram_before_and_after(capsys: pytest.CaptureFixture[str]) -> None:
    from eval.llm import reset_ollama

    cmds: list[list[str]] = []
    states = iter([{"qwen2.5:3b-instruct"}, set()])  # still loaded, then gone
    ram = iter([1.4, 7.2])
    reset_ollama("qwen2.5:3b-instruct", "after the ordering phase",
                 run=lambda cmd, **kw: cmds.append(cmd), loaded=lambda host: next(states),
                 free_ram=lambda: next(ram), sleep=lambda s: None)  # fmt: skip
    assert cmds[0][1:] == ["stop", "qwen2.5:3b-instruct"]
    out = capsys.readouterr().out
    assert "[reset] after the ordering phase: ollama stop qwen2.5:3b-instruct; " in out
    assert "free RAM 1.40 GB -> 7.20 GB" in out

    def boom(cmd, **kw):  # type: ignore[no-untyped-def]
        raise FileNotFoundError("ollama")

    reset_ollama("m", "x", run=boom, loaded=lambda h: set(), free_ram=lambda: 2.0,
                 sleep=lambda s: None)  # fmt: skip
    assert "FAILED" in capsys.readouterr().out  # logged, the run continues


def test_low_ram_resets_first_and_stops_only_if_ram_stays_low(tmp_path: Path) -> None:
    events: list[str] = []

    def post(url: str, body: dict, timeout: float) -> dict:
        events.append("call")
        return {"response": "x", "prompt_eval_count": 1, "eval_count": 1}

    scorer = UtilityScorer(relevance=BM25Scorer())
    assemblers = make_methods(TOK, scorer, "edges", compress=False)
    llm = _ollama(post)
    llm.dir = tmp_path / "cache"
    llm.llm.reset = lambda reason: events.append("reset")  # type: ignore[attr-defined]
    # low -> reset; recovers; low again -> fresh reset; then stays low 3x -> stop
    readings = iter([0.5, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    status: dict = {}
    evaluate(SESSIONS[:3], [1000, 2000, 4000], ["static"], TOK, assemblers, llm, 1,
             min_free_gb=1.0, reset_on_low_ram=True, free_ram=lambda: next(readings),
             status=status)  # fmt: skip
    assert status["stopped"] == "low_ram"
    assert events == ["call", "reset", "call", "call", "reset", "call", "call", "call"]


def test_guarded_summarizer_resets_then_stops_and_keeps_the_cache_key() -> None:
    from eval.ablations import LowRamStop, guarded_summarizer
    from eval.llm import summarizer_fn

    events: list[str] = []

    class Fake:
        name = "ollama:m"

        def complete(self, messages, max_tokens):  # type: ignore[no-untyped-def]
            events.append("call")
            return Completion("summary", None, 0)

        def reset(self, reason: str) -> bool:
            events.append("reset")
            return True

    llm = Fake()
    readings = iter([0.5, 0.5, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5])
    fn = guarded_summarizer(llm, 1.0, free_ram=lambda: next(readings))  # type: ignore[arg-type]
    assert fn.name == summarizer_fn(llm).name  # type: ignore[attr-defined, arg-type]
    fn("a")  # low -> reset -> still low (1st low after reset): call goes ahead
    fn("b")  # recovered: re-armed
    fn("c")  # low -> reset -> still low: low=1
    fn("d")  # low=2
    with pytest.raises(LowRamStop):
        fn("e")  # low=3: stop before calling
    assert events == ["reset", "call", "call", "reset", "call", "call"]


def test_report_merge_replaces_main_rows_at_the_extra_budgets() -> None:
    from eval.report import merge_f1

    main = [
        {"hotpot_id": "a", "method": "static", "budget": 1000, "f1": "0.5"},
        {"hotpot_id": "a", "method": "static", "budget": 8000, "f1": "0.1"},  # stale partial
    ]
    extra = [{"hotpot_id": "b", "method": "static", "budget": 8000, "f1": "0.9"}]
    merged = merge_f1(main, [extra])
    assert sorted((r["hotpot_id"], r["budget"]) for r in merged) == [("a", 1000), ("b", 8000)]
