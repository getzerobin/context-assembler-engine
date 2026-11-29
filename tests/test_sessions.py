"""Session generator: determinism, structure, sampling, and the assembler/eval boundary.

Most tests use small synthetic HotpotQA-shaped examples, so they run without the raw download.
Tests against the real dev set are skipped when data/raw is missing.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from assembler.schema import Priority, Source
from assembler.tokenizer import Tokenizer, get_tokenizer
from eval.make_sessions import (
    RAW_PATH,
    RAW_SHA256,
    HotpotExample,
    Session,
    build_sessions,
    load_raw,
    load_sessions,
    sha256_file,
    stratified_sample,
    unusable_reason,
    write_sessions,
)

ROOT = Path(__file__).resolve().parents[1]


def _fake_example(i: int, qtype: str) -> HotpotExample:
    rng = random.Random(1000 + i)
    titles = [f"Entity {i}-{k} (topic)" for k in range(10)]
    context = tuple(
        (
            t,
            tuple(
                f"{'' if s == 0 else ' '}{t} fact {s} about thing {rng.randint(0, 99)}."
                for s in range(rng.randint(2, 5))
            ),
        )
        for t in titles
    )
    gold = rng.sample(titles, 2)
    return HotpotExample(
        id=f"q{i:03d}",
        question=f"Which of {gold[0]} and {gold[1]} came first?",
        answer="yes",
        type=qtype,
        level="hard",
        supporting_facts=((gold[0], 0), (gold[1], 1)),
        context=context,
    )


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return get_tokenizer("o200k_base")


@pytest.fixture(scope="module")
def examples() -> list[HotpotExample]:
    return [_fake_example(i, "bridge" if i % 4 else "comparison") for i in range(40)]


def _sessions(
    examples: list[HotpotExample], tok: Tokenizer, seed: int, n: int = 12
) -> list[Session]:
    ids = stratified_sample(examples, n, seed)
    return build_sessions(examples, ids, seed, tok)


def _jsonl_hash(sessions: list[Session], path: Path) -> str:
    digest = write_sessions(sessions, path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


# determinism


def test_same_seed_byte_identical(examples, tok, tmp_path: Path) -> None:
    a = _jsonl_hash(_sessions(examples, tok, 42), tmp_path / "a.jsonl")
    b = _jsonl_hash(_sessions(examples, tok, 42), tmp_path / "b.jsonl")
    assert a == b


def test_different_seed_differs(examples, tok, tmp_path: Path) -> None:
    a = _jsonl_hash(_sessions(examples, tok, 42), tmp_path / "a.jsonl")
    b = _jsonl_hash(_sessions(examples, tok, 43), tmp_path / "b.jsonl")
    assert a != b


def test_session_depends_only_on_its_index(examples, tok) -> None:
    """Session i uses Random(seed + i), so a longer sample leaves earlier sessions unchanged."""
    ids = stratified_sample(examples, 12, 42)
    short = build_sessions(examples, ids[:5], 42, tok)
    full = build_sessions(examples, ids, 42, tok)
    assert [s.model_dump() for s in short] == [s.model_dump() for s in full[:5]]


def test_roundtrip_load(examples, tok, tmp_path: Path) -> None:
    sessions = _sessions(examples, tok, 42)
    write_sessions(sessions, tmp_path / "s.jsonl")
    assert load_sessions(tmp_path / "s.jsonl", tok) == sessions


# structure


@pytest.fixture(scope="module")
def sessions(examples, tok) -> list[Session]:
    return _sessions(examples, tok, 42, n=30)


def test_exactly_two_gold_paragraphs(sessions) -> None:
    for s in sessions:
        docs = [i for i in s.request.items if i.source is Source.retrieval]
        assert len(docs) == 10
        gold = [d for d in docs if d.metadata["is_gold"]]
        assert len(gold) == 2
        assert sorted(d.id for d in gold) == s.gold.gold_doc_ids
        assert {d.metadata["title"] for d in gold} == set(s.gold.gold_titles)
        for d in gold:
            assert d.metadata["supporting_sentence_ids"]


def test_pinned_items_present(sessions) -> None:
    for s in sessions:
        pinned = {i.id: i for i in s.request.items if i.priority is Priority.pinned}
        assert set(pinned) == {"sys-prompt", "sys-safety", "user-turn"}
        assert pinned["user-turn"].content == s.request.query
        assert all(not i.compressible for i in pinned.values())
        assert 150 <= pinned["sys-prompt"].token_count <= 300
        assert pinned["sys-safety"].content.count("\n") == 3  # header + 3 rules


def test_source_shapes(sessions) -> None:
    for s in sessions:
        by = Counter(i.source for i in s.request.items)
        assert 10 <= by[Source.history] <= 40 and by[Source.history] % 2 == 0
        assert 5 <= by[Source.memory] <= 12
        assert 1 <= len(s.gold.relevant_memory_ids) <= 2
        assert 1 <= by[Source.tool] <= 3
        hist = [i for i in s.request.items if i.source is Source.history]
        assert [h.metadata["role"] for h in hist[:2]] == ["user", "assistant"]
        assert [h.created_at for h in hist] == sorted(
            h.created_at for h in hist
        )  # older is smaller
        for t in (i for i in s.request.items if i.source is Source.tool):
            json.loads(t.content)  # valid, pretty-printed JSON
            assert "\n  " in t.content


def test_entity_mention_is_early_and_occasional(sessions) -> None:
    with_mention = [s for s in sessions if s.gold.entity_mention_ids]
    assert 0 < len(with_mention) < len(sessions)
    for s in with_mention:
        n_hist = sum(1 for i in s.request.items if i.source is Source.history)
        first = int(s.gold.entity_mention_ids[0].split("-")[1])
        assert first < n_hist // 2  # an EARLIER turn


# sampling


def test_stratified_sample_proportional(examples) -> None:
    ids = stratified_sample(examples, 20, 7)
    by_id = {e.id: e for e in examples}
    counts = Counter(by_id[i].type for i in ids)
    assert counts == {"bridge": 15, "comparison": 5}  # 30/10 in the pool gives 15/5
    assert len(set(ids)) == 20
    assert stratified_sample(examples, 20, 7) == ids


def test_unusable_examples_filtered(examples) -> None:
    bad = HotpotExample(
        id="bad",
        question="?",
        answer="a",
        type="bridge",
        level="hard",
        supporting_facts=examples[0].supporting_facts,
        context=examples[0].context[:4],
    )
    assert unusable_reason(bad) == "context_not_10_paragraphs"
    assert "bad" not in stratified_sample([*examples, bad], 40, 0)


# boundary


def test_assembler_does_not_import_eval() -> None:
    offenders = []
    for path in (ROOT / "assembler").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            offenders += [
                f"{path.name}: {n}" for n in names if n.split(".")[0] in {"eval", "service", "ui"}
            ]
    assert offenders == []


# real data (skipped without the download)

needs_raw = pytest.mark.skipif(not RAW_PATH.exists(), reason="raw HotpotQA not downloaded")


@needs_raw
def test_raw_checksum() -> None:
    assert sha256_file(RAW_PATH) == RAW_SHA256


@needs_raw
def test_committed_sample_ids_reproduce() -> None:
    committed = json.loads((ROOT / "data" / "sample_ids.json").read_text("utf-8"))
    ids = stratified_sample(
        load_raw(RAW_PATH), committed["n"], committed["seed"], committed["allocation"]
    )
    assert ids == committed["ids"]


SESSIONS_PATH = ROOT / "data" / "sessions.jsonl"


@pytest.fixture(scope="module")
def real_sessions(tok: Tokenizer) -> list[Session]:
    if not RAW_PATH.exists():
        pytest.skip("raw HotpotQA not downloaded")
    committed = json.loads((ROOT / "data" / "sample_ids.json").read_text("utf-8"))
    return build_sessions(load_raw(RAW_PATH), committed["ids"], committed["seed"], tok)


def test_rerun_gives_identical_file_hash(real_sessions: list[Session], tmp_path: Path) -> None:
    """Regenerating from the committed ids reproduces data/sessions.jsonl byte for byte."""
    if not SESSIONS_PATH.exists():
        pytest.skip("run `make sessions` first")
    digest = write_sessions(real_sessions, tmp_path / "rerun.jsonl")
    assert digest == sha256_file(SESSIONS_PATH)


def test_mean_session_exceeds_largest_budget(real_sessions: list[Session]) -> None:
    """Budgets only bite if sessions are bigger than them: the mean must exceed 8k."""
    totals = [sum(i.token_count for i in s.request.items) for s in real_sessions]
    assert sum(totals) / len(totals) > 8000


# dev / test split (weights are tuned on DEV, final eval runs on TEST)


def test_dev_test_split_is_disjoint_stratified_and_deterministic() -> None:
    from eval.make_sessions import dev_test_split

    ids = [(f"q{i:03d}", "bridge" if i % 5 else "comparison") for i in range(600)]
    a = dev_test_split(ids, n_dev=100, seed=42)
    assert (a["n_dev"], a["n_test"]) == (100, 500)
    assert not set(a["dev"]) & set(a["test"])
    assert set(a["dev"]) | set(a["test"]) == {i for i, _ in ids}
    types = dict(ids)
    assert sum(types[i] == "comparison" for i in a["dev"]) == 20  # 20% of 600 -> 20 of 100
    assert dev_test_split(ids, n_dev=100, seed=42) == a
    assert dev_test_split(ids, n_dev=100, seed=7)["dev"] != a["dev"]


def test_committed_split_matches_sessions() -> None:
    from eval.make_sessions import load_splits

    path = Path("data/splits.json")
    if not path.exists():
        pytest.skip("data/splits.json not generated")
    split = load_splits(path)
    ids = json.loads(Path("data/sample_ids.json").read_text(encoding="utf-8"))["ids"]
    assert sorted(split["dev"] + split["test"]) == sorted(ids)
    assert (split["n_dev"], split["n_test"]) == (100, 500)


# follow-up slice


def test_follow_up_rewrite_uses_a_pronoun() -> None:
    from eval.make_sessions import follow_up_rewrite

    q = "Carlos Slim is the CEO of which company?"
    assert follow_up_rewrite(q, ["Carlos Slim"]) == (
        "Carlos Slim",
        "They are the CEO of which company?",
    )
    q = "What year did the Treaty of Lisbon enter into force?"
    assert follow_up_rewrite(q, ["Treaty of Lisbon"]) == (
        "Treaty of Lisbon", "What year did it enter into force?")  # fmt: skip
    assert follow_up_rewrite("Where was Ada Lovelace's father born?", ["Ada Lovelace"])[1] == (
        "Where was their father born?")  # fmt: skip
    assert follow_up_rewrite("Who wrote it?", ["Unrelated Title"]) is None


def test_follow_up_slice_on_real_data(tok: Tokenizer) -> None:
    if not SESSIONS_PATH.exists():
        pytest.skip("data/sessions.jsonl not generated")
    sessions = load_sessions(SESSIONS_PATH, tok)
    follow = [s for s in sessions if s.gold.session_type == "follow_up"]
    assert 0.12 <= len(follow) / len(sessions) <= 0.20  # about 15%
    for s in follow[:40]:
        g = s.gold
        assert g.type in ("bridge", "comparison")  # HotpotQA type kept for stratification
        assert g.original_question and g.follow_up_entity
        assert g.follow_up_entity.lower() not in s.request.query.lower()
        turns = {it.id: it for it in s.request.items}
        assert [turns[t].metadata["role"] for t in g.follow_up_turn_ids] == ["user", "assistant"]
        assert g.follow_up_entity in turns[g.follow_up_turn_ids[0]].content
        user_turn = turns["user-turn"]
        assert user_turn.content == s.request.query
        assert user_turn.created_at == turns[g.follow_up_turn_ids[1]].created_at + 1  # last
    standard = [s for s in sessions if s.gold.session_type == "standard"]
    assert all(s.gold.original_question is None and not s.gold.follow_up_turn_ids for s in standard)
