"""Tokenizer: counts match tiktoken, truncate never exceeds max, cache and registry work."""

import ast
from pathlib import Path

import pytest
import tiktoken
from hypothesis import given, settings
from hypothesis import strategies as st

from assembler.tokenizer import (
    HFTokenizer,
    TiktokenTokenizer,
    Tokenizer,
    get_tokenizer,
    register_tokenizer,
)

SAMPLES = [
    "",
    "Hello, world!",
    "The Oberoi family is part of a hotel company headquartered in Delhi.",
    "Unicode: héllo wörld — naïve café, 日本語のテキスト, emoji 👋🏽🚀",
    '{"results": [{"title": "Scott Derrickson", "score": 0.93}]}',
    "special-looking text <|endoftext|> must not raise",
    "    lots   of\n\n\twhitespace   ",
]


@pytest.fixture(scope="module", params=["o200k_base", "cl100k_base"])
def tok(request: pytest.FixtureRequest) -> TiktokenTokenizer:
    return TiktokenTokenizer(request.param)


@pytest.mark.parametrize("text", SAMPLES)
def test_counts_match_tiktoken_directly(tok: TiktokenTokenizer, text: str) -> None:
    enc = tiktoken.get_encoding(tok.name.removeprefix("tiktoken:"))
    assert tok.count(text) == len(enc.encode_ordinary(text))
    assert tok.encode(text) == enc.encode_ordinary(text)


def test_implements_protocol(tok: TiktokenTokenizer) -> None:
    assert isinstance(tok, Tokenizer)


def test_model_name_resolves_to_encoding() -> None:
    assert TiktokenTokenizer("gpt-4o-mini").name == "tiktoken:o200k_base"


@settings(max_examples=300, deadline=None)
@given(
    text=st.text(max_size=400),
    max_tokens=st.integers(min_value=-2, max_value=120),
    keep=st.sampled_from(["head", "tail"]),
)
def test_truncate_never_exceeds_max(text: str, max_tokens: int, keep: str) -> None:
    tok = get_tokenizer("o200k_base")
    out = tok.truncate(text, max_tokens, keep=keep)  # type: ignore[arg-type]
    assert tok.count(out) <= max(max_tokens, 0)


def test_truncate_noop_when_fits() -> None:
    tok = get_tokenizer("o200k_base")
    text = SAMPLES[2]
    assert tok.truncate(text, tok.count(text)) == text


def test_truncate_keeps_head_or_tail() -> None:
    tok = get_tokenizer("o200k_base")
    text = " ".join(f"word{i}" for i in range(200))
    head = tok.truncate(text, 10, keep="head")
    tail = tok.truncate(text, 10, keep="tail")
    assert text.startswith(head) and head
    assert text.endswith(tail) and tail


def test_count_is_cached() -> None:
    tok = TiktokenTokenizer("o200k_base")
    text = "cache me " * 50
    tok.count(text)
    misses = tok.cache_misses
    for _ in range(5):
        tok.count(text)
    assert tok.cache_misses == misses
    assert tok.cache_hits >= 5


def test_cache_is_bounded() -> None:
    tok = TiktokenTokenizer("o200k_base", cache_size=8)
    for i in range(50):
        tok.count(f"text {i}")
    assert len(tok._cache) == 8


def test_registry_returns_shared_instance() -> None:
    assert get_tokenizer("o200k_base") is get_tokenizer("o200k_base")
    assert get_tokenizer("tiktoken:cl100k_base").name == "tiktoken:cl100k_base"


def test_registry_unknown_name() -> None:
    with pytest.raises(ValueError):
        get_tokenizer("definitely-not-a-tokenizer")


def test_registry_custom_factory() -> None:
    register_tokenizer("my-tok", lambda: TiktokenTokenizer("cl100k_base"))
    assert get_tokenizer("my-tok").name == "tiktoken:cl100k_base"


class _FakeHF:
    """Stands in for a transformers tokenizer, so this test needs no download."""

    def __init__(self) -> None:
        self._enc = tiktoken.get_encoding("cl100k_base")

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._enc.decode(ids)


def test_hf_tokenizer_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[str] = []

    def fake_load(self: HFTokenizer) -> _FakeHF:
        loads.append(self.model_id)
        return _FakeHF()

    monkeypatch.setattr(HFTokenizer, "_load", fake_load)
    tok = get_tokenizer("hf:some/model")
    assert isinstance(tok, HFTokenizer) and tok.name == "hf:some/model"
    assert loads == []  # nothing loaded at construction
    assert tok.count("hello world") == 2
    assert tok.truncate("one two three four", 2) == "one two"
    assert loads == ["some/model"]


def test_no_char_based_estimates_in_assembler() -> None:
    """Token counts must never come from len(text)/4-style heuristics. This checks code only
    (via the AST), so docstrings that explain the ban do not trip it."""

    def is_len_div(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div | ast.FloorDiv)
            and isinstance(node.left, ast.Call)
            and isinstance(node.left.func, ast.Name)
            and node.left.func.id == "len"
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, int | float)
        )

    root = Path(__file__).resolve().parents[1] / "assembler"
    offenders = [
        f"{p.name}:{n.lineno}"
        for p in root.rglob("*.py")
        for n in ast.walk(ast.parse(p.read_text("utf-8")))
        if is_len_div(n)
    ]
    assert offenders == []
