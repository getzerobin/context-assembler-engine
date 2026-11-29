"""Pluggable tokenizer interface and concrete tokenizer implementations.

Why character-based estimates (``len(text) / 4``) are NOT allowed anywhere in this codebase
-------------------------------------------------------------------------------------------
The assembler's core guarantee is that ``prompt_tokens + reserved_output <= model_window``.
A chars/4 heuristic breaks that guarantee:

* Its error is routinely 20% or more. It drifts with language (non-English text, CJK, emoji),
  with code, JSON, numbers, URLs and whitespace, and with the model family (cl100k vs o200k
  vs SentencePiece vocabularies count the same text differently).
* The error is not one-sided. An *under*-estimate means the packed prompt overflows the window
  and the provider rejects or silently truncates the request. That is the failure this
  component exists to prevent. Overflow in production is worse than being slightly conservative.
* Any safety margin added to cover the error wastes budget on every request, and it still has
  no hard bound.

So every token count comes from the actual tokenizer of the target model, through the
:class:`Tokenizer` protocol below. Counts are cached because packing loops ask for them often.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

import tiktoken

KeepSide = Literal["head", "tail"]

DEFAULT_COUNT_CACHE_SIZE = 65_536


@runtime_checkable
class Tokenizer(Protocol):
    """Interface every tokenizer must satisfy. Token counts are only ever obtained via this."""

    name: str

    def count(self, text: str) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    def truncate(self, text: str, max_tokens: int, keep: KeepSide = "head") -> str: ...


class _BaseTokenizer:
    """Shared behaviour: an LRU-cached ``count`` and a verified ``truncate``.

    Subclasses implement ``_encode`` and ``_decode`` only.
    """

    name: str

    def __init__(self, cache_size: int = DEFAULT_COUNT_CACHE_SIZE) -> None:
        self._cache_size = cache_size
        self._cache: OrderedDict[bytes, int] = OrderedDict()
        self._lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    # subclass hooks
    def _encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def _decode(self, ids: Sequence[int]) -> str:
        raise NotImplementedError

    # public API
    def encode(self, text: str) -> list[int]:
        return self._encode(text)

    def decode(self, ids: Sequence[int]) -> str:
        return self._decode(ids)

    @staticmethod
    def _key(text: str) -> bytes:
        # The cache key is a 128-bit digest, not the text itself. This keeps the cache's memory
        # bounded for long documents, and unlike the built-in hash() it is stable across
        # processes, with a negligible chance of collision.
        return hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()

    def count(self, text: str) -> int:
        if not text:
            return 0
        key = self._key(text)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.cache_hits += 1
                return cached
        n = len(self._encode(text))
        with self._lock:
            self.cache_misses += 1
            self._cache[key] = n
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return n

    def cache_clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self.cache_hits = self.cache_misses = 0

    def truncate(self, text: str, max_tokens: int, keep: KeepSide = "head") -> str:
        """Return a prefix (``keep="head"``) or suffix (``keep="tail"``) of ``text`` whose
        token count is ``<= max_tokens``.

        Decoding a slice of ids and then re-encoding it does not always give the same number
        of tokens. A token sequence cut at the boundary can merge differently, or decode to a
        U+FFFD replacement char. So the result is re-counted, and ids are dropped one at a
        time until it really fits.
        """
        if max_tokens <= 0 or not text:
            return ""
        if self.count(text) <= max_tokens:
            return text
        ids = self._encode(text)
        n = min(max_tokens, len(ids))
        while n > 0:
            piece = ids[:n] if keep == "head" else ids[len(ids) - n :]
            out = self._decode(piece)
            if self.count(out) <= max_tokens:
                return out
            n -= 1
        return ""


class TiktokenTokenizer(_BaseTokenizer):
    """OpenAI ``tiktoken`` BPE. Accepts an encoding name (``o200k_base``) or a model name
    (``gpt-4o-mini``).

    Uses ``encode_ordinary``, so special-token strings inside user content (for example
    ``<|endoftext|>``) are counted as ordinary text instead of raising an error.
    """

    def __init__(self, encoding_or_model: str, cache_size: int = DEFAULT_COUNT_CACHE_SIZE) -> None:
        super().__init__(cache_size)
        try:
            enc = tiktoken.get_encoding(encoding_or_model)
        except ValueError:
            enc = tiktoken.encoding_for_model(encoding_or_model)  # raises KeyError if unknown
        self._enc = enc
        self.name = f"tiktoken:{enc.name}"

    def _encode(self, text: str) -> list[int]:
        return self._enc.encode_ordinary(text)

    def _decode(self, ids: Sequence[int]) -> str:
        return self._enc.decode(list(ids))


class HFTokenizer(_BaseTokenizer):
    """Hugging Face tokenizer, for open-weight models. ``transformers`` is imported lazily,
    and the model is loaded on first use. Install it with the ``hf`` extra.
    """

    def __init__(self, model_id: str, cache_size: int = DEFAULT_COUNT_CACHE_SIZE) -> None:
        super().__init__(cache_size)
        self.model_id = model_id
        self.name = f"hf:{model_id}"
        self._tok: Any | None = None

    def _load(self) -> Any:
        from transformers import AutoTokenizer  # lazy: heavy optional dependency

        return AutoTokenizer.from_pretrained(self.model_id)

    @property
    def backend(self) -> Any:
        if self._tok is None:
            self._tok = self._load()
        return self._tok

    def _encode(self, text: str) -> list[int]:
        return list(self.backend.encode(text, add_special_tokens=False))

    def _decode(self, ids: Sequence[int]) -> str:
        return str(self.backend.decode(list(ids), skip_special_tokens=False))


# registry

_FACTORIES: dict[str, Callable[[], Tokenizer]] = {}
_INSTANCES: dict[str, Tokenizer] = {}
_REGISTRY_LOCK = threading.Lock()


def register_tokenizer(name: str, factory: Callable[[], Tokenizer]) -> None:
    """Register a custom tokenizer under ``name``. This replaces any existing entry."""
    with _REGISTRY_LOCK:
        _FACTORIES[name] = factory
        _INSTANCES.pop(name, None)


def get_tokenizer(name: str) -> Tokenizer:
    """Resolve ``name`` to a shared tokenizer instance, which keeps a warm count cache.

    Resolution order:
    1. names added with :func:`register_tokenizer`
    2. ``hf:<model_id>`` creates :class:`HFTokenizer`
    3. ``tiktoken:<enc>`` or a bare tiktoken encoding or model name creates
       :class:`TiktokenTokenizer`
    """
    with _REGISTRY_LOCK:
        inst = _INSTANCES.get(name)
        if inst is not None:
            return inst
        factory = _FACTORIES.get(name)
    if factory is not None:
        inst = factory()
    elif name.startswith("hf:"):
        inst = HFTokenizer(name.removeprefix("hf:"))
    else:
        try:
            inst = TiktokenTokenizer(name.removeprefix("tiktoken:"))
        except KeyError as exc:
            raise ValueError(f"Unknown tokenizer {name!r}") from exc
    with _REGISTRY_LOCK:
        return _INSTANCES.setdefault(name, inst)


def default_tokenizer() -> Tokenizer:
    """Tokenizer for the configured target model (``Settings.MODEL_NAME``)."""
    from assembler.config import get_settings

    return get_tokenizer(get_settings().MODEL_NAME)
