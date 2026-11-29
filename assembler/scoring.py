"""Utility scoring of context items from relevance, recency and source priority.

Pipeline stage: Request, classify need, allocate per source, then **rank items**, compress, pack.

Every scored (non-pinned) item gets one utility in ``[0, 1]``:

    utility = w_rel * relevance + w_rec * recency + w_src * source_prior

Defaults ``(1.0, 0.0, 0.0)``: relevance only. ``eval/tune_weights.py`` chose them on the DEV split
with the real pipeline (the previous default 0.7/0.2/0.1 lost by +0.045 objective, paired
bootstrap 95% CI [0.005, 0.085]); recency and prior are still computed and traced, and a
policy can weight them (e.g. for conversational traffic, which HotpotQA does not measure).

* **relevance**: a pluggable :class:`Scorer` (``score(query, items) -> [0, 1]``):
  :class:`BM25Scorer` (rank-bm25, min-max normalised per request), :class:`EmbeddingScorer`
  (cosine rescaled to ``[0, 1]``), :class:`HybridScorer` (0.5 / 0.5) and an optional
  :class:`CrossEncoderScorer` used for retrieval items only. History items are also scored
  against the last two turns, because follow-ups depend on them.
* **recency**: ``exp(-age / half_life)``; age in turns for history and tools, in days for
  memory. Retrieval is static, so its recency is 1.
* **source prior**: small constants; a tool output from the current turn is worth more than a
  stale one.

Near-duplicates (MinHash, or embedding cosine) are removed here: the higher-utility copy stays
and the other is reported with reason ``duplicate``.

Network: nothing in this module touches the network unless the caller explicitly builds a
model-backed scorer with ``from_pretrained`` (which may download weights once). The default
:class:`UtilityScorer` uses BM25 and MinHash only. Model encoders are injected callables, so
tests and the core stay offline.
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rank_bm25 import BM25Okapi

from assembler.schema import AssemblyRequest, ContextItem, Priority, ScoredItem, Source
from assembler.template import item_weight
from assembler.tokenizer import Tokenizer

SCORE_DECIMALS = 6  # utilities are rounded so float noise cannot change an ordering

# 1. relevance scorers


@runtime_checkable
class Scorer(Protocol):
    """Relevance of each item to a query. Every value must be in ``[0, 1]``."""

    name: str

    def score(self, query: str, items: Sequence[ContextItem]) -> list[float]: ...


_WORD = re.compile(r"\w+", re.UNICODE)
STOPWORDS = frozenset(
    "a an and are as at be been but by did do does for from had has have he her his how i if "
    "in into is it its me my of on or our she so that the their them they this to was we were "
    "what when where which who whom whose why will with you your".split()
)


def terms(text: str) -> list[str]:
    """Lower-cased word terms without stopwords (lexical matching only, not token counting)."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def zscore(values: Sequence[float]) -> list[float]:
    """Standardise to mean 0 and (population) standard deviation 1, rounded to 6 decimals.
    If all values are equal the result is all 0. This makes a relevance floor independent of
    the scorer's scale: BM25 min-max and rescaled cosine live in very different ranges."""
    if not values:
        return []
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    if sd < 1e-12:
        return [0.0] * len(values)
    return [round((v - mean) / sd, SCORE_DECIMALS) for v in values]


def min_max(values: Sequence[float]) -> list[float]:
    """Min-max normalise to ``[0, 1]``. If all values are equal the result is all 1 when they
    are positive (every item matches equally) and all 0 otherwise."""
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0 if hi > 0 else 0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


class _LuceneBM25(BM25Okapi):
    """rank-bm25's Okapi with the non-negative Lucene IDF ``log(1 + (N - n + 0.5)/(n + 0.5))``.
    With the tiny per-request corpora used here (2 to ~70 items) the classic Okapi IDF is
    zero or negative for any term in half the items or more, so a match would add nothing."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        n = self.corpus_size
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in nd.items()}


@dataclass(frozen=True)
class BM25Scorer:
    """BM25 (rank-bm25, Lucene IDF) over the request's own candidates, min-max normalised.
    Fast, offline, deterministic: the baseline relevance signal."""

    name: ClassVar[str] = "bm25"
    k1: float = 1.5
    b: float = 0.75

    def raw(self, query: str, items: Sequence[ContextItem]) -> list[float]:
        q = terms(query)
        docs = [terms(it.content) for it in items]
        if not items or not q or not any(docs):
            return [0.0] * len(items)
        bm = _LuceneBM25(docs, k1=self.k1, b=self.b)
        return [max(0.0, float(s)) for s in bm.get_scores(q)]

    def score(self, query: str, items: Sequence[ContextItem]) -> list[float]:
        return min_max(self.raw(query, items))


EncodeFn = Callable[[Sequence[str]], np.ndarray]


def content_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _DiskVectors:
    """A tiny sqlite store of vectors keyed by ``sha256(content)``. One file per model."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS v (k TEXT PRIMARY KEY, dim INT, x BLOB)")

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):
            chunk = list(keys[i : i + 500])
            marks = ",".join("?" * len(chunk))
            for k, _dim, x in self._conn.execute(
                f"SELECT k, dim, x FROM v WHERE k IN ({marks})", chunk
            ):
                out[k] = np.frombuffer(x, dtype=np.float32).astype(np.float64)
        return out

    def put_many(self, rows: Mapping[str, np.ndarray]) -> None:
        self._conn.executemany(
            "INSERT OR REPLACE INTO v VALUES (?, ?, ?)",
            [(k, int(v.shape[0]), v.astype(np.float32).tobytes()) for k, v in rows.items()],
        )
        self._conn.commit()


class CachedEncoder:
    """Wraps an ``encode`` callable with an in-memory LRU and an optional on-disk cache, both
    keyed by ``sha256(content)``. Only unseen texts are sent to the encoder, in one batch.
    Rows are L2-normalised."""

    def __init__(
        self, encode: EncodeFn, disk_path: Path | None = None, maxsize: int = 200_000
    ) -> None:
        self._encode = encode
        self._disk = _DiskVectors(disk_path) if disk_path is not None else None
        self._maxsize = maxsize
        self._mem: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.disk_hits = 0
        self.misses = 0

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0))
        keys = [content_key(t) for t in texts]
        with self._lock:
            unique = list(dict.fromkeys(keys))
            need = [k for k in unique if k not in self._mem]
            self.hits += len(keys) - len(need)
            if need and self._disk is not None:
                found = self._disk.get_many(need)
                self.disk_hits += len(found)
                self._remember(found)
                need = [k for k in need if k not in found]
            if need:
                by_key = dict(zip(keys, texts, strict=True))
                vecs = np.asarray(self._encode([by_key[k] for k in need]), dtype=np.float64)
                if vecs.ndim != 2 or vecs.shape[0] != len(need):
                    raise ValueError("encode must return one vector per text")
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np.where(norms == 0, 1.0, norms)
                # round-trip through float32, exactly as the disk cache stores them, so a
                # vector computed now and one read back later in another process are
                # bit-identical (otherwise tiny differences can flip a tie in the ranking)
                vecs = vecs.astype(np.float32).astype(np.float64)
                fresh = dict(zip(need, vecs, strict=True))
                self.misses += len(need)
                if self._disk is not None:
                    self._disk.put_many(fresh)
                self._remember(fresh)
            return np.vstack([self._mem[k] for k in keys])

    def _remember(self, rows: Mapping[str, np.ndarray]) -> None:
        for k, v in rows.items():
            self._mem[k] = v
            self._mem.move_to_end(k)
        while len(self._mem) > self._maxsize:
            self._mem.popitem(last=False)


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _disk_path(cache_dir: Path | None, kind: str, model: str) -> Path | None:
    if cache_dir is None:
        return None
    return Path(cache_dir) / kind / (re.sub(r"[^\w.-]", "_", model) + ".sqlite")


@functools.cache
def _load_sentence_transformer(model_name: str, device: str) -> Any:
    """Load a model once per process (lazy import; may download weights the first time)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


@dataclass(frozen=True)
class EmbeddingScorer:
    """Cosine similarity of query and item embeddings, rescaled from ``[-1, 1]`` to
    ``[0, 1]`` as ``(cos + 1) / 2``. The encoder is injected (ideally a
    :class:`CachedEncoder`); :meth:`from_pretrained` builds one from sentence-transformers."""

    encoder: EncodeFn
    name: ClassVar[str] = "embedding"

    def score(self, query: str, items: Sequence[ContextItem]) -> list[float]:
        if not items:
            return []
        vecs = self.encoder([query, *(it.content for it in items)])
        cos = np.clip(vecs[1:] @ vecs[0], -1.0, 1.0)
        return [float((c + 1.0) / 2.0) for c in cos]

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Path | None = None,
        device: str = "cpu",
        batch_size: int = 64,
    ) -> EmbeddingScorer:
        """Load a sentence-transformers model (lazy import; may download weights once) and
        cache its vectors under ``cache_dir/embeddings``."""
        model = _load_sentence_transformer(model_name, device)

        def encode(texts: Sequence[str]) -> np.ndarray:
            return model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True)

        return cls(CachedEncoder(encode, _disk_path(cache_dir, "embeddings", model_name)))


@dataclass(frozen=True)
class HybridScorer:
    """``bm25_weight * min-max(BM25) + (1 - bm25_weight) * embedding``. Lexical overlap catches
    rare names and numbers; embeddings catch paraphrase and the bridge entity's description."""

    embedding: Scorer
    bm25: BM25Scorer = field(default_factory=BM25Scorer)
    bm25_weight: float = 0.2  # DEV winner; see DEFAULT_BM25_WEIGHT
    name: ClassVar[str] = "hybrid"

    def __post_init__(self) -> None:
        if not 0.0 <= self.bm25_weight <= 1.0:
            raise ValueError("bm25_weight must be in [0, 1]")

    def score(self, query: str, items: Sequence[ContextItem]) -> list[float]:
        lex = self.bm25.score(query, items)
        emb = self.embedding.score(query, items)
        w = self.bm25_weight
        return [w * a + (1 - w) * b for a, b in zip(lex, emb, strict=True)]


PredictFn = Callable[[Sequence[tuple[str, str]]], Sequence[float]]


@dataclass(frozen=True)
class CrossEncoderScorer:
    """A cross-encoder reranker: ``sigmoid(logit)`` of each (query, item) pair. Slow, so the
    :class:`UtilityScorer` applies it to retrieval items only, and only when enabled."""

    predict: PredictFn
    name: ClassVar[str] = "cross_encoder"

    def score(self, query: str, items: Sequence[ContextItem]) -> list[float]:
        if not items:
            return []
        logits = self.predict([(query, it.content) for it in items])
        return [1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(x))))) for x in logits]

    @classmethod
    def from_pretrained(
        cls, model_name: str = DEFAULT_CROSS_ENCODER, device: str = "cpu"
    ) -> CrossEncoderScorer:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name, device=device)
        cache: dict[str, float] = {}

        def predict(pairs: Sequence[tuple[str, str]]) -> list[float]:
            keys = [content_key(q + "\x00" + d) for q, d in pairs]
            todo = [(k, p) for k, p in zip(keys, pairs, strict=True) if k not in cache]
            if todo:
                raw = model.predict([list(p) for _, p in todo], activation_fn=None)
                cache.update({k: float(x) for (k, _), x in zip(todo, raw, strict=True)})
            return [cache[k] for k in keys]

        return cls(predict)


# 2. recency


DEFAULT_HALF_LIFE: dict[Source, float] = {
    Source.history: 10.0,  # turns
    Source.tool: 3.0,  # turns: tool results go stale fast
    Source.memory: 180.0,  # days
    Source.system: 10.0,  # turns (non-pinned system notes)
}


def _reference_turn(items: Sequence[ContextItem]) -> int:
    """The current turn: the user turn's ``created_at`` if it is a turn index, otherwise the
    newest integer ``created_at`` of any history or tool item."""
    for it in items:
        if it.source is Source.user_turn and isinstance(it.created_at, int):
            return it.created_at
    ints = [
        it.created_at
        for it in items
        if it.source in (Source.history, Source.tool) and isinstance(it.created_at, int)
    ]
    return max(ints, default=0)


reference_turn = _reference_turn  # public name


def _reference_time(items: Sequence[ContextItem]) -> datetime | None:
    stamps = [it.created_at for it in items if isinstance(it.created_at, datetime)]
    for it in items:
        if it.source is Source.user_turn and isinstance(it.created_at, datetime):
            return it.created_at
    return max(stamps, default=None)


def item_age(item: ContextItem, now_turn: int, now_time: datetime | None) -> float:
    """Age in the unit the source's half-life uses.

    * history, tool, system: turns. ``now_turn - created_at`` for turn indices; for
      datetimes, hours / 1 (one turn per hour is assumed, documented approximation).
    * memory: days. An integer ``created_at`` is a day offset relative to the request
      (0 = today, -30 = thirty days ago); a datetime is measured against the newest timestamp.
    """
    c = item.created_at
    if item.source is Source.memory:
        if isinstance(c, datetime):
            return max(0.0, (now_time - c).total_seconds() / 86400) if now_time else 0.0
        return float(max(0, -c))
    if isinstance(c, datetime):
        return max(0.0, (now_time - c).total_seconds() / 3600) if now_time else 0.0
    return float(max(0, now_turn - c))


def recency_scores(
    items: Sequence[ContextItem], half_life: Mapping[Source, float]
) -> dict[str, float]:
    """``exp(-age / half_life)`` per item. Retrieval (and any source without a half-life) is
    static, so its recency is 1."""
    now_turn, now_time = _reference_turn(items), _reference_time(items)
    out: dict[str, float] = {}
    for it in items:
        hl = half_life.get(it.source)
        if it.source is Source.retrieval or hl is None:
            out[it.id] = 1.0
        else:
            out[it.id] = math.exp(-item_age(it, now_turn, now_time) / hl)
    return out


# 3. source prior


class SourcePrior(BaseModel):
    """Small constants: what a token from each source is worth before relevance is known."""

    model_config = ConfigDict(frozen=True)

    system: float = Field(default=0.5, ge=0, le=1)
    history: float = Field(default=0.4, ge=0, le=1)
    memory: float = Field(default=0.5, ge=0, le=1)
    retrieval: float = Field(default=0.5, ge=0, le=1)
    tool_current_turn: float = Field(default=0.6, ge=0, le=1)
    tool_stale: float = Field(default=0.3, ge=0, le=1)

    def of(self, item: ContextItem, now_turn: int) -> float:
        if item.source is Source.tool:
            current = isinstance(item.created_at, int) and item.created_at >= now_turn
            return self.tool_current_turn if current else self.tool_stale
        return float(getattr(self, item.source.value, 0.0))


# 4. utility weights


class UtilityWeights(BaseModel):
    """``(relevance, recency, source_prior)`` weights. Normalised to sum to 1, so the utility
    stays in ``[0, 1]``. Exposed in every budget policy's params."""

    model_config = ConfigDict(frozen=True)

    relevance: float = Field(default=1.0, ge=0)
    recency: float = Field(default=0.0, ge=0)
    source_prior: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _non_zero(self) -> UtilityWeights:
        if self.relevance + self.recency + self.source_prior <= 0:
            raise ValueError("utility weights must not all be zero")
        return self

    def normalised(self) -> tuple[float, float, float]:
        t = self.relevance + self.recency + self.source_prior
        return self.relevance / t, self.recency / t, self.source_prior / t


# 5. near-duplicate detection


@runtime_checkable
class Deduplicator(Protocol):
    name: str

    def similar_pairs(self, items: Sequence[ContextItem]) -> set[tuple[int, int]]:
        """Index pairs ``(i, j)``, ``i < j``, of items that are near-duplicates."""
        ...


_PRIME = np.uint64((1 << 31) - 1)


@dataclass(frozen=True)
class MinHashDeduplicator:
    """MinHash over word 3-shingles; a pair is a duplicate when the estimated Jaccard
    similarity is at least ``threshold``. Hash functions are derived from ``seed``, so the
    result is deterministic. Items with fewer than ``min_terms`` words are never deduplicated
    (short memory facts legitimately look alike)."""

    threshold: float = 0.8
    num_perm: int = 128
    shingle: int = 3
    min_terms: int = 8
    seed: int = 42
    name: ClassVar[str] = "minhash"

    def _signature(self, text: str) -> np.ndarray | None:
        words = _WORD.findall(text.lower())
        if len(words) < self.min_terms:
            return None
        k = self.shingle
        grams = {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}
        x = np.fromiter(
            (int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "little")
             for g in grams),
            dtype=np.uint64, count=len(grams),
        ) % _PRIME  # fmt: skip
        # universal hash family h(x) = (a*x + b) mod p with p = 2^31 - 1: every product stays
        # below 2^62, so it is exact in uint64 and fully vectorised
        a, b = self._coefficients()
        return np.min((x[:, None] * a[None, :] + b[None, :]) % _PRIME, axis=0)

    def _coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        a = rng.integers(1, int(_PRIME), self.num_perm, dtype=np.uint64)
        b = rng.integers(0, int(_PRIME), self.num_perm, dtype=np.uint64)
        return a, b

    def similar_pairs(self, items: Sequence[ContextItem]) -> set[tuple[int, int]]:
        sigs = [self._signature(it.content) for it in items]
        out: set[tuple[int, int]] = set()
        for i in range(len(items)):
            if sigs[i] is None:
                continue
            for j in range(i + 1, len(items)):
                if sigs[j] is not None and float(np.mean(sigs[i] == sigs[j])) >= self.threshold:
                    out.add((i, j))
        return out


@dataclass(frozen=True)
class EmbeddingDeduplicator:
    """Near-duplicates by embedding cosine >= ``threshold`` (default 0.95)."""

    encoder: EncodeFn
    threshold: float = 0.95
    name: ClassVar[str] = "embedding"

    def similar_pairs(self, items: Sequence[ContextItem]) -> set[tuple[int, int]]:
        idx = [i for i, it in enumerate(items) if it.content.strip()]
        if len(idx) < 2:
            return set()
        v = self.encoder([items[i].content for i in idx])
        sims = v @ v.T
        return {
            (idx[a], idx[b])
            for a in range(len(idx))
            for b in range(a + 1, len(idx))
            if sims[a, b] >= self.threshold
        }


# 6. the utility scorer

NEAR_DUP_SOURCES = frozenset({Source.retrieval, Source.memory, Source.tool})


@dataclass(frozen=True)
class ScoreBreakdown:
    relevance: float
    recency: float
    source_prior: float
    utility: float
    weight: int
    relevance_z: float = 0.0  # relevance z-scored over the request's scored items
    duplicate_of: str | None = None


@dataclass(frozen=True)
class Scoring:
    """Output of the ranking stage. ``by_source`` lists each source's scored items, best
    first (ties broken by id), with near-duplicates removed; ``duplicates`` maps each removed
    item to the copy that was kept. Pinned items and the user turn are not scored."""

    by_source: dict[Source, list[ScoredItem]]
    breakdown: dict[str, ScoreBreakdown]
    duplicates: dict[str, str]
    relevance_name: str
    weights: UtilityWeights
    explanation: dict[str, Any] = field(default_factory=dict)

    def ranked(self) -> list[ScoredItem]:
        flat = [si for items in self.by_source.values() for si in items]
        return sorted(flat, key=lambda si: (-si.score, si.item.id))

    def trace(self) -> dict[str, Any]:
        return {
            "relevance": self.relevance_name,
            "weights": self.weights.model_dump(),
            "duplicates": dict(sorted(self.duplicates.items())),
            "items": {
                i: {
                    "relevance": round(b.relevance, 4),
                    "recency": round(b.recency, 4),
                    "source_prior": b.source_prior,
                    "utility": b.utility,
                    "weight": b.weight,
                    "relevance_z": b.relevance_z,
                    "duplicate_of": b.duplicate_of,
                }
                for i, b in sorted(self.breakdown.items())
            },
            **self.explanation,
        }


class UtilityScorer(BaseModel):
    """Turns a request into ranked, weighted, de-duplicated :class:`ScoredItem` lists."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    relevance: Scorer = Field(default_factory=BM25Scorer)
    cross_encoder: Scorer | None = None  # retrieval items only, when given
    weights: UtilityWeights = Field(default_factory=UtilityWeights)
    prior: SourcePrior = Field(default_factory=SourcePrior)
    half_life: dict[Source, float] = Field(default_factory=lambda: dict(DEFAULT_HALF_LIFE))
    history_context_turns: int = Field(default=2, ge=0)
    history_context_weight: float = Field(default=0.8, ge=0, le=1)
    dedup: Deduplicator | None = Field(default_factory=MinHashDeduplicator)

    @model_validator(mode="after")
    def _check(self) -> UtilityScorer:
        if any(v <= 0 for v in self.half_life.values()):
            raise ValueError("half-lives must be positive")
        return self

    def _relevance(self, query: str, items: list[ContextItem]) -> tuple[list[float], dict]:
        rel = self.relevance.score(query, items)
        self._check_range(self.relevance, rel, items)
        info: dict[str, Any] = {}

        if self.cross_encoder is not None:
            ret = [i for i, it in enumerate(items) if it.source is Source.retrieval]
            ce = self.cross_encoder.score(query, [items[i] for i in ret])
            self._check_range(self.cross_encoder, ce, ret)
            for i, s in zip(ret, ce, strict=True):
                rel[i] = s
            info["cross_encoder"] = self.cross_encoder.name

        # History: also score against the last N turns (follow-ups depend on them). The
        # context turns themselves keep their query score, otherwise they would match
        # themselves perfectly.
        hist = sorted(
            (i for i, it in enumerate(items) if it.source is Source.history),
            key=lambda i: (
                isinstance(items[i].created_at, datetime), items[i].created_at, items[i].id
            ),
        )  # fmt: skip
        n = self.history_context_turns
        if n and len(hist) > n:
            ctx_idx, rest = hist[-n:], hist[:-n]
            ctx = " ".join(items[i].content for i in ctx_idx)
            ctx_rel = self.relevance.score(ctx, [items[i] for i in rest])
            self._check_range(self.relevance, ctx_rel, rest)
            for i, s in zip(rest, ctx_rel, strict=True):
                rel[i] = max(rel[i], self.history_context_weight * s)
            info["history_context"] = [items[i].id for i in ctx_idx]
        return rel, info

    @staticmethod
    def _check_range(scorer: Scorer, values: Sequence[float], items: Sequence[Any]) -> None:
        if len(values) != len(items) or any(not 0.0 <= v <= 1.0 for v in values):
            raise ValueError(f"relevance scorer {scorer.name!r} broke the [0, 1] contract")

    def score(self, request: AssemblyRequest, tokenizer: Tokenizer) -> Scoring:
        items = sorted(
            (
                it
                for it in request.items
                if it.priority is Priority.scored and it.source is not Source.user_turn
            ),
            key=lambda it: it.id,  # input order must not matter
        )
        rel, info = self._relevance(request.query, items)
        rec = recency_scores(list(request.items), self.half_life)
        now_turn = _reference_turn(request.items)
        wr, wc, wp = self.weights.normalised()

        z = zscore(rel)

        breakdown: dict[str, ScoreBreakdown] = {}
        scored: dict[str, ScoredItem] = {}
        for it, r, rz in zip(items, rel, z, strict=True):
            prior = self.prior.of(it, now_turn)
            utility = round(wr * r + wc * rec[it.id] + wp * prior, SCORE_DECIMALS)
            utility = min(1.0, max(0.0, utility))
            weight = item_weight(tokenizer, it)
            scored[it.id] = ScoredItem(it, utility, weight, rz)
            breakdown[it.id] = ScoreBreakdown(
                relevance=r,
                recency=rec[it.id],
                source_prior=prior,
                utility=utility,
                weight=weight,
                relevance_z=rz,
            )

        duplicates = self._deduplicate(request, scored)
        for dup, kept in duplicates.items():
            breakdown[dup] = replace(breakdown[dup], duplicate_of=kept)

        by_source: dict[Source, list[ScoredItem]] = {}
        for it in items:
            if it.id not in duplicates:
                by_source.setdefault(it.source, []).append(scored[it.id])
        for lst in by_source.values():
            lst.sort(key=lambda si: (-si.score, si.item.id))
        return Scoring(
            by_source=by_source,
            breakdown=breakdown,
            duplicates=duplicates,
            relevance_name=self.relevance.name,
            weights=self.weights,
            explanation={"n_scored": len(items), **info},
        )

    def _deduplicate(
        self, request: AssemblyRequest, scored: Mapping[str, ScoredItem]
    ) -> dict[str, str]:
        """Keep the better copy of each duplicate pair. Pinned items always win (they are
        included anyway); otherwise higher utility wins, then the smaller id.

        * Retrieval, memory and tool items: *near*-duplicates (``self.dedup``).
        * History: *exact* duplicates only (same text up to whitespace). Repeated phrasing in
          a conversation can be meaningful (the user asking again), and near-dup on chat
          turns would also flag templated replies that differ in the details that matter.
        """
        pinned = sorted(
            (it for it in request.items if it.priority is Priority.pinned), key=lambda it: it.id
        )
        ranked = [si.item for si in sorted(scored.values(), key=lambda si: (-si.score, si.item.id))]
        dup_of: dict[str, str] = {}

        def mark(keeper: ContextItem, loser: ContextItem) -> None:
            if loser.priority is Priority.pinned or loser.id in dup_of:
                return
            dup_of[loser.id] = dup_of.get(keeper.id, keeper.id)  # point at the survivor

        if self.dedup is not None:
            order = [*pinned, *(it for it in ranked if it.source in NEAR_DUP_SOURCES)]
            for i, j in sorted(self.dedup.similar_pairs(order)):
                mark(order[i], order[j])

        seen: dict[str, ContextItem] = {}
        for it in [*pinned, *(it for it in ranked if it.source is Source.history)]:
            key = " ".join(it.content.split())
            if not key:
                continue
            if key in seen:
                mark(seen[key], it)
            else:
                seen[key] = it
        return dup_of


def score_items(
    request: AssemblyRequest, tokenizer: Tokenizer, scorer: UtilityScorer | None = None
) -> Scoring:
    """Score with the default :class:`UtilityScorer` (BM25 relevance, MinHash dedup)."""
    return (scorer or UtilityScorer()).score(request, tokenizer)


# 7. scoring parameters carried by every budget policy

RelevanceName = Literal["bm25", "embedding", "hybrid"]

# Default relevance, chosen on the 100-question DEV split only (eval/tune_weights.py
# --relevance-report; results/relevance_dev.csv). Hybrid BM25 weight swept over {0, 0.2, 0.3,
# 0.5}; the rule fixed before the run was "best MRR, then both-gold@4". 0.2 won on MRR (0.610;
# re-run after the follow-up slice was added); embedding alone had the best both-gold@4
# (0.62 vs 0.59).
DEFAULT_RELEVANCE: RelevanceName = "hybrid"
DEFAULT_BM25_WEIGHT = 0.2

# Relevance floors on the per-request z-scored relevance: the 75th percentile of distractor
# paragraphs' z-scores on DEV, per scorer (results/relevance_floors_dev.json). The "hybrid"
# floor was calibrated at the default BM25 weight of 0.2 (0.3 gives 1.248, 0.5 gives 1.196).
DEFAULT_RELEVANCE_FLOORS: dict[str, float] = {
    "bm25": 1.109,
    "embedding": 1.332,
    "hybrid": 1.277,
    "hybrid+cross_encoder": 0.925,
}


class ScoringParams(BaseModel):
    """How a policy scores items: which relevance scorer, the hybrid mix, the optional
    cross-encoder ablation, the utility weights, and the relevance floor per scorer. Exposed
    by ``GET /policies`` through each policy's params."""

    model_config = ConfigDict(frozen=True)

    relevance: RelevanceName = DEFAULT_RELEVANCE
    bm25_weight: float = Field(default=DEFAULT_BM25_WEIGHT, ge=0, le=1)  # hybrid only
    cross_encoder: bool = False  # ablation only: ~25x slower
    utility_weights: UtilityWeights = Field(default_factory=UtilityWeights)
    relevance_floors: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_RELEVANCE_FLOORS)
    )

    @property
    def scorer_key(self) -> str:
        return self.relevance + ("+cross_encoder" if self.cross_encoder else "")

    @property
    def relevance_floor(self) -> float:
        """Floor for the configured scorer (falls back to the plain scorer's floor)."""
        key = self.scorer_key
        if key in self.relevance_floors:
            return self.relevance_floors[key]
        if self.relevance in self.relevance_floors:
            return self.relevance_floors[self.relevance]
        raise ValueError(f"no relevance floor for scorer {key!r}")

    def build(self, cache_dir: Path | None = None, device: str = "cpu") -> UtilityScorer:
        """Build the :class:`UtilityScorer`. Model-backed scorers are loaded lazily here (this
        is the only place the scoring stage may load model weights)."""
        relevance: Scorer
        if self.relevance == "bm25":
            relevance = BM25Scorer()
        else:
            emb = EmbeddingScorer.from_pretrained(cache_dir=cache_dir, device=device)
            relevance = (
                emb
                if self.relevance == "embedding"
                else HybridScorer(embedding=emb, bm25_weight=self.bm25_weight)
            )
        ce = CrossEncoderScorer.from_pretrained(device=device) if self.cross_encoder else None
        return UtilityScorer(relevance=relevance, cross_encoder=ce, weights=self.utility_weights)
