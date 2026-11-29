"""Tune the utility weights on the DEV split and compare relevance scorers.

    python -m eval.tune_weights                     # grid -> results/weights_grid.csv
    python -m eval.tune_weights --relevance-report  # -> results/relevance_dev.csv + floors
    python -m eval.tune_weights --write-fixture     # -> tests/fixtures/hotpot_dev50.json

Grid search: every ``(w_rel, w_rec, w_src)`` on the simplex with step 0.1 (66 points), on the
100 DEV questions (``data/splits.json``; the 500 TEST questions are never used for a decision),
with the REAL pipeline: ``assemble()`` (knapsack, compression, recount, top-up). Scoring is
computed once per session and replayed with each weight vector (:class:`ReplayScorer`).

Objective (fixed before running): adaptive-policy gold-paragraph recall at 1k plus
relevant-memory recall at 1k, per question. Reported too: adaptive at 2k, static and global at
1k. Decision rule (fixed before running): switch away from the shipped default only if
the paired bootstrap 95% CI of (best - default) over the DEV questions excludes 0.

Relevance report (DEV only): BM25 alone and the hybrid with BM25 weight in {0, 0.2, 0.3, 0.5};
the winner by MRR then both-gold@4 becomes the default; one relevance floor per scorer is
calibrated as the 75th percentile of the distractor paragraphs' z-scored relevance.
``--with-cross-encoder`` adds the reranker ablation.

Embeddings are cached on disk under ``CACHE_DIR/embeddings`` (sqlite, keyed by sha256).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from assembler.assemble import assemble
from assembler.budget import get_policy
from assembler.compress import default_compressors
from assembler.config import get_settings
from assembler.schema import Action, AssemblyRequest, ScoredItem, Source
from assembler.scoring import (
    BM25Scorer,
    CrossEncoderScorer,
    EmbeddingScorer,
    HybridScorer,
    Scoring,
    ScoringParams,
    UtilityScorer,
    UtilityWeights,
)
from assembler.tokenizer import Tokenizer, default_tokenizer
from eval.make_sessions import DATA_DIR, Session, load_sessions, load_splits

RESULTS_DIR = Path("results")
NL = chr(10)


def simplex(step: float = 0.1) -> list[tuple[float, float, float]]:
    n = round(1 / step)
    return [
        (round(a * step, 2), round(b * step, 2), round((n - a - b) * step, 2))
        for a in range(n + 1)
        for b in range(n + 1 - a)
    ]


# the grid


@dataclass
class Prepared:
    session: Session
    scoring: Scoring


def prepare(sessions: Sequence[Session], scorer: UtilityScorer, tok: Tokenizer) -> list[Prepared]:
    return [Prepared(s, scorer.score(s.request, tok)) for s in sessions]


def reweight_scoring(sc: Scoring, w: tuple[float, float, float]) -> Scoring:
    """The same scoring with new utility weights (components, weights and duplicates reused)."""
    wr, wc, wp = UtilityWeights(relevance=w[0], recency=w[1], source_prior=w[2]).normalised()
    breakdown = {}
    for iid, b in sc.breakdown.items():
        u = min(1.0, max(0.0, round(wr * b.relevance + wc * b.recency + wp * b.source_prior, 6)))
        breakdown[iid] = replace(b, utility=u)
    by_source = {
        src: sorted(
            (ScoredItem(si.item, breakdown[si.item.id].utility, si.weight, si.relevance)
             for si in items),
            key=lambda x: (-x.score, x.item.id),
        )
        for src, items in sc.by_source.items()
    }  # fmt: skip
    weights = UtilityWeights(relevance=w[0], recency=w[1], source_prior=w[2])
    return replace(sc, by_source=by_source, breakdown=breakdown, weights=weights)


class ReplayScorer:
    """Duck-types :class:`UtilityScorer` for ``assemble()``: replays the cached scoring of each
    request with the given weights, so a 66-point grid does not re-embed anything."""

    def __init__(self, base: UtilityScorer, cached: dict[str, Scoring], w) -> None:
        self.relevance = base.relevance
        self.cross_encoder = base.cross_encoder
        self.weights = UtilityWeights(relevance=w[0], recency=w[1], source_prior=w[2])
        self._cached = cached
        self._w = w

    def score(self, request: AssemblyRequest, tokenizer: Tokenizer) -> Scoring:
        return reweight_scoring(self._cached[request.request_id], self._w)


# (policy, budget) combinations: the first is the objective, the rest are reported
COMBOS = (("adaptive", 1000), ("adaptive", 2000), ("static", 1000), ("global", 1000))


def evaluate(prepared: list[Prepared], base: UtilityScorer, tok: Tokenizer,
             w: tuple[float, float, float]) -> dict[str, list[float]]:  # fmt: skip
    """Per-question gold-paragraph recall and relevant-memory recall for each combo, with
    the REAL pipeline (assemble: knapsack, compression, recount, top-up)."""
    cached = {p.session.request.request_id: p.scoring for p in prepared}
    scorer = ReplayScorer(base, cached, w)
    comps = default_compressors(base.relevance, llm_fn=None)
    out: dict[str, list[float]] = {}
    for pol, budget in COMBOS:
        gold_r, mem_r = [], []
        for p in prepared:
            req = p.session.request.model_copy(update={"budget": budget})
            r = assemble(req, tok, get_policy(pol), scorer=scorer, compressors=comps,  # type: ignore[arg-type]
                         trace_store=None)  # fmt: skip
            inc = {d.item_id for d in r.decisions if d.action is not Action.dropped}
            g, m = p.session.gold.gold_doc_ids, p.session.gold.relevant_memory_ids
            gold_r.append(sum(x in inc for x in g) / len(g))
            mem_r.append(sum(x in inc for x in m) / len(m) if m else 1.0)
        out[f"{pol}_gold@{budget // 1000}k"] = gold_r
        out[f"{pol}_mem@{budget // 1000}k"] = mem_r
    return out


def objective(per_q: dict[str, list[float]]) -> list[float]:
    """Per question: gold recall@1k + relevant-memory recall@1k, adaptive policy."""
    return [g + m for g, m in zip(per_q["adaptive_gold@1k"], per_q["adaptive_mem@1k"], strict=True)]


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 10_000,
                     seed: int = 42) -> tuple[float, float, float]:  # fmt: skip
    """Mean of (a - b) and its 95% percentile CI, resampling questions (paired)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


DEFAULT_W = tuple(round(x, 2) for x in UtilityWeights().normalised())  # the shipped default


def grid_search(prepared: list[Prepared], base: UtilityScorer, tok: Tokenizer,
                step: float) -> tuple[list[dict], dict]:  # fmt: skip
    rows, per_w = [], {}
    for w in simplex(step):
        per_q = evaluate(prepared, base, tok, w)
        per_w[w] = objective(per_q)
        row: dict = {"w_rel": w[0], "w_rec": w[1], "w_src": w[2],
                     "objective": round(statistics.mean(per_w[w]), 4)}  # fmt: skip
        row |= {k: round(statistics.mean(v), 4) for k, v in per_q.items()}
        rows.append(row)
        print(row, flush=True)

    def rank_key(r: dict) -> tuple[float, ...]:
        at2k = r["adaptive_gold@2k"] + r["adaptive_mem@2k"]
        dist = abs(r["w_rel"] - DEFAULT_W[0]) + abs(r["w_rec"] - DEFAULT_W[1])
        return (-r["objective"], -at2k, dist, -r["w_rel"])

    rows.sort(key=rank_key)
    for n, r in enumerate(rows, 1):
        r["rank"] = n
    best = rows[0]
    bw = (best["w_rel"], best["w_rec"], best["w_src"])
    mean, lo, hi = paired_bootstrap(per_w[bw], per_w[DEFAULT_W])
    decision = {
        "rule": "switch from the default only if the paired bootstrap 95% CI of "
                "(best - default) objective over the DEV questions excludes 0",
        "best": bw, "default": DEFAULT_W, "diff_mean": round(mean, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "chosen": bw if lo > 0 else DEFAULT_W,
    }  # fmt: skip
    return rows, decision


def gold_at_k(prepared: list[Prepared]) -> dict[str, float]:
    at2, at4, both4, mrr = [], [], [], []
    for p in prepared:
        ids = [si.item.id for si in p.scoring.by_source.get(Source.retrieval, [])]
        gold = p.session.gold.gold_doc_ids
        ranks = [ids.index(g) + 1 if g in ids else 99 for g in gold]
        at2 += [r <= 2 for r in ranks]
        at4 += [r <= 4 for r in ranks]
        both4.append(all(r <= 4 for r in ranks))
        mrr += [1 / r for r in ranks]
    return {
        "gold@2": round(statistics.mean(at2), 4),
        "gold@4": round(statistics.mean(at4), 4),
        "both_gold@4": round(statistics.mean(both4), 4),
        "mrr": round(statistics.mean(mrr), 4),
    }


FLOOR_QUANTILE = 75  # percentile of distractor z-scores used as the relevance floor
BM25_WEIGHTS = (0.0, 0.2, 0.3, 0.5)  # hybrid sweep; 0.0 is the embedding scorer alone


def distractor_floor(prepared: list[Prepared], q: float = FLOOR_QUANTILE) -> float:
    """The ``q``-th percentile of the z-scored relevance of distractor paragraphs (retrieval
    items that are not gold). Items above it count as relevant demand in the adaptive policy."""
    zs = [
        p.scoring.breakdown[it.id].relevance_z
        for p in prepared
        for it in p.session.request.items
        if it.source is Source.retrieval and it.id not in p.session.gold.gold_doc_ids
    ]
    return round(float(np.percentile(zs, q)), 3)


def relevance_report(dev: list[Session], tok: Tokenizer, cache: Path, out_dir: Path,
                     with_cross_encoder: bool) -> None:  # fmt: skip
    """DEV only. Sweep the hybrid BM25 weight, compare with BM25 alone, pick the winner by
    MRR then both-gold@4, and calibrate one relevance floor per scorer. Writes
    ``results/relevance_dev.csv`` and ``results/relevance_floors_dev.json``."""
    emb = EmbeddingScorer.from_pretrained(cache_dir=cache)
    configs: list[tuple[str, str, float | None, UtilityScorer]] = [
        ("bm25", "bm25", None, UtilityScorer(relevance=BM25Scorer()))
    ]
    for w in BM25_WEIGHTS:
        key = "embedding" if w == 0.0 else f"hybrid@{w}"
        scorer = UtilityScorer(relevance=HybridScorer(embedding=emb, bm25_weight=w))
        configs.append((key, "embedding" if w == 0.0 else "hybrid", w, scorer))
    rows: list[dict] = []
    floors: dict[str, float] = {}
    for key, family, w, scorer in configs:
        t0 = time.perf_counter()
        prepared = prepare(dev, scorer, tok)
        ms = (time.perf_counter() - t0) * 1000 / len(dev)
        floors[key] = distractor_floor(prepared)
        row = {"scorer": key, "family": family, "bm25_weight": w, "split": "dev", "n": len(dev)}
        row |= gold_at_k(prepared) | {"floor_z": floors[key], "ms_per_request": round(ms, 1)}
        rows.append(row)
        print(row, flush=True)

    candidates = [r for r in rows if r["family"] != "bm25"]
    winner = max(candidates, key=lambda r: (r["mrr"], r["both_gold@4"], -(r["bm25_weight"] or 0)))
    if with_cross_encoder:
        ce = CrossEncoderScorer.from_pretrained()
        w = winner["bm25_weight"]
        base = emb if not w else HybridScorer(embedding=emb, bm25_weight=w)
        scorer = UtilityScorer(relevance=base, cross_encoder=ce)
        t0 = time.perf_counter()
        prepared = prepare(dev, scorer, tok)
        ms = (time.perf_counter() - t0) * 1000 / len(dev)
        key = f"{winner['scorer']}+cross_encoder"
        floors[key] = distractor_floor(prepared)
        row = {"scorer": key, "family": "ablation", "bm25_weight": w, "split": "dev"}
        row |= {"n": len(dev)} | gold_at_k(prepared)
        row |= {"floor_z": floors[key], "ms_per_request": round(ms, 1)}
        rows.append(row)
        print(row, flush=True)
    for r in rows:
        r["winner"] = r["scorer"] == winner["scorer"]
    write_csv(rows, out_dir / "relevance_dev.csv")
    (out_dir / "relevance_floors_dev.json").write_text(
        json.dumps({"split": "dev", "quantile": FLOOR_QUANTILE, "winner": winner["scorer"],
                    "floors": floors}, indent=2) + NL, encoding="utf-8")  # fmt: skip
    print("winner:", winner["scorer"], "floors:", floors)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


FIXTURE_PATH = Path("tests/fixtures/hotpot_dev50.json")


def write_gold_fixture(sessions_by_id: dict[str, Session], dev_ids: Sequence[str],
                       path: Path = FIXTURE_PATH, n: int = 50) -> None:  # fmt: skip
    """The first ``n`` DEV questions with their 10 paragraphs and gold ids, for
    ``tests/test_scoring.py`` (so the ranking test runs without the gitignored sessions)."""
    rows = []
    for hid in sorted(dev_ids)[:n]:
        s = sessions_by_id[hid]
        docs = [
            {"id": it.id, "content": it.content}
            for it in s.request.items
            if it.source is Source.retrieval
        ]
        rows.append({"hotpot_id": hid, "type": s.gold.type, "query": s.request.query,
                     "docs": docs, "gold_doc_ids": s.gold.gold_doc_ids})  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + NL, encoding="utf-8",
                    newline=NL)  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--relevance", choices=["bm25", "embedding", "hybrid"], default=None,
                    help="grid only; default: the ScoringParams default")  # fmt: skip
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--relevance-report", action="store_true")
    ap.add_argument("--with-cross-encoder", action="store_true",
                    help="add the cross-encoder ablation to the relevance report")  # fmt: skip
    ap.add_argument("--write-fixture", action="store_true")
    ap.add_argument("--sessions", type=Path, default=DATA_DIR / "sessions.jsonl")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)

    tok = default_tokenizer()
    cache = get_settings().CACHE_DIR
    sessions = load_sessions(args.sessions, tok)
    split = load_splits()
    by_id = {s.gold.hotpot_id: s for s in sessions}

    if args.write_fixture:
        write_gold_fixture(by_id, split["dev"])
        return 0

    dev = [by_id[i] for i in split["dev"]]  # every decision below uses DEV only

    if args.relevance_report:
        relevance_report(dev, tok, cache, args.out_dir, args.with_cross_encoder)
        return 0

    params = ScoringParams()
    if args.relevance is not None:
        params = params.model_copy(update={"relevance": args.relevance})
    scorer = params.build(cache)
    prepared = prepare(dev, scorer, tok)
    rows, decision = grid_search(prepared, scorer, tok, args.step)
    write_csv(rows, args.out_dir / "weights_grid.csv")
    default = next(r for r in rows if (r["w_rel"], r["w_rec"], r["w_src"]) == DEFAULT_W)
    summary = {
        "relevance": params.scorer_key,
        "split": "dev",
        "n": len(dev),
        "objective": "adaptive gold recall@1k + relevant-memory recall@1k (real pipeline)",
        "decision": decision,
        "grid_argmax": rows[0],
        "shipped_default": default,
    }
    (args.out_dir / "weights_best.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("top:", rows[:5])
    print("default:", default)
    print("decision:", decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
