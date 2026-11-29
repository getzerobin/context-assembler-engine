"""Quality cost of each compression strategy (supporting-sentence retention), on DEV.

    python -m eval.compression_study            # -> results/compression_retention.csv

Every gold paragraph of the DEV questions (100 questions, 200 gold paragraphs; DEV only, so
the TEST split stays untouched for M8) is compressed to 50% and 25% of its content tokens
with each strategy. We record (a) the share of its HotpotQA supporting sentences that survive
verbatim, (b) the achieved size and (c) how often hard truncation was needed. The answer-F1
cost of each strategy is measured later (M9) with the answering LLM.

Strategies on paragraphs: truncate (head kept / tail kept), extractive with BM25 sentence
scores, extractive with the default utility relevance (hybrid, same scorer as ranking), and
summarize with the offline FakeLLM (first sentence of each turn: a floor, not an LLM).
JSONCompressor applies to tool outputs, which carry no supporting sentences; its rows report
size reduction on the DEV tool items instead.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from assembler.compress import (
    ExtractiveCompressor,
    FakeLLM,
    JSONCompressor,
    SummarizeCompressor,
    TruncateCompressor,
)
from assembler.config import get_settings
from assembler.schema import ContextItem, Source
from assembler.scoring import BM25Scorer, ScoringParams
from assembler.tokenizer import Tokenizer, default_tokenizer
from eval.make_sessions import DATA_DIR, Session, load_sessions, load_splits

RATIOS = (0.5, 0.25)


def _norm(text: str) -> str:
    return " ".join(text.split())


def gold_paragraphs(sessions: Sequence[Session]) -> list[tuple[str, ContextItem, list[str]]]:
    """(query, gold paragraph, its supporting sentences found verbatim in it)."""
    out = []
    for s in sessions:
        sup = [_norm(x) for x in s.gold.supporting_sentences]
        for it in s.request.items:
            if it.source is Source.retrieval and it.id in s.gold.gold_doc_ids:
                body = _norm(it.content)
                mine = [x for x in sup if x and x in body]
                if mine:
                    out.append((s.request.query, it, mine))
    return out


def retention_rows(sessions: Sequence[Session], tok: Tokenizer, hybrid) -> list[dict]:
    paras = gold_paragraphs(sessions)
    strategies = {
        "truncate_tail": TruncateCompressor("head"),
        "truncate_head": TruncateCompressor("tail"),
        "extractive_bm25": ExtractiveCompressor(BM25Scorer()),
        "summarize_fakellm": SummarizeCompressor(FakeLLM(), cache_dir=None),
    }
    if hybrid is not None:
        strategies["extractive_hybrid"] = ExtractiveCompressor(hybrid)
    rows = []
    for ratio in RATIOS:
        for name, comp in strategies.items():
            kept = total = hard = 0
            sizes, ms = [], []
            for query, it, sup in paras:
                target = int(it.token_count * ratio)
                t0 = time.perf_counter()
                out = comp.compress(it, target, query, tok)
                ms.append((time.perf_counter() - t0) * 1000)
                assert out.token_count <= target
                body = _norm(out.content)
                kept += sum(x in body for x in sup)
                total += len(sup)
                hard += bool(out.metadata.get("hard_truncated"))
                sizes.append(out.token_count / it.token_count)
            rows.append({
                "split": "dev", "items": "gold_paragraphs", "n": len(paras), "ratio": ratio,
                "strategy": name, "supporting_sentence_retention": round(kept / total, 4),
                "achieved_size": round(statistics.mean(sizes), 3),
                "hard_truncated": round(hard / len(paras), 3),
                "ms_p50": round(statistics.median(ms), 2),
            })  # fmt: skip
            print(rows[-1], flush=True)
    return rows


def json_rows(sessions: Sequence[Session], tok: Tokenizer) -> list[dict]:
    tools = [(s.request.query, it) for s in sessions for it in s.request.items
             if it.source is Source.tool]  # fmt: skip
    rows = []
    for ratio in RATIOS:
        comp = JSONCompressor(BM25Scorer())
        sizes, hard, ms = [], 0, []
        for query, it in tools:
            target = int(it.token_count * ratio)
            t0 = time.perf_counter()
            out = comp.compress(it, target, query, tok)
            ms.append((time.perf_counter() - t0) * 1000)
            assert out.token_count <= target
            sizes.append(out.token_count / it.token_count)
            hard += bool(out.metadata.get("hard_truncated"))
        rows.append({
            "split": "dev", "items": "tool_outputs", "n": len(tools), "ratio": ratio,
            "strategy": "json", "supporting_sentence_retention": None,
            "achieved_size": round(statistics.mean(sizes), 3),
            "hard_truncated": round(hard / len(tools), 3),
            "ms_p50": round(statistics.median(ms), 2),
        })  # fmt: skip
        print(rows[-1], flush=True)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sessions", type=Path, default=DATA_DIR / "sessions.jsonl")
    ap.add_argument("--out", type=Path, default=Path("results/compression_retention.csv"))
    ap.add_argument("--no-embedding", action="store_true", help="skip the hybrid scorer")
    args = ap.parse_args(argv)
    tok = default_tokenizer()
    by_id = {s.gold.hotpot_id: s for s in load_sessions(args.sessions, tok)}
    dev = [by_id[i] for i in load_splits()["dev"]]
    hybrid = None
    if not args.no_embedding:
        hybrid = ScoringParams().build(get_settings().CACHE_DIR).relevance
    rows = retention_rows(dev, tok, hybrid) + json_rows(dev, tok)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
