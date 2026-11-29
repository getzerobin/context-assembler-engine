"""Supporting-fact recall, HotpotQA EM/F1, token, cost and latency metrics.

EM/F1 follow the official HotpotQA evaluation script (``hotpot_evaluate_v1.py``): lower-case,
strip punctuation and the articles a/an/the, collapse whitespace; F1 over whitespace tokens,
and the special rule that yes/no/noanswer only match exactly.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from assembler.schema import Action, AssemblyResult

# answer quality (official HotpotQA normalisation)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1(prediction: str, gold: str) -> float:
    pred, ref = normalize_answer(prediction), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (pred in special or ref in special) and pred != ref:
        return 0.0
    p_toks, r_toks = pred.split(), ref.split()
    common = Counter(p_toks) & Counter(r_toks)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p_toks), same / len(r_toks)
    return 2 * precision * recall / (precision + recall)


# context quality


def included_ids(result: AssemblyResult) -> set[str]:
    return {d.item_id for d in result.decisions if d.action is not Action.dropped}


def paragraph_recall(result: AssemblyResult, gold_doc_ids: Sequence[str]) -> float:
    """Share of gold supporting paragraphs present in the final context (kept or
    compressed)."""
    inc = included_ids(result)
    return sum(g in inc for g in gold_doc_ids) / len(gold_doc_ids) if gold_doc_ids else 1.0


def _norm(text: str) -> str:
    return " ".join(text.split())


def sentence_recall(result: AssemblyResult, supporting_sentences: Sequence[str]) -> float:
    """Share of the gold supporting *sentences* that appear verbatim in the prompt. Stricter
    than paragraph recall: it also charges compression that cut the evidence out."""
    if not supporting_sentences:
        return 1.0
    prompt = _norm(result.prompt_text)
    return sum(_norm(s) in prompt for s in supporting_sentences) / len(supporting_sentences)


def memory_recall(result: AssemblyResult, relevant_memory_ids: Sequence[str]) -> float:
    inc = included_ids(result)
    if not relevant_memory_ids:
        return 1.0
    return sum(m in inc for m in relevant_memory_ids) / len(relevant_memory_ids)


# cost and latency


def cost_usd(prompt_tokens: int, output_tokens: int, price_in: float, price_out: float) -> float:
    """Prices in USD per million tokens."""
    return prompt_tokens / 1e6 * price_in + output_tokens / 1e6 * price_out


def percentile(values: Iterable[float], q: float) -> float:
    v = list(values)
    return float(np.percentile(v, q)) if v else float("nan")
