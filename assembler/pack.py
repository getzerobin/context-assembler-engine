"""Knapsack packing of scored items into the token budget.

Pipeline stage: ... allocate, rank, compress, **pack**, order.

Three passes, each a 0/1 knapsack (value = utility, weight = the item's rendered token cost):

1. **Per-source pass.** Inside each source's quota (from the budget policy) choose the subset
   with the highest total utility. History turns older than ``K`` turns are first folded into
   "Conversation summary" items when an LLM summariser is available.
2. **Compression step.** Valuable items (normalised relevance above the floor) that did not
   fit are compressed to the source's remaining capacity, if at least ``min_useful`` tokens
   remain, and re-inserted.
3. **Global pass.** The tokens every source left unused (including what bucketing wasted)
   form one pool; one more knapsack runs over all remaining candidates, followed by one more
   compression attempt for the best leftover valuable items. With the ``global`` policy
   (no quotas) only this pass runs, with the whole ``available`` budget.

Every candidate ends up with a decision and a reason (see :class:`PackResult`).

Solver (:func:`knapsack`)
-------------------------
*Exact DP* when ``n * capacity_units <= dp_limit``. Weights are bucketed into 16-token units
(``ceil``) and the capacity is ``floor(capacity / 16)``, so every DP solution really fits; the
price is up to 15 tokens of rounding per item, which is why the greedy answer is computed too
and the better one (in true tokens) is kept. Otherwise *greedy* by utility per token, with the
classic fix: compare the greedy set with the single most valuable item that fits and take the
better. That guarantees at least half of the optimum.

Limits of greedy: utility/token favours many small items over one large, highly relevant one
(a 600-token gold paragraph loses to six 100-token chat turns with slightly lower utility
each), and once an item does not fit it cannot "swap out" an earlier pick to make room. The
best-single-item check fixes the worst case (factor 1/2) but not the typical gap; the DP has
neither problem, which is why it is used whenever the instance is small enough (it nearly
always is: ~40 items x 8k/16 = 20k cells).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from assembler.budget import BUDGETED_SOURCES, BudgetPlan
from assembler.compress import CompressionPolicy, Compressor, SummarizeCompressor
from assembler.schema import CompressionMode, ContextItem, DecisionReason, ScoredItem, Source
from assembler.scoring import Scoring
from assembler.template import item_weight
from assembler.tokenizer import Tokenizer

UNIT = 16  # tokens per DP bucket
DP_LIMIT = 250_000  # max n * capacity_units for the exact DP
MIN_USEFUL = 40  # never compress an item below this many tokens of content


# the solver


@dataclass(frozen=True)
class KnapsackResult:
    chosen: list[int]  # indices into the input, ascending
    value: float
    weight: int
    method: Literal["dp", "greedy", "greedy_best_single", "empty"]


def _greedy(items: Sequence[ScoredItem], capacity: int) -> KnapsackResult:
    order = sorted(
        (i for i, si in enumerate(items) if si.score > 0),
        key=lambda i: (-(items[i].score / max(items[i].weight, 1)), items[i].item.id),
    )
    chosen, used, value = [], 0, 0.0
    for i in order:
        if used + items[i].weight <= capacity:
            chosen.append(i)
            used += items[i].weight
            value += items[i].score
    fits = [i for i, si in enumerate(items) if si.weight <= capacity and si.score > 0]
    if fits:
        best = max(fits, key=lambda i: (items[i].score, -items[i].weight, items[i].item.id))
        if items[best].score > value:
            return KnapsackResult([best], items[best].score, items[best].weight,
                                  "greedy_best_single")  # fmt: skip
    return KnapsackResult(sorted(chosen), value, used, "greedy")


def _dp(items: Sequence[ScoredItem], capacity: int, unit: int) -> KnapsackResult:
    cap = capacity // unit
    idx = [i for i, si in enumerate(items) if si.score > 0 and si.weight <= capacity]
    w = [math.ceil(items[i].weight / unit) for i in idx]
    best = [0.0] * (cap + 1)
    take = [[False] * (cap + 1) for _ in idx]
    for k, i in enumerate(idx):
        v = items[i].score
        for c in range(cap, w[k] - 1, -1):
            cand = best[c - w[k]] + v
            if cand > best[c] + 1e-12:
                best[c] = cand
                take[k][c] = True
    chosen, c = [], cap
    for k in range(len(idx) - 1, -1, -1):
        if take[k][c]:
            chosen.append(idx[k])
            c -= w[k]
    chosen.sort()
    return KnapsackResult(chosen, sum(items[i].score for i in chosen),
                          sum(items[i].weight for i in chosen), "dp")  # fmt: skip


def knapsack(
    items: Sequence[ScoredItem], capacity: int, unit: int = UNIT, dp_limit: int = DP_LIMIT
) -> KnapsackResult:
    """0/1 knapsack, value = ``score`` and weight = ``weight``. Never exceeds ``capacity``.
    Exact (bucketed) DP when small enough, else greedy with the best-single-item fix; the
    better of DP and greedy (in true tokens) is returned. Items with zero utility are never
    chosen. Deterministic: ties are broken by item id."""
    if capacity <= 0 or not items:
        return KnapsackResult([], 0.0, 0, "empty")
    greedy = _greedy(items, capacity)
    if len(items) * (capacity // unit) <= dp_limit and capacity >= unit:
        dp = _dp(items, capacity, unit)
        if dp.value >= greedy.value - 1e-12:
            return dp
    return greedy


# packing


@dataclass
class Packed:
    """An item in the final selection. ``item`` is what gets rendered (possibly a compressed
    copy or a summary); ``original`` is the candidate it came from."""

    item: ContextItem
    original: ContextItem
    score: float
    weight: int
    stage: Literal["source", "compress", "global", "global_compress", "summary"]
    replaces: tuple[str, ...] = ()  # summaries: the history turns they stand for
    target: int | None = None  # compressed: the content-token target it was given

    @property
    def compressed(self) -> bool:
        return self.item.id != self.original.id


@dataclass
class PackResult:
    selected: list[Packed]
    dropped: dict[str, DecisionReason]  # original item id -> why it is not in the prompt
    scores: dict[str, float]  # original item id -> utility
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def used(self) -> int:
        return sum(p.weight for p in self.selected)


def _take(si: ScoredItem, summaries: Mapping[str, tuple[ContextItem, ...]], stage: str) -> Packed:
    turns = summaries.get(si.item.id)
    if turns is not None:
        return Packed(si.item, si.item, si.score, si.weight, "summary", tuple(t.id for t in turns))
    return Packed(si.item, si.item, si.score, si.weight, stage)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Packer:
    tokenizer: Tokenizer
    compressors: Mapping[CompressionMode, Compressor] = field(default_factory=dict)
    policy: CompressionPolicy = field(default_factory=CompressionPolicy)
    min_useful: int = MIN_USEFUL
    unit: int = UNIT
    dp_limit: int = DP_LIMIT

    # helpers

    def _compress(self, si: ScoredItem, capacity: int, query: str, now: int) -> Packed | None:
        """Compress ``si`` so its rendered weight fits ``capacity``; None if not useful."""
        mode = self.policy.strategy_for(si.item, now)
        if mode is CompressionMode.summarize:  # single turns are truncated; batches summarised
            mode = next((m for m in (CompressionMode.truncate_tail, CompressionMode.extractive)
                         if m in si.item.compression_modes), None)  # fmt: skip
        comp = self.compressors.get(mode) if mode is not None else None
        if comp is None:
            return None
        overhead = item_weight(self.tokenizer, si.item, "")
        target = capacity - overhead
        if target < self.min_useful or target >= si.item.token_count:
            return None
        out = comp.compress(si.item, target, query, self.tokenizer)
        if not out.content or out.token_count >= si.item.token_count:
            return None
        w = item_weight(self.tokenizer, out)
        if w > capacity:
            return None
        return Packed(out, si.item, si.score, w, "compress", target=target)

    def _summaries(
        self, history: list[ScoredItem], now: int
    ) -> tuple[list[ScoredItem], dict[str, tuple[ContextItem, ...]]]:
        """Fold old history turns into summary items (batches of the oldest N), if an LLM
        summariser is available. Returns the new candidate list and summary -> turns."""
        comp = self.compressors.get(CompressionMode.summarize)
        if not isinstance(comp, SummarizeCompressor):
            return history, {}
        old = sorted(
            (si for si in history
             if si.item.compressible and CompressionMode.summarize in si.item.compression_modes
             and self.policy.is_old_history(si.item, now)),
            key=lambda si: (si.item.created_at, si.item.id),
        )  # fmt: skip
        if not old:
            return history, {}
        out = [si for si in history if si not in old]
        groups: dict[str, tuple[ContextItem, ...]] = {}
        b = self.policy.summarize_batch
        for start in range(0, len(old), b):
            batch = old[start : start + b]
            turns = [si.item for si in batch]
            # target independent of the budget, so one cached summary serves every budget
            target = max(self.min_useful, min(256, sum(t.token_count for t in turns) // 4))
            summary = comp.summarize_turns(turns, target, self.tokenizer)
            rel = [si.relevance for si in batch if si.relevance is not None]
            out.append(ScoredItem(summary, max(si.score for si in batch),
                                  item_weight(self.tokenizer, summary),
                                  max(rel) if rel else None))  # fmt: skip
            groups[summary.id] = tuple(turns)
        return out, groups

    # the three passes

    def pack(self, scoring: Scoring, plan: BudgetPlan, query: str, now_turn: int) -> PackResult:
        by_source = {s: list(v) for s, v in scoring.by_source.items()}
        scores = {si.item.id: si.score for v in by_source.values() for si in v}
        for dup in scoring.duplicates:
            scores.setdefault(dup, scoring.breakdown[dup].utility)
        dropped: dict[str, DecisionReason] = {
            d: DecisionReason.duplicate for d in scoring.duplicates
        }
        summaries: dict[str, tuple[ContextItem, ...]] = {}
        if Source.history in by_source:
            by_source[Source.history], summaries = self._summaries(
                by_source[Source.history], now_turn
            )
        selected: list[Packed] = []
        trace: dict[str, Any] = {"per_source": {}, "global": {}, "summaries": {
            k: [t.id for t in v] for k, v in summaries.items()}}  # fmt: skip
        quotas = plan.allocation.per_source if plan.allocation.enforce_quotas else {}
        remaining: dict[Source, list[ScoredItem]] = {}

        # 1 + 2: per-source knapsack, then compression into the source's leftover
        for src in BUDGETED_SOURCES:
            cands = by_source.get(src, [])
            if not cands:
                continue
            if not plan.allocation.enforce_quotas:
                remaining[src] = cands
                continue
            cap = quotas.get(src, 0)
            res = knapsack(cands, cap, self.unit, self.dp_limit)
            chosen = set(res.chosen)
            used = res.weight
            for i in res.chosen:
                si = cands[i]
                selected.append(_take(si, summaries, "source"))
            rest = [si for i, si in enumerate(cands) if i not in chosen]
            compressed = 0
            for si in sorted(rest, key=lambda s: (-s.score, s.item.id)):
                if si.item.id in summaries or not self.policy.is_candidate(
                    si, cap - used, now_turn
                ):
                    continue
                p = self._compress(si, cap - used, query, now_turn)
                if p is not None:
                    selected.append(p)
                    used += p.weight
                    compressed += 1
            done = {p.original.id for p in selected}
            remaining[src] = [si for si in rest if si.item.id not in done]
            trace["per_source"][src.value] = {
                "quota": cap, "used": used, "method": res.method,
                "chosen": len(res.chosen), "compressed": compressed,
            }  # fmt: skip

        # 3: one global knapsack over everything left, with the pooled leftover
        pool = plan.available - sum(p.weight for p in selected)
        cands = sorted((si for v in remaining.values() for si in v), key=lambda s: s.item.id)
        res = knapsack(cands, pool, self.unit, self.dp_limit)
        for i in res.chosen:
            si = cands[i]
            selected.append(_take(si, summaries, "global"))
        left = pool - res.weight
        chosen_ids = {cands[i].item.id for i in res.chosen}
        rest = [si for si in cands if si.item.id not in chosen_ids]
        compressed = 0
        for si in sorted(rest, key=lambda s: (-s.score, s.item.id)):
            if si.item.id in summaries or not self.policy.is_valuable(si):
                continue
            p = self._compress(si, left, query, now_turn)
            if p is not None:
                p.stage = "global_compress"
                selected.append(p)
                left -= p.weight
                compressed += 1
        trace["global"] = {"pool": pool, "used": pool - left, "method": res.method,
                           "chosen": len(res.chosen), "compressed": compressed}  # fmt: skip
        assert sum(p.weight for p in selected) <= plan.available, "packer exceeded available"

        # reasons for everything that did not make it
        in_prompt = {p.original.id for p in selected}
        for p in selected:
            for turn_id in p.replaces:
                dropped[turn_id] = DecisionReason.compressed_to_fit
        for si in (si for v in by_source.values() for si in v):
            iid = si.item.id
            if iid in in_prompt or iid in dropped:
                continue
            if iid in summaries:  # an unselected summary: its turns were not offered alone
                for t in summaries[iid]:
                    dropped[t.id] = (DecisionReason.over_source_budget
                                     if plan.allocation.enforce_quotas
                                     else DecisionReason.over_global_budget)  # fmt: skip
                continue
            if not self.policy.is_valuable(si):
                dropped[iid] = DecisionReason.low_utility
            elif plan.allocation.enforce_quotas:
                dropped[iid] = DecisionReason.over_source_budget
            else:
                dropped[iid] = DecisionReason.over_global_budget
        for turns in summaries.values():
            for t in turns:
                scores.setdefault(t.id, scoring.breakdown[t.id].utility)
        for sid in summaries:
            scores.pop(sid, None)
        return PackResult(selected, dropped, scores, trace)
