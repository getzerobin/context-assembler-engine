"""Pick the fixed, paired 50-question subset for 8k F1 (one-off; output is committed).

    python -m eval.pick_8k_subset   # -> data/f1_8k_ids.json

From the 100-question M8 F1 subset: first every question already answered at 8k by *all*
four methods (no LLM time is wasted), then a seeded fill (Random(42)) per stratum
(question type x session type) towards the 100's proportions (largest remainder), so the
50 keep roughly the subset's mix. The same 50 ids are used for every method (paired).
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROWS = Path("results/m8_f1/rows.csv")
OUT = Path("data/f1_8k_ids.json")
N, SEED = 50, 42
METHODS_8K = {"adaptive", "static", "truncate_oldest", "arrival_order_fill"}


def main() -> int:
    with ROWS.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    order = list(dict.fromkeys(r["hotpot_id"] for r in rows))  # split order
    stratum = {r["hotpot_id"]: f"{r['qtype']}/{r['session_type']}" for r in rows}
    done = defaultdict(set)
    for r in rows:
        if r["budget"] == "8000" and r["f1"] != "":
            done[r["hotpot_id"]].add(r["method"])
    answered = [i for i in order if done[i] >= METHODS_8K]
    chosen = set(answered[:N])
    sizes = Counter(stratum[i] for i in order)
    quota = {k: N * v / len(order) for k, v in sizes.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - take[k]), k))[: N - sum(take.values())]:
        take[k] += 1
    have = Counter(stratum[i] for i in chosen)
    rng = random.Random(SEED)
    for k in sorted(take):  # fill each stratum up to its quota
        pool = [i for i in order if stratum[i] == k and i not in chosen]
        chosen |= set(rng.sample(pool, max(0, min(len(pool), take[k] - have[k]))))
    if len(chosen) < N:  # strata already over quota: fill the rest at random
        pool = [i for i in order if i not in chosen]
        chosen |= set(rng.sample(pool, N - len(chosen)))
    ids = [i for i in order if i in chosen]
    OUT.write_text(json.dumps(ids, indent=1) + "\n", encoding="utf-8")
    print(f"{len(ids)} ids -> {OUT}; already answered at 8k: {len(answered)}; "
          f"mix {dict(Counter(stratum[i] for i in ids))} vs 100: {dict(sizes)}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
