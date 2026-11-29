### Why truncate loses to extractive at 1k (manifest diff, no LLM)

Source: `python -m eval.ablations diff` → `compress_diff_rows.csv` (30 questions × 2 methods × source) and
`compress_diff_items.csv` (93 item decisions that differ).

**Hypothesis:** "truncate loses because raw-truncated tool JSON is worse than JSON-aware compression."
**Verdict: partly supported. The main cause is the budget the truncated tool output takes from other
sources, not how the truncated JSON reads.**

- **Retrieval is the same in both conditions:** 102 paragraphs kept and 5 compressed per method, about
  310 tokens per question each. Compression mode does not explain the F1 gap through evidence.
- **Tool output:** truncate keeps a head-cut fragment of 21 tool items, and 20 of those fragments are
  invalid JSON. Extractive compresses only 10, all valid JSON, and drops 11 that truncate kept as
  fragments. That puts truncate at 114 tool tokens per question against 75 (+39).
- **What those tokens displace:** under truncate, 35 fewer memory facts (141 vs 176 kept; 49 vs 65 tokens
  per question) and 15 fewer history turns (74 vs 89). Among the differing decisions, 38 memory items and
  20 history turns are dropped by truncate but kept by extractive; only 3 and 5 go the other way.
- **The 6 questions where truncate loses** (0 wins; sign test p = 0.031):
  - 4 of 6: truncate keeps a JSON fragment of 84–129 tokens that extractive drops, and extractive uses the
    room for 2–4 memory facts and 1–2 history turns. In one case the answer changes from "Dutch" to
    "British", and in another from a correct description to an unrelated one.
  - 1: truncate kept only 6 tokens of a retrieval paragraph, against 31 for extractive.
  - 1: a formatting difference ("Yes, Chad Gray was…" vs "Yes."), not a content one.
- **Conclusion:** at 1k, keeping a head-cut fragment of every tool output is a poor use of budget.
  Extractive or JSON compression either keeps the output short and valid or lets the dropper discard it.
  We can't tell whether invalid JSON also confuses the model, because no question had the same budget
  split with only the JSON validity differing.
