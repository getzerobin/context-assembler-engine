# Walkthrough: a 10-minute demo and likely questions

Numbers are from `RESULTS.md` and `results/ablations.md` (TEST split; DEV was used for all
tuning).

## Before the call

```bash
make serve   # terminal 1: FastAPI on :8000 (loads the scorer at start-up, ~10 s)
make ui      # terminal 2: Streamlit on http://localhost:8501
```

Have `RESULTS.md` and `results/f1_vs_budget.png` open in a tab.

## Demo script (10 minutes)

**0:00–1:00 · The problem.** "A support agent's context routinely exceeds the window. Today the
team truncates from the top, which silently drops instructions and evidence. This component
sits between the agent and the model: under a hard token budget it decides what is included,
compressed, dropped and in what order, and it explains every decision."

**1:00–4:00 · Inspector, one session (UI).**
1. Sidebar: split **test**, slice **all**, a bridge session (any TEST session where `truncate_oldest` loses gold at 1k), budget **1000**, policy
   **adaptive**, *Compare all methods* on.
2. Read the headline metrics: *Used / budget* (just under 1,000), *Reserved output* (64, a factoid
   answer), gold paragraphs kept.
3. **Stacked bar.** Every method at the same budget. Point at `truncate_oldest`: it spends the budget on the newest history. `arrival_order_fill` runs out of budget before it reaches the documents. Ours spends most of the
   budget on retrieval, because the question was classified as a knowledge question. The
   `template` segment is chat-template overhead, so the bar sums exactly to the tokens used.
4. **Budget plan.** Classified need *knowledge* (with the cues), the shares (retrieval 55%), quota
   vs used per source, and the relevance floor. "The quotas set priority, not waste: unused
   quota is redistributed, and anything that still fits after the final recount is topped up."
5. **Ordered prompt.** System and safety first, then memory, tools, evidence, history, and the
   question last. In the evidence block the best item comes first and the second best last (the
   `edges` order). Gold paragraphs are badged. Gold labels are eval-only; the assembler never
   reads them.
6. **Dropped items.** Filter by reason: `low_utility`, `over_source_budget`, `duplicate`.
   Dropped gold items are listed first.
7. Change the budget to **4000**: everything gold is kept. Switch to **truncate_oldest**: there is
   no budget plan, just a fixed order until full.

**4:00–5:00 · Service.** In the docs at `http://localhost:8000/docs`, run `POST /assemble`. Show
the manifest (`trace_id`, `budget`, `used`, `reserved_output`, `included[]`, `dropped[]` with
reasons), then `GET /traces/{trace_id}` for the full trace. "The server counts every token
itself; a client-supplied `token_count` is rejected."

**5:00–8:00 · Results.**
- **Recall (all 500, no LLM).** Adaptive keeps **0.63** of the gold paragraphs at 1k, against
  **0.29** for `truncate_oldest` (0.84 vs 0.70 at 2k, 0.98 vs 0.86 at 4k). At 8k every method keeps
  ≥ 0.98: saturation.
- **Answer F1 (qwen2.5:3b, 100 questions; 8k on a fixed 50).** Both policies beat
  `truncate_oldest` at every budget: static +0.21/+0.14/+0.12/+0.11, adaptive
  +0.16/+0.10/+0.15/+0.15, and every 95% CI excludes 0. At 4k adaptive is at **0.585**, against the
  oracle's **0.626** and **0.183** with no context.
- **The unifying insight.** Adaptive minus static flips sign with budget (−0.06, −0.04, +0.03,
  +0.04). At 1k adaptive keeps more gold (0.63 vs 0.56) but crowds out memory (0.20 vs 0.58 of the
  relevant facts kept). The same crowd-out explains why truncate loses in the compression ablation.
  Next step: a memory floor.
- **8k.** Equal evidence (recall 0.99–1.00), yet adaptive beats `truncate_oldest` by **+0.15**
  [+0.05, +0.26]. What differs is the whole-prompt layout, not the evidence.

**8:00–9:00 · Ablations (M9).**
- **Ordering:** no lost-in-the-middle effect inside the evidence block (n=30, nothing
  significant).
- **Compression at 1k:** extractive beats truncate by 0.126 F1, with 0 wins and 6 losses for
  truncate (p = 0.031). Its head-cut tool JSON (20/21 fragments invalid) takes 39 extra tokens per
  question, displacing memory facts and recent turns.
- **Summaries:** no effect on follow-ups; the latest exchange already names the entity.

**9:00–10:00 · Safety and limits.** No overflow: an invariant enforced in three places and
checked by a Hypothesis suite of 7 properties × 2 tokenizers with 500 examples each. Writing the
properties found 4 real bugs. Limits: a 3B local model, n=100 (50 at 8k, 30 per ablation), and
template-generated sessions.

## Likely questions and crisp answers

**1. What exactly does `budget` mean?**
It caps the *prompt*. The output reserve comes out of the *window*:
`limit = min(budget, window − reserve)`. The brief's example (3712 used, 512 reserved, budget 4000)
is only legal under this reading: 3712 ≤ 4000 for the prompt, and 3712 + 512 ≤ window. An early
draft charged the reserve against the budget, and I changed it. The reserve is chosen by answer
type (factoid 64, explanation 256, default 512, capped at 25% of the window), and an explicit
request value overrides it. If the pinned items alone do not fit, the assembler raises
`BudgetError` instead of cutting a pinned item.

**2. How do you know it can never overflow?**
The invariant is enforced three ways:
- by construction: DP weights round up to 16-token buckets and capacity rounds down;
- by a validator that refuses to build a result with `used > budget` or `used + reserve > window`;
- by a final render-and-recount loop that drops the lowest-utility non-pinned item while over.

Hypothesis tests 7 properties (no overflow, pinned items byte-identical, determinism, one decision
per item, compression ≤ target, no wasted space, determinism with the real scorer) on 2
tokenizers and both baselines, with 500 derandomized examples each. The inputs include emoji/ZWJ,
CJK, special-token text and windows from 512 to 1M.

**3. Did the property tests find anything?** Four real bugs, each now pinned in
`tests/test_regressions.py`:
1. Rendering `rstrip()`ped messages, which altered a pinned user turn.
2. `BudgetError` fired a few tokens early because of the planner's boundary slack. The assembler
   now tries the real pinned-only render first.
3. Compression targets were unverifiable. The target is now recorded and validated.
4. A non-pinned user turn could be silently dropped. The schema now requires it to be pinned.

**4. How were the scoring weights chosen, and why was the first grid rejected?**
- **The rejected grid.** The 66-point grid was saturated: 64 points tied at recall@4k = 1.0, and
  the tie-break picked a recency-heavy 0.2/0.7/0.1. That was an artifact. Gold is always a
  retrieval item, and retrieval recency is constant, so "recency" acted as a retrieval bonus. It
  collapsed memory recall at 1k from 0.645 to 0.285.
- **The re-tune** used the real pipeline, a harder objective (gold recall@1k plus relevant-memory
  recall@1k on DEV) and a switch rule fixed in advance (switch only if the paired-bootstrap CI
  excludes 0). Relevance-only won, +0.045 [+0.005, +0.085]. The margin is thin, and the follow-up
  slice is the check that recency isn't needed.

**5. How did you keep DEV and TEST apart?**
600 questions, sampled stratified by (type, level) with seed 42 and sha256-pinned data, then split
into DEV 100 and TEST 500, stratified by type. All tuning ran on DEV only: scorer choice, BM25
weight, relevance floors, utility weights, compression settings. No setting was chosen by looking at TEST numbers. The
F1 subset (100) and the 8k subset (50) are fixed id lists committed in `data/`, chosen by seed
before scoring. When the follow-up rewrite changed 15 DEV questions, the scorer sweep was re-run
on DEV and the floors recalibrated; TEST was not touched.

**6. Static or adaptive: which is better?**
It depends on the budget, and the reason is memory crowd-out. Adaptive shifts budget to retrieval
for knowledge questions. At 1k that keeps more gold (0.63 vs 0.56) but drops relevant memory facts
(0.20 vs 0.58 kept), and on answers static is slightly ahead (−0.06, CI includes 0). From 4k up
there is room for both, and adaptive leads (+0.03 at 4k, +0.04 at 8k). None of these differences
is significant alone, but the sign flips exactly where the recall data predicts it should. The
same mechanism explains the compression result: whatever wastes budget pushes out memory first.
The fix I'd try next is a memory floor in adaptive at small budgets.

**7. Does compression help? Why report two recall metrics?**
Paragraph recall counts an item as kept by id, even when compressed. Sentence recall checks that
the gold supporting sentences survive verbatim. On all 500 at 1k:
- compression raises paragraph recall (drop-only 0.597 → extractive 0.627, truncate 0.632) but
  not sentence recall (0.661 → 0.651 / 0.639), because squeezing a paragraph in can cut out the
  supporting sentence;
- it also costs memory recall (0.417 → 0.204).

On answers (n=30), extractive 0.505 vs drop-only 0.464 is not significant; truncate (0.379) is
significantly worse.

**8. Why does truncate lose so clearly?**
A manifest diff (no LLM) of truncate vs extractive on the same 30 questions shows identical
retrieval (102 paragraphs kept, 5 compressed in both). The difference is tool output. Truncate keeps
a head-cut fragment of 21 tool outputs, and 20 of them are invalid JSON. That is +39 tokens per
question, which displaces 35 memory facts and 15 history turns. Extractive/JSON compression either
keeps tool output short and valid or lets the dropper discard it. In 4 of truncate's 6 losses,
exactly that swap happened. Whether invalid JSON also confuses the model is not separable here.

**9. Your ordering probe found nothing, but at 8k layout matters. Isn't that a contradiction?**
No. They test different things:
- **The probe** moved only the gold pair inside the evidence block (start, middle, end of about 10
  paragraphs, same items, same surrounding prompt) at 4k. That made no significant difference.
- **At 8k**, the methods differ in whole-prompt layout. `truncate_oldest` keeps 3.4k tokens of tool
  output (ours keeps 1.0–1.3k) and keeps everything in arrival order, so the evidence sits
  mid-prompt among history and tool noise. Ours puts it next to the question.

So position inside a short evidence block doesn't matter for this model, but how much noise
surrounds the block, and where the block sits, does. I didn't isolate which of the two causes the
gap.

**10. Why a 3B local model and these sample sizes?**
No paid API was assumed, so I used `qwen2.5:3b-instruct` on Ollama on a 15.5 GB laptop with an
iGPU, with temperature 0, a disk-cached, resumable answer cache, and budgets exact for that
tokenizer.
- **Speed:** about 1 answer per minute at 8k, and the 1k–4k F1 run took about 6 hours.
- **Sample sizes:** recall on all 500 (no LLM), F1 on a stratified 100, 8k on a fixed paired 50
  (recall shows saturation there), ablations on 30. Paired bootstrap CIs plus sign tests; n=30
  detects only large effects.
- **Memory:** llama-server grows about 0.1 GB per answer, so runs use a free-RAM guard and unload
  the model on low RAM (logged), resuming from the cache.

Absolute F1 is far below a frontier model's; the comparisons are paired, so the relative
conclusions hold.

**11 (bonus). How would the design change at 8k, 128k and 1M?**
- **8k (built for this):** selection is everything. Quotas, relevance, compression and the
  knapsack all matter, and template overhead is a visible share.
- **128k:** most sessions fit, so the constraint becomes cost, latency and attention.
  - Set the budget well below the window.
  - Lay out stable sections first for prefix-cache hits.
  - Scale the DP bucket width with capacity, with greedy plus swaps as the fallback.
  - Count tokens per section instead of re-rendering on every drop.
- **1M:**
  - Use a cheap first stage (BM25/ANN plus a recency window) to pre-select a few hundred
    candidates before exact scoring.
  - Keep history as an incrementally maintained hierarchy of summaries.
  - Move dedup to index time and use incremental counting.
  - Scale up the ordering probe to check that mid-prompt evidence is actually used.
