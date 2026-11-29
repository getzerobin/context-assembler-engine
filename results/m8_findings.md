## Where the assembler wins, where it doesn't, and why

### Context quality (Table 1, all 500 TEST questions)

- **Small budgets are where selection matters, and where we win.** At 1k tokens the adaptive
  policy keeps 0.63 of the gold paragraphs, against 0.29 for `truncate_oldest` (today's
  behaviour) and 0.00 for `arrival_order_fill`. At 2k it is 0.84 against 0.70, and at 4k
  0.98 against 0.86. All gaps are far outside the 95% CIs. The baselines spend the
  budget on whatever is newest (`truncate_oldest`) or first (`arrival_order_fill`). Our
  policies score every item for relevance to the question first.
- **At 8k there is nothing left to win.** Most sessions nearly fit, and every method keeps
  ≥ 0.98 of the gold paragraphs. The baselines are even slightly ahead (0.992 / 0.999
  against 0.984). That gap is deduplication, not a loss: in 16 questions (3.2%) the two
  gold paragraphs are near-duplicates of each other (MinHash ≥ 0.8). Our dedup keeps one,
  and the other is recorded as `duplicate`. Supporting-sentence recall, which checks the
  text and not the id, is 1.000 for all our policies at 8k.
- **`arrival_order_fill` is the worst case, not a strawman.** The retrieved documents arrive
  after a long history and tool outputs, so filling in arrival order runs out of budget
  before reaching them until 8k. This shows how much a "just append" agent loses below its
  window. The ordering of sources in our synthetic sessions decides this baseline's
  result. That is a property of the generator, noted in the README limitations.
- **Policy trade-off: evidence versus memory.** At 1k, adaptive buys its evidence
  advantage with memory. It keeps 0.20 of the relevant memory facts, against 0.58 for
  static and 0.86 for global. HotpotQA questions are classified as knowledge questions,
  so adaptive shifts the memory share to retrieval, and memory facts rarely clear the
  relevance floor (see M7).
  - `global` (one knapsack over everything) has the opposite bias. Short memory facts have
    the best utility per token, so at 1k it fills up on them and keeps only 0.34 of the
    gold paragraphs.
  - `static` sits between the two.
  - Which one is best depends on whether the answer lives in the documents or in memory.
    For HotpotQA it lives in the documents, and Table 2 measures what this does to answers.
- **Follow-up questions do not hurt selection.** On the 87 follow-up sessions, where the
  question uses a pronoun for an entity named earlier, adaptive keeps 0.61 of the gold
  paragraphs at 1k (bridge 0.60, comparison 0.72, standard 0.63). `truncate_oldest` keeps 0.23. The
  relevance-only utility (recency weight 0, chosen on DEV in M7) does not need a recency
  term here. Paragraph recall does not measure whether the setup turn that names the
  entity was kept; that is left to answer F1.
- **Tokens and cost.** At 1k–4k our policies and `arrival_order_fill` fill 96–99% of the budget. At 8k most
  sessions fit, so they use about 6.5k tokens.
  `truncate_oldest` under-fills (761 tokens at 1k, 2,660 at 4k), because it drops a whole
  prefix of the session at the first item that does not fit. It is about 20–30% cheaper
  per request, and much worse.
- **Latency.** Assembly takes about 13–24 ms at p50 and stays under 80 ms at p95 for our
  policies, against 2–11 ms for the baselines. The first assembly of each session is
  slower (adaptive at 1k, which the eval runs first: 49 ms p50). It pays for counting the
  session's items with the Qwen tokenizer and reading their embeddings from disk; later
  assemblies of the same session hit the caches. A service sees this first-request cost
  for every new item.

### Answer quality (Table 2, qwen2.5:3b-instruct, stratified subset)

- **Both our policies beat today's behaviour at every budget.** F1 minus `truncate_oldest`, paired:
  static +0.211 / +0.141 / +0.116 / +0.107 and adaptive +0.155 / +0.105 / +0.148 / +0.150 at
  1k / 2k / 4k / 8k. Every 95% CI excludes 0. At 4k adaptive reaches 0.585, against 0.626 for the oracle
  (gold paragraphs only) and 0.183 with no context.
- **Static vs adaptive is a budget-dependent trade, not a clear winner.** Adaptive minus static, paired:
  −0.056 [−0.145, +0.031] at 1k, −0.036 [−0.105, +0.028] at 2k, +0.032 [−0.013, +0.081] at 4k,
  +0.043 [0.000, +0.101] at 8k (n=50; 4 wins, 0 losses). Every CI includes or touches 0. The direction
  matches Table 1: at 1k adaptive keeps more gold (0.63 vs 0.56) but gives up memory facts (0.20 vs 0.58),
  and static does slightly better on answers. Once the budget covers both (4k+), adaptive is ahead.
  The next thing to try is a memory floor in adaptive, a minimum memory share at small budgets.
- **At 8k, equal evidence, different answers.** Every method keeps 0.99–1.00 of the gold paragraphs on the
  50 questions, yet adaptive scores 0.604 against 0.453 for `truncate_oldest` (+0.150 [+0.052, +0.262]).
  The prompts differ in layout. `truncate_oldest` keeps 3.4k tokens of tool output, against 1.0–1.3k for
  ours, and the baselines keep arrival order, whereas `edges` puts the evidence next to the question. The
  M9 ordering probe found no gold-position effect inside the 10-paragraph evidence block at 4k, so the
  likely cause is the surrounding noise and where the block sits. We did not isolate it.
- **More budget helps less than better selection.** On the same 50 questions, going from 4k to 8k changes
  F1 by +0.046 (adaptive), +0.026 (static) and −0.009 (`truncate_oldest`), and every CI includes 0.
  `arrival_order_fill` is the exception (+0.145 [+0.018, +0.271]), because only at 8k does it reach the
  documents at all.
- **Follow-up slice (n=17).** Adaptive leads at 1k (0.41 vs 0.34 static, 0.14 `truncate_oldest`). The
  slice is too small for a CI-backed claim. The M9 summary test (30 follow-ups at 2k) found the latest
  exchange already names the entity in 30/30 prompts.
- **8k F1 is n=50.** It is a fixed paired subset (`data/f1_8k_ids.json`), and recall at 8k on all 500
  shows saturation (Table 1). The 8k run needed preventive Ollama resets (see the constraints note above).
