# Progress log

Milestone entries are appended below in order. Each entry covers what was built, the key design decisions, test evidence and open issues.

## M0 - Repo scaffold (2026-11-24)
- Built the repo layout. Every module has a one-line docstring. Added `pyproject.toml` (pip/setuptools, with extras `hf`, `llm`, `dev`), a Makefile (install/test/lint/data/sessions/eval/serve/ui), `.gitignore`, a placeholder README outline and `assembler/config.py`.
- Decision: `Settings` is a frozen `pydantic-settings` model. Env vars use the bare field names (`MODEL_NAME`, `CONTEXT_WINDOW`, ...). A validator rejects `DEFAULT_OUTPUT_RESERVE >= CONTEXT_WINDOW`, so a bad config fails at startup instead of during assembly. Defaults: `gpt-4o-mini` (has a tiktoken encoding), 128k window, 512 output reserve, `SEED=42`.
- Decision: pytest, hypothesis, pytest-cov and ruff live in the `dev` extra instead of runtime deps. `make install` installs `.[dev,hf,llm]`.
- Evidence: tested on a clean venv (`.venv` deleted). `make install && make test` passes, and `make install` now creates the 3.11 venv when it is missing. `make lint test` passes. Ruff check and format are clean (26 files). Pytest: 25 passed (imports of all 21 modules, settings defaults, env override, frozen, reserve validation).
- Open: the `data`/`sessions`/`eval` make targets point at modules that are still stubs (filled in M2/M6). `make` was installed through winget (ezwinports.make), so a new shell is needed before it is on PATH. Not a git repo yet.

## M1 - Schema and pluggable tokenizer (2026-11-24)
- Built `assembler/tokenizer.py`: a `Tokenizer` protocol, `TiktokenTokenizer`, a lazy `HFTokenizer`, and a `get_tokenizer`/`register_tokenizer` registry. `count()` is LRU-cached and keyed by a 128-bit blake2b digest of the text, which keeps cache memory bounded and is stable across processes. `truncate(keep=head|tail)` re-counts after decoding and trims one id at a time until the result fits. Also built `assembler/schema.py` with the Source/Priority/CompressionMode enums, `ContextItem`, `AssemblyRequest`, `ItemDecision`, `AssemblyResult.manifest()` and `make_item()`.
- Target tokenizer: tiktoken `o200k_base`, the tokenizer of the default `MODEL_NAME=gpt-4o-mini`. It is exact for that model, runs offline after a one-time download, and is fast. `encode_ordinary` is used, so `<|endoftext|>` inside untrusted content is counted as text instead of raising. cl100k and HF models plug in through the registry.
- Decision: counts cannot be faked. A `ContextItem` can only be validated with a tokenizer in the Pydantic validation context (direct `ContextItem(...)` raises), and any caller-supplied `token_count` is recomputed. Items are frozen, so pinned content cannot change. The request rejects items counted by different tokenizers. `AssemblyResult` has a validator that rejects `used > budget` or `used + reserve > window`, so an overflowing result cannot even be constructed.
- Evidence: `make lint test` gives 71 passed. `test_swapping_tokenizer_is_one_argument` changes only the tokenizer argument to `make_item` and gets the exact o200k and cl100k counts (24 vs 27). Counts match tiktoken exactly for o200k and cl100k (unicode, emoji, JSON, special tokens). A Hypothesis test (300 examples) shows truncate never exceeds max for head and tail. Pinned+compressible is rejected. `manifest()` keys match the brief. An AST guard bans `len(x)/n` in `assembler/`, and a grep guard bans `is_gold` there.
- Open: chat-message framing overhead (role tokens, separators) is not counted yet. M5 must count the *rendered* prompt, not the sum of item counts. If the eval LLM is Claude, its tokenizer is not public, so a safety margin or the count-tokens API would be needed.

## M2 - Data sampling and synthetic sessions (2026-11-24)
- Built `eval/make_sessions.py` (`python -m eval.make_sessions --n 600 --seed 42`). It downloads HotpotQA dev/distractor from the HF mirror, pinned to commit `1908d6af`, and verifies it against HF's published sha256 (`c20b638c...`). The original CMU URL no longer resolves. It filters unusable questions, takes a stratified sample, and writes `data/sample_ids.json` and `data/sampling_report.md` (both committed). It builds the sessions into `data/sessions.jsonl` (gitignored, 32 MB, sha256 `1179d00f...`; regenerated in M5 as `69571ee8...` after tool items gained the `json` compression mode) and writes `data/session_stats.md`.
- Sample (proportional allocation, seed 42). The dev split contains **only `hard`** questions, so the level stratum is degenerate (noted in the bias section). 61 questions were filtered out (60 had fewer than 10 paragraphs, 1 had a supporting sentence index out of range).

  | type | level | full dev | full % | usable | sample | sample % |
  |---|---|---:|---:|---:|---:|---:|
  | bridge | hard | 5918 | 79.9 | 5898 | 482 | 80.3 |
  | comparison | hard | 1487 | 20.1 | 1446 | 118 | 19.7 |

- Token stats (o200k_base, 600 sessions). Total: mean 8903, p50 8968, p95 12881, max 15602. By source (mean / p95): system 294/330, history 3020/5032, memory 140/205, retrieval 1294/1829, tool 4136/7534. The share of sessions above each budget is 100% for 1k and 2k, 98.3% for 4k and 62.3% for 8k, so every budget bites on most sessions. The first draft only exceeded 8k in 1.3% of sessions, so I made the history (longer replies) and the tool JSON (tracking events, ticket logs) heavier.
- Decisions:
  - Session `i` uses `Random(seed + i)`, so sessions are independent of each other and of `n`; a test checks that a sample prefix is unchanged.
  - JSONL is canonical (sorted keys, LF), so the same seed gives a byte-identical file; this was checked across two processes and in tests.
  - `load_sessions` recomputes token counts with the tokenizer.
  - The gold labels live in a separate `GoldInfo` block, apart from the request. `is_gold` stays only in eval-only metadata.
  - The search tool output partly duplicates retrieval paragraphs, which is realistic and will exercise duplicate handling later.
- Evidence: `make lint test` gives 86 passed. Done-when items are tests: `test_rerun_gives_identical_file_hash` rebuilds from the committed ids and matches the `sessions.jsonl` sha, and `test_mean_session_exceeds_largest_budget` asserts mean > 8k. `sampling_report.md` now has a step-by-step selection procedure. These cover byte-identical output for the same seed, a different output for a different seed, exactly 2 gold paragraphs, pinned items present and not compressible, source shapes, the entity mention only in an early turn (39% of real sessions, target 0.4), an AST check that `assembler/` does not import eval/service/ui, and, on the real data, that the checksum and committed sample ids reproduce.
- Open: memory "paraphrases" are template wrappers around gold sentences, not true paraphrases, so lexical scorers will find them easily. That is noted as a bias. `sessions.jsonl` stores `model_window=128000` and a placeholder budget of 8000, which the eval overrides per run.

## M3 - Budget allocation (2026-11-24)
- Built `assembler/budget.py`.
  - `compute_available()`: `min(budget, window - reserve) - pinned - margin`. It raises `BudgetError` (when `pinned + margin > budget` or `pinned + reserve + margin > window`) and never drops pinned items.
  - `OutputReservePolicy`: `fixed` or `by_answer_type` (factoid 64, explanation 256, default 512), capped at 25% of the window. An explicit request value overrides it. The decision is recorded in the trace.
  - A deterministic regex `classify_need`. Its similarity function is optional and injected.
  - Three policies in a `POLICIES` registry: `static`, `adaptive` and `global`.
  - `plan_budget()`, which runs the whole stage. It returns a JSON-able trace.
  - Also new: `assembler/template.py` (the ChatML skeleton) and `ScoredItem` in the schema.
- Default shares: static 10/30/15/35/10 (system/history/memory/retrieval/tools). Adaptive uses knowledge 10/15/10/55/10, follow-up 10/45/10/25/10, and mixed is the same as static. Reasoning:
  - Retrieval gets the largest share, because the answer evidence lives there.
  - History is second, because it carries the user's intent and any back-references.
  - Memory stays small, since facts are short and few are relevant.
  - Tools get 10%, because their JSON is token-heavy and mostly noise.
  - The system share covers only *non-pinned* system items, and shares are renormalised over the sources present (pinned items have already been paid for).
  - Adaptive then caps each source at its relevant demand (score ≥ 0.3) and water-fills the leftover by unmet demand. Surplus goes to below-floor items only once every demand is met.
- Decisions:
  - **Budget caps the prompt only; the reserve comes out of the window.** The first draft counted the reserve against the budget (`prompt + reserve <= min(budget, window)`). After review it was switched to match the brief: its example manifest has 3712 used + 512 reserved against a 4000 budget, which is only legal if the budget is prompt-only. Invariants, enforced by the `AssemblyResult` validator and a property test: `used <= budget` and `used + reserve <= window`.
  - **The template margin is measured, not guessed.** The prompt is always `[system, user]`, with sources as sections inside it. The overhead is the rendered empty skeleton (36 tokens for o200k) plus a slack of 1 token per content boundary (40 in total). The slack is needed because BPE is not additive: an experiment over 20k random strings found +1 token at boundaries, and a Hypothesis test now checks `count(rendered) <= contents + margin`.
  - All 600 HotpotQA queries classify as knowledge after two classifier fixes (entities at the sentence start, and relative "that" no longer counting as anaphora). 589 of 600 are factoid, so they get a 64-token reserve.
- Evidence: `make lint test` gives 134 passed. This covers the exact arithmetic, BudgetError, a 300-example property that a prompt filling `available` satisfies both `used <= budget` and `used + reserve <= window`, with one of them tight, and a 400-example property that allocation sums stay ≤ available for all policies. Redistribution never exceeds demand unless all demand is met, and wastes nothing while demand is unmet. Knowledge gives retrieval 2200 / history 600 at 4k, and follow-up gives history 1800 / retrieval 1000. On real sessions the mean available (min–max) is 646 (583–703), 1646, 3646 and 7646 at 1k, 2k, 4k and 8k (pinned about 314, margin 40), with no BudgetError. The reserve no longer eats into small budgets, because the window is 128k.
- Open:
  - The eval never exercises the follow-up path, since HotpotQA is 100% knowledge. It is covered only by unit tests.

## M4 - Scoring (2026-11-24)
- Built `assembler/scoring.py`: utility = `w_rel·relevance + w_rec·recency + w_src·prior` (defaults 0.7/0.2/0.1).
  - Relevance comes from a pluggable `Scorer`: `BM25Scorer` (rank-bm25 with the Lucene IDF, min-max per request), `EmbeddingScorer` (MiniLM, `(cos+1)/2`, sqlite disk cache keyed by `sha256(content)`), `HybridScorer`, and a flag-gated `CrossEncoderScorer` used as an ablation on retrieval only. History is also scored against the last 2 turns.
  - Recency is `exp(-age/half_life)`: age in turns for history and tools, in days for memory, and 1 for retrieval. Priors: tool 0.6 for the current turn and 0.3 otherwise, memory 0.5, retrieval 0.5, history 0.4.
  - Item weight = the rendered `[id] label:` wrapper plus 1 token of slack. Items carry their own labels, so ordering is free.
  - Every policy now carries `scoring: ScoringParams` (scorer, BM25 weight, cross-encoder flag, utility weights, relevance floor per scorer), which `GET /policies` will show.
- Decisions (**all tuning on the 100-question DEV split**; the 500 TEST questions are kept for final M8 reporting; `data/splits.json` is stratified by type, seed 42):
  - **Scorer = hybrid with BM25 weight 0.2.** It won the dev sweep over {0, 0.2, 0.3, 0.5}, using the rule fixed before the run: best MRR, then both-gold@4 (`results/relevance_dev.csv`, within-retrieval ranking).

    | dev, n=100 | gold@2 | gold@4 | both@4 | MRR | floor (z) |
    |---|---:|---:|---:|---:|---:|
    | BM25 | 0.565 | 0.725 | 0.49 | 0.563 | 1.033 |
    | hybrid w=0 (embedding) | 0.655 | 0.810 | **0.65** | 0.618 | 1.267 |
    | **hybrid w=0.2** | **0.705** | 0.795 | 0.61 | **0.633** | 1.202 |
    | hybrid w=0.3 | 0.690 | 0.805 | 0.64 | 0.629 | 1.179 |
    | hybrid w=0.5 | 0.665 | 0.775 | 0.58 | 0.607 | 1.140 |
    | w=0.2 + cross-encoder (ablation) | 0.665 | 0.795 | 0.61 | 0.620 | 0.806 |

    The margins are small. Embedding alone has the best both@4, but only by 4 of 100 questions. The cross-encoder does not help on dev and is about 33× slower (391 vs 12 ms/request), so it stays an ablation.
  - **The relevance floor is now independent of the scorer.** Relevance is z-scored per request (`ScoredItem.relevance`). The adaptive policy's demand counts items with `z ≥ floor`, where the floor is the 75th percentile of distractor-paragraph z-scores on dev, stored per scorer. The old fixed 0.3 on utility meant different things for BM25 and cosine. A policy can still override it explicitly.
  - **Weights kept at 0.7/0.2/0.1; the grid argmax was rejected.** In the first run (hybrid 0.5) the objective was saturated: 64 of 66 points tied at recall@4k = 1.0. The tie-break picked a recency-heavy 0.2/0.7/0.1, which is an artifact: gold is always in retrieval, retrieval recency is fixed at 1, so recency acts as a retrieval bonus. That pick cut relevant-memory recall at 1k from 0.645 to 0.285.
    - Re-run with the new default scorer: all 66 points tie on adaptive gold recall at 1k, 2k and 4k (0.795 / 0.935 / 1.0), and the recency point still collapses memory@1k (0.29).
    - The new argmax, 0.5/0.1/0.4, wins only through the global-policy tie-breaks (gold@1k 0.845 vs 0.81, memory@1k 0.52 vs 0.365). Under adaptive it is +0.03 memory@1k.
    - This is left to the post-M6 re-tune with a harder objective (see Backlog).
  - **Deduplication.** Near-duplicates (MinHash over 3-shingles, 128 universal hashes, threshold 0.8, or embedding cosine ≥ 0.95) are merged only for retrieval, memory and tool items. History gets exact-duplicate removal only (whitespace-normalised), because near-identical chat turns can differ in exactly the detail that matters. Pinned items always win. In 200 sessions this drops 110 history, 11 memory and 7 retrieval items. The history exact duplicates are templated small talk repeated by the generator, a synthetic artifact listed in the README limitations.
  - rank-bm25's Okapi IDF is 0 or negative for any term in at least half of a tiny corpus, so `BM25Scorer` subclasses it with the Lucene IDF. The core never loads a model unless `from_pretrained` or `ScoringParams.build()` is called explicitly.
- Evidence: `make lint test` gives 172 passed. Tests cover: scores in [0,1]; deterministic and independent of input order; z-scores independent of scale; adaptive demand uses z-scored relevance; the floors equal the dev calibration file; history exact-only versus memory near-dup; weights cover the rendered prompt. On the committed 50-question dev fixture both gold paragraphs rank in the top 4 for 70% (BM25) and 74% (hybrid); the floor is 60%.
- Open: the test-split scorer numbers exist from an earlier run, but are deliberately not used for any decision and will be reported once, in M8. The `(cos+1)/2` rescale no longer matters for the floor, but still squeezes embedding utilities towards 0.5.

## M5 - Compression (2026-11-24)
- Built `assembler/compress.py`. A `Compressor` protocol defines `compress(item, target_tokens, query, tokenizer) -> ContextItem`. The new item has id `<id>~<strategy>` and `metadata.compressed_from`, `strategy`, `original_tokens` and `hard_truncated`, and it is never compressible again. Every output is re-counted and hard-truncated as a last resort, so `token_count <= target_tokens` always holds. Pinned and non-compressible inputs raise `AssertionError` (an explicit raise, so it survives `-O`).
  - `TruncateCompressor` cuts head or tail at a sentence boundary, with a `[...]` marker.
  - `ExtractiveCompressor` scores sentences, or lines for JSON, with the same `Scorer` as the utility. It keeps the best in original order and always keeps the title line of a retrieval item.
  - `SummarizeCompressor` folds the oldest N turns into one `Conversation summary` item (`hist-summary-<first>-<last>`, `metadata.summary_of`) via an injected `llm_fn(prompt)`. It caches by `sha256(model|prompt)` as text files in `.cache/summaries`. `FakeLLM` returns the first sentence of each turn.
  - `JSONCompressor` drops null and empty fields, keeps the top-k array elements by relevance in original order (k shrinks from 3 to 1 if needed), and minifies.
  - `CompressionPolicy` defines when to compress, for the packer in M6. A candidate either has relevance z ≥ the scorer's floor but exceeds its remaining source budget, or is a history turn older than K = 10 turns. Strategy: old history → summarise, tool → json, otherwise extractive, then truncate.
- Decisions:
  - Added `CompressionMode.json`. Tool items now declare `[json, extractive, truncate_tail]`, so sessions were regenerated (new sha `69571ee8…`; the ids and the split are unchanged).
  - The summary prompt leaves out the query, so one summary is reused (and cached) across questions in a conversation.
  - The quality study uses the 100 DEV questions (200 gold paragraphs) instead of "200 questions", to keep TEST untouched for M8.
- Evidence: `make lint test` gives 189 passed.
  - Hypothesis (300 random texts, targets 0–120% and all five compressors): `token_count ≤ target`, equal to a real re-count, and deterministic.
  - A 150-example property checks that extractive keeps sentence order.
  - Cache test: the LLM is called once per unique input, even for reordered turns and across a fresh process reading the disk cache.

  Retention (`python -m eval.compression_study`, `results/compression_retention.csv`) is the share of HotpotQA supporting sentences kept verbatim in the 200 DEV gold paragraphs:

  | strategy | 50% target | 25% target | achieved size at 50% |
  |---|---:|---:|---:|
  | extractive, hybrid scorer (default) | **0.496** | **0.164** | 0.36 |
  | extractive, BM25 | 0.480 | **0.164** | 0.36 |
  | truncate_tail (keep head) | 0.364 | 0.096 | 0.29 |
  | truncate_head (keep tail) | 0.216 | 0.072 | 0.39 |
  | summarize (FakeLLM) | 0.020 | 0.000 | 0.14 |

  JSON on the 199 DEV tool outputs: 27% of the original size at a 50% target, and 19% at 25% (20% of those needed the hard-truncate fallback).
- Open:
  - FakeLLM's ~0 is expected (it rewrites text, and retention counts verbatim sentences). The real summariser's cost is answer F1 in M9.
  - Sentence-boundary strategies under-fill the target (about 0.3–0.4 achieved at a 50% target), because paragraphs have only 2–4 sentences.
  - JSON at 25% needs a field-level fallback (drop long string fields) before hard truncation.

## M6 - Packing, ordering, the assembler, baselines (2026-11-24)
- Built the full pipeline. `assemble(request, tokenizer, policy, scorer, compressors, ordering)` runs score → plan budget → pack → order → render, then re-counts the rendered prompt with the tokenizer. While the prompt exceeds `min(budget, window − reserve)`, it drops the lowest-utility non-pinned item (`over_global_budget`) and re-renders. A final explicit check confirms `used ≤ budget` and `used + reserve ≤ window`. Latency is measured with `perf_counter`. Full traces go to a `TraceStore` (bounded LRU, with optional sqlite) under a deterministic `trace_id`.
  - `pack.py` makes three passes. First, a 0/1 knapsack per source quota. Second, valuable items that missed (z ≥ floor) are compressed to the remaining capacity (at least 40 tokens) and re-inserted; with an injected LLM, history older than 10 turns is first folded into cached `Conversation summary` items. Third, one global knapsack plus compression over the pooled leftover.
  - `order.py` provides `arrival`, `relevance_desc` and `edges`.
  - `baselines.py` provides `truncate_oldest` and `arrival_order_fill`. Both share our tokenizer, template, labels, output reserve and recount, and return decisions with reason `included`.
- Packing decisions:
  - Exact DP whenever `n × capacity/16 ≤ 250k`, which is almost always (about 40 items × 500 buckets). Weights are rounded up to 16-token buckets and the capacity rounded down, so a DP answer always fits.
  - The greedy answer is always computed too, and the better of the two in true tokens wins. Greedy is utility per token, with the fix of comparing against the single best item, which guarantees at least ½ of the optimum.
  - Greedy's limits (documented in the module): it favours many small items over one large relevant one, and it can never swap out an earlier pick. The ½ guarantee covers the worst case, not the typical gap.
  - Pinned items are now charged their rendered weight in `plan_budget`.
- Prompt layout: `[system + safety] [memory] [tools] [evidence] [history/summary] [user turn]`, fixed for every ordering strategy.
  - Instructions go first, where they carry most weight.
  - Sections are ordered from most stable to most volatile, so a provider's prefix cache can reuse the longest prefix (the bonus item).
  - The fact block comes before the conversation, and the question comes last.
  - `edges` (lost in the middle): the best evidence goes first, the second-best last and the weakest in the middle. Memory and tools are best-first, history stays chronological, ties break by id.
  - Items carry `[id] label:` prefixes instead of section headers, so every token is inside some item's weight.
- Evidence: `make lint test` gives 225 passed.
  - `test_assemble.py` runs the 5 fixture dev sessions × 1k/2k/4k/8k × 3 policies plus both baselines. It checks that the reported count equals a real re-count, both overflow invariants, that pinned items are present and unaltered, one decision per item, contiguous positions, and that the question comes last.
  - It checks the manifest has the brief's keys, and that `edges` puts the top item first and the second-best last.
  - Hypothesis: on random sessions (120 examples, budgets 60–3000, windows of 600/2k/128k, every policy and ordering, with and without an LLM), output never overflows and is deterministic; a `BudgetError` is raised only when the pinned items cannot fit. The DP equals brute force on bucket-aligned weights, and is always at least ½ of optimal.
  - A template that under-reports its overhead forces the recount loop to drop items, and it still holds the limit. Old history is summarised and the summary is placed before the recent turns.
  - On 100 dev sessions × 4 budgets (static policy): p50 12.8 ms and p95 19.5 ms. The recount loop never had to drop anything, so the planning margins are tight but safe (median 66 tokens unused under the limit). Compression was used on tool (114), history (97) and retrieval (38) items.
- First look (40 dev sessions, BM25 scorer, gold-paragraph recall at 1k/2k/4k):
  - static 0.64/0.88/1.00, adaptive 0.61/0.81/1.00, global 0.61/0.94/1.00;
  - truncate_oldest 0.30/0.71/0.90, arrival_order_fill 0.00/0.03/0.39.
- Open:
  - Adaptive trails static at 1–2k. My guess is that gold paragraphs below the z-floor are not counted as retrieval demand, so leftover tokens flow to tools and history. To investigate in the eval milestone, together with the backlog re-tune.
  - `truncate_oldest` under-fills (740 tokens used at 1k), because it drops a whole oldest prefix by design.

## M7 - Property-based overflow safety (2026-11-24)
- **Writing the properties exposed four real bugs (now fixed, each pinned in `tests/test_regressions.py`). Hypothesis itself then found no counterexample in 7,000 cases:**
  1. **Pinned content was altered.** Rendering `rstrip()`ped each message, which removed trailing whitespace from a pinned user turn. Rendering no longer trims, and `AssemblyResult.spans` records each item's character span, so byte-identity is checked exactly.
  2. **`BudgetError` was raised too early.** The planner's boundary slack could declare "pinned items do not fit" a few tokens early. `assemble()` and the baselines now try a pinned-only render first, and raise only if the real render exceeds the limit.
  3. **Compression targets could not be verified.** `ItemDecision.target_tokens` now records the allotted target, and the validator enforces `final ≤ target`.
  4. **A non-pinned `user_turn` was silently dropped.** The schema now requires `user_turn` items to be pinned.
- Built `tests/test_properties.py`: 6 properties × 2 tokenizers (tiktoken `o200k_base`, HF `gpt2`), plus both baselines, at `max_examples=500` and no deadline.
  - `st_item()` mixes `st.text()`, realistic sentences and adversarial strings: emoji and ZWJ sequences, CJK, unbroken runs of up to 3,000 characters, whitespace and `\r\n` runs, `<|endoftext|>` / `<|im_start|>` / `<|im_end|>`, `{content}` / `{role}`, NUL, combining marks, ligatures, random nested JSON for tools, and int or datetime `created_at`.
  - `st_request()` draws 0–60 scored items plus 1–3 pinned ones, a log-uniform window in [512, 1M], budget in [256, window], reserve in [0, window/2], and a random policy, ordering, seed and LLM on/off.
  - Property 5 also draws from a compression-biased `st_compression_request()`.
  - `tests/test_regressions.py` pins counterexamples as `@example`s; `make properties` prints the statistics; `make test-fast` runs 50 examples per property.
- Evidence: `make lint test` gives 243 passed (10 min 38 s; the 14 property tests take most of it).
  - Hypothesis found **no counterexample in 7,000 generated cases**.
  - `tests/test_regressions.py` pins the four design-found breakers, under both tokenizers: trailing whitespace, braces in content, special-token text, and empty pinned items.
  - Coverage events (property 1, o200k / gpt2): outcome ok 80% / 76%; genuine BudgetError 15% / 19% (adversarial pinned content up to 3k characters); summary item in the prompt 11% / 9%; pinned-only fallback 0.2% / 0.4%.
  - With the biased strategy, property 5 compressed at least one item in 26% / 22% of cases (about 120 / 100 cases); without it, only about 1–3%.

  Statistics summary (`pytest tests/test_properties.py --hypothesis-show-statistics`, generate phase):

  | property | o200k_base | hf:gpt2 |
  |---|---|---|
  | 1 no_overflow | 500 pass, 0 fail, 26 invalid, 30.0 s | 500 pass, 0 fail, 27 invalid, 42.4 s |
  | 2 pinned_invariant | 500 / 0 / 35, 31.5 s | 500 / 0 / 33, 35.4 s |
  | 3 determinism | 500 / 0 / 20, 34.0 s | 500 / 0 / 33, 41.2 s |
  | 4 decisions_complete | 500 / 0 / 25, 35.5 s | 500 / 0 / 22, 37.5 s |
  | 5 compression_bound | 500 / 0 / 26, 43.6 s | 500 / 0 / 38, 116.9 s |
  | 6 baselines: arrival_order_fill | 500 / 0 / 23, 32.4 s | 500 / 0 / 22, 30.0 s |
  | 6 baselines: truncate_oldest | 500 / 0 / 37, 32.2 s | 500 / 0 / 27, 36.9 s |

  "Invalid" cases are Hypothesis-internal: drafts that went over the recursive JSON `max_leaves` or a dict-key uniqueness filter and were discarded, not failures. All tests stopped at `max_examples=500`. Typical runtime is about 1–90 ms per example, mostly data generation.
- Follow-ups (after review):
  - **Hypothesis profiles** in `tests/conftest.py`: `ci` (500 derandomized examples, no deadline) is used by `make test`, and `dev` (50) by `make test-fast`; both are selected via `HYPOTHESIS_PROFILE`.
  - **Determinism with the shipped hybrid scorer** (30 examples × 2 tokenizers). Run A embeds into a fresh disk cache, run B is a new scorer reading it back, run C reuses A's memory: all three are identical. I also made the encoder round-trip vectors through float32 in memory as well as on disk, so a vector computed now and one read back later are bit-identical. The property passed even without that change, so the fix is preventive.
  - **Property 7, no wasted space.** Every candidate dropped as `low_utility`, `over_source_budget` or `over_global_budget` costs more than the real unused tokens. The packer alone did not guarantee this: the planner's margins and the 16-token DP buckets leave real tokens free (median 66 at M6). A new `top_up` step after the final recount offers that leftover to the dropped candidates, best first, re-rendering and re-counting each time. Per-source quotas therefore set *priority*, never waste. Excluded by design: duplicates, and turns folded into a summary. Items added this way get reason `fills_leftover`.
  - After the follow-ups, `make lint test` (profile `ci`) gives **254 passed in 7 min 07 s**: ruff check and format are clean (40 files).
- Backlog cleared before M8:
  - **Follow-up slice.** 102 of 600 sessions (17%; 15 dev, 87 test) are follow-ups. The question names a gold entity, that entity becomes the topic of the most recent history exchange (it replaces the last exchange, so history stays at 10–40 messages), and the question is rewritten with a pronoun, for example "Carlos Salazar Lomelín is the CEO of…" becomes "They are the CEO of…". They are tagged `gold.session_type="follow_up"`. `gold.type` stays the HotpotQA type, because the sample and the split are stratified on it. The original question, entity and setup turn ids are kept. The decision uses its own RNG stream (`Random("follow-up:{seed}:{i}")`), so other sessions keep identical content. Regenerating twice gives the same sha256 (`df6d88e7…`), and `splits.json` is byte-identical.
  - **Recalibration.** The changed dev queries required re-running the relevance report. Hybrid with weight 0.2 still wins (MRR 0.610). The floors moved: BM25 1.109, embedding 1.332, hybrid 1.277, cross-encoder 0.925.
  - **Weight re-tune with the real pipeline.** `tune_weights.py` now runs `assemble()` itself, replaying cached scoring per weight vector. The objective, fixed before running, is adaptive gold recall@1k plus relevant-memory recall@1k on DEV. The rule, also fixed beforehand, was to switch only if the paired bootstrap 95% CI of (best − default) excludes 0.
    - Result: relevance-only (1.0, 0.0, 0.0) scored 0.915 against 0.870 for 0.7/0.2/0.1, a difference of +0.045 with CI [+0.005, +0.085]. **Default switched to (1.0, 0.0, 0.0).**
    - Caveats: the lower bound is barely positive. Most of the gain is memory recall (0.230 vs 0.195). HotpotQA has no recency signal, so the follow-up slice in the M8 results is the check that recency is not needed.
    - The grid also exposed that **adaptive keeps only about 20% of relevant memory at 1k, against about 65% for static**. Adaptive's knowledge shares give memory 10%, and memory facts rarely clear the z-floor. To analyse in M8, not tuned away here.
- Open:
  - `make test` (profile `ci`) is slow; use `make test-fast` (profile `dev`, `HYPOTHESIS_PROFILE=dev`) while iterating.
  - GPT-2 compression runs are the slowest (117 s), because the HF tokenizer counts more slowly than tiktoken.
  - Properties 1–7 use the offline BM25 scorer. The shipped hybrid scorer is covered only by the 30-example determinism property, not by the overflow, pinned or compression properties.

## M8 - Evaluation: quality versus budget (2026-11-25; F1 completed 2026-11-27, see the M9 entry)
- **Built.**
  - `eval/run_eval.py` runs every (question, budget, method). Methods are our 3 policies, the 2 baselines and 2 anchors built from gold in `eval/`: `oracle` (pinned items plus exactly the gold paragraphs) and `no_context` (pinned only).
    - Options: `--anchor-budgets`, a seeded `--sample N` stratified by question type × session type, and `--llm-cache`.
    - It logs LLM progress with an ETA. It is resumable, because every answer is cached on disk under sha256(model | max_tokens | messages).
  - `eval/report.py` builds `RESULTS.md`: tables, percentile-bootstrap 95% CIs over questions (2,000 resamples, seed 42), paired differences against `truncate_oldest`, and slices. `eval/plots.py` draws quality versus budget with CI bands, a validated categorical palette and direct labels.
- **Decision: no paid API, so local answering.**
  - The answering model is `qwen2.5:3b-instruct` via Ollama (temperature 0, seed 42, `num_predict` = output reserve, fixed `num_ctx` = 10,240), through `OllamaChat` in `eval/llm.py`.
  - The assembler counts with the matching HF tokenizer `hf:Qwen/Qwen2.5-3B-Instruct`. Ollama gets the assembler's ChatML render in **raw mode**, so the model sees the exact counted string.
  - Proof: a test shows the render equals Qwen's own `apply_chat_template` output. Ollama's `prompt_eval_count` equalled `used_tokens` on **40/40** live calls (it reports the full prompt even when the KV cache is reused).
  - Each request's `model_window` is set to `num_ctx`, and `evaluate()` refuses any prompt plus reserve that would exceed it (Ollama would truncate silently).
- **Decision: the cost metric is hypothetical.** `hyp_usd_per_1k_if_hosted` prices the same prompt tokens plus 12 output tokens at gpt-4o-mini list prices ($0.15 / $0.60 per MTok, hard-coded and to be checked before relying on it). It is labelled hypothetical in the code, the tables and RESULTS.md.
- **Decision: the eval is split, because inference is CPU/iGPU-local.**
  - CPU-only timing (Intel Core Ultra 5 235U): one DEV question × 20 combinations took 696 s for 15 unique calls (5 were cache hits for identical prompts). The full 10,000-call grid would take about 125 h.
  - **iGPU test.** Ollama already had `OLLAMA_VULKAN=true`, but it drops integrated GPUs by default (log: "dropping integrated GPU; to enable, set OLLAMA_IGPU_ENABLE=1").
    - Set **`OLLAMA_IGPU_ENABLE=1`** as a user env var (`[Environment]::SetEnvironmentVariable('OLLAMA_IGPU_ENABLE','1','User')`) and restarted the Ollama app. The log now shows `library=Vulkan ... "Intel(R) Graphics" type=iGPU total="8.8 GiB"`.
    - The same question took **197 s against 696 s (3.5×)**, with identical answers on all 20 calls. Kept.
    - **To revert:** `[Environment]::SetEnvironmentVariable('OLLAMA_IGPU_ENABLE',$null,'User')`, then quit Ollama from the tray (or `Stop-Process -Name 'ollama app','ollama'`) and start it again.
  - (a) **Context quality on all 500 TEST questions** × 4 budgets × 7 methods, with no LLM: 14,000 assemblies in 166 s.
  - (b) **EM/F1 on a stratified 100-question TEST subset** (100 rather than 60 because the GPU gave ≥ 2×). Methods: adaptive, static, truncate_oldest and arrival_order_fill at 1k/2k/4k/8k, plus oracle and no_context at 4k. `global` is dropped from the LLM run. That is 1,800 calls, estimated at about 5–6 h. It was launched detached on 2026-11-25 (log `results/m8_f1_run.log`); re-running the same command resumes from the cache.
- **The first F1 launch stalled; relaunched 2026-11-26 13:02.**
  - The first run answered 100 calls by 21:54, then only 2 more by 04:39, and none after. Free RAM was 0.4 GB of 15.5. The iGPU borrows system memory, so under memory pressure inference crawls instead of failing. The background watcher was also killed for low memory.
  - After a reboot the run was relaunched (the old log is kept as `results/m8_f1_run_stalled_2026-11-25.log`), resuming from the 102 cached answers with these changes:
    - **LLM timeout 180 s, at most 2 retries.** Every timeout or error is logged with the question id, budget and method (`CALL_LABEL`).
    - **Calls go budget by budget** (1k, 2k, 4k with oracle/no-context, then 8k), so a stopped run has complete small-budget cells.
    - **`rows.csv` is checkpointed** every 20 calls.
    - **A fallback rule enforced inside the run** (`--stop-at 2026-11-26T21:00 --deadline-budgets 1000 2000 4000`): if 1k–4k are not finished by 21:00, the run stops. RESULTS.md is then built from the cached answers with n per cell, and 8k F1 becomes recall-only (`eval.report --f1-budgets 1000 2000 4000`).
    - **The run stops after 3 consecutive failed calls**, instead of marking the rest as failures.
  - Progress: `python -m eval.progress` reads the log and file times only.
  - Free RAM at launch was only about 0.6–0.9 GB, because Chrome and VS Code were still resident.
- **Second stall, and the 1k–4k F1 cells are complete (2026-11-27).**
  - The relaunched run finished 1k, 2k and 4k (1,400 answers), then hung during 8k at 100/400. The last log line was at 19:09 on 11-26, a 180 s timeout on an adaptive 8k call. The laptop went into Modern Standby at 03:34 and woke at 10:27. It had **not** been rebooted since 11-26 10:37, so the process was still alive but stuck. I killed it. All 1,443 cache files parsed, and `rows.csv` was intact (1,800 rows). Stopping between calls never leaves a partial answer file.
  - **Memory cause, measured:** about 0.4 GB was available. The main users were Ollama's `llama-server` (about 4.5 GB private, including the iGPU's share), the Claude Code session (about 2 GB), VS Code (1.8 GB) and Edge (1.3 GB). The kernel nonpaged pool was 1.2 GB, so this is not a driver leak. (I first misread the en-IN-grouped counter `1,27,65,22,496` as 12.8 GB; it is 1.28 GB.)
  - **Mitigation:** close the IDE and browser and do a real restart (not sleep) before long runs. `eval.progress` now prints the nonpaged pool next to free RAM (`eval/sysmem.py`).
  - **The main cause turned out to be the Ollama server itself.** `llama-server` grows by about **0.1 GB per answer**: 3.87 → 4.27 GB over 4 answers, measured just after a reload. The model is 2.3 GB, yet the server reached 6.8 GB about an hour after it started. Only one model was loaded (`/api/ps`), at a fixed `num_ctx` of 10,240. I suspect the iGPU/Vulkan path, but have not verified it. With the IDE and browser closed there is about 0.7–1.0 GB of headroom after a reload, so the free-RAM guard (below 1.0 GB for 3 calls in a row) stopped M9 three times, after roughly 6–13 new calls each.
  - **Mitigation: a preventive Ollama reset** (`eval.llm.reset_ollama`). Between calls, it runs `ollama stop qwen2.5:3b-instruct`, waits until `/api/ps` no longer lists the model, and logs `[reset] <reason>: ... free RAM <before> -> <after>`. The next call reloads the model in a few seconds. Answers are unaffected: temperature 0, the same seed and options, and cached answers are reused. One manual reset raised free RAM from 1.4 to 7.2 GB.
    - Resets happen after each M9 phase, every 100 new calls during 8k (`--reset-every`), and **on low RAM** (`--reset-on-low-ram`). When free RAM first reads below 1.0 GB, the run resets instead of counting toward a stop, and it stops only if RAM stays low for 3 calls after the reset.
    - A failed reset is logged and the run continues.
    - Tests: `test_preventive_reset_every_n_new_calls_between_calls`, `test_low_ram_resets_first_and_stops_only_if_ram_stays_low` and `test_reset_ollama_logs_free_ram_before_and_after`. `tests/test_eval.py` gives 18 passed.
  - **Bug fixed: summary cache key.** `eval.llm.summarizer_fn` returned a function without a `.name`, so `SummarizeCompressor` keyed every model's summaries as `"llm"`. A dry run had written 69 empty summaries under the keys a real qwen run would read. They were deleted, the key now includes the model name, and `test_summary_cache_key_includes_the_model` covers it.
  - **Gotcha:** PowerShell 5.1's `*>` writes UTF-16 logs, which `eval.progress` cannot parse. The run chain (`results/m9_then_8k.ps1`) redirects through `cmd` instead.
  - `RESULTS.md` was rebuilt with F1 at 1k/2k/4k (n=100), and the stale `RESULTS_snapshot.md` (n=35) was deleted. Headline: both of our policies beat `truncate_oldest` at every budget, and every paired CI excludes 0. Static F1 is 0.490 / 0.569 / 0.553 at 1k / 2k / 4k, against 0.434 / 0.534 / 0.585 for adaptive and 0.279 / 0.428 / 0.437 for `truncate_oldest`. Static leads adaptive at 1k–2k, adaptive leads at 4k, and on the follow-up slice adaptive leads at both 1k and 4k (n=17).
- **Evidence (recall, n=500; full table in RESULTS.md).** Gold-paragraph recall at 1k/2k/4k/8k:
  - adaptive 0.627 / 0.843 / 0.982 / 0.984
  - static 0.564 / 0.837 / 0.981 / 0.984
  - global 0.337 / 0.822 / 0.981 / 0.984
  - truncate_oldest 0.286 / 0.703 / 0.858 / 0.992
  - arrival_order_fill 0.000 / 0.011 / 0.377 / 0.999

  Other results:
  - Memory recall at 1k: adaptive 0.20, static 0.58, global 0.86, truncate_oldest 0.00. This is the evidence-versus-memory trade-off flagged in M7.
  - Assembly p50: 14–20 ms (ours) against 2–11 ms (baselines); p95 under 80 ms.
  - The 8k gap of our policies against the baselines (0.984 against 0.99+) is near-duplicate gold paragraph pairs in 16/500 questions. Dedup keeps one and records the other as `duplicate`. Supporting-sentence recall is 1.000.
  - Follow-ups (n=87): adaptive 0.61 at 1k against 0.23 for truncate_oldest.
  - New tests: Ollama raw payload, num_ctx guard, Qwen template equality, stratified subsample, anchors. All pass (counts are in the M10 entry, which ran the suite).
- **Open / next.**
  - F1/EM table, F1-vs-budget plot and F1 slices go into RESULTS.md and this entry when run (b) finishes.
  - The setup-turn retention for follow-ups is not measured by recall; F1 on that slice (n≈17 in the subset) is the only signal.
  - **M9 plan (about 5 h of LLM time):**
    - Ordering probe: 30 TEST questions at 4k, with the gold paragraphs placed at the start, middle or end of the evidence block and everything else fixed. That is 90 calls.
    - Compression ablation: 30 questions at 1k, with compression on, off, and extractive-only versus truncate. About 90 calls.
    - Both have recall-only versions on all 500 (sentence recall under each setting).
    - Budget: about 180 calls at roughly 10–35 s on the iGPU, well under 5 h. The rest goes to the real summariser (qwen) on old history for the 1k ablation if time remains.

## M10 - Service (2026-11-25; built while the M8 F1 run is going, M9 not started)
- **Built.** `service/api.py` provides `create_app(tokenizer, scorer_factory, trace_store)` plus a module-level `app` (`make serve`).
  - `POST /assemble` returns the prompt (messages and flat text) and the brief's manifest (`trace_id`, `budget`, `used`, `reserved_output`, `included[id, source, tokens, score, action]`, `dropped[id, reason, score]`), plus `per_source_tokens`, `latency_ms`, tokenizer, policy and ordering.
  - `GET /policies` lists the policies with their default params and descriptions, the orderings, and the defaults.
  - `GET /traces/{id}` returns the full trace (404 if unknown or evicted). There is also `GET /healthz`.
  - Configuration: `MODEL_NAME` (tokenizer), `ASSEMBLER_SCORER=default|bm25`, `ASSEMBLER_LAZY=1`, and `TRACE_DB` (sqlite persistence). The README has a usage section.
- **Decisions.**
  - **The server counts every token.** The wire schema `ItemIn` has no `token_count` and forbids extra fields, so a client cannot under-report an item. Items go through `make_item`, so the schema rules apply: the `user_turn` must be pinned, and pinned items cannot be compressible.
  - **The service never calls an LLM.** Summarisation needs an injected `llm_fn` and is disabled; extractive, truncate and JSON compression run locally. This matches the rule that the core never calls the network.
  - **Unknown `policy_params` are rejected with 422.** The policy models silently ignore extra fields, so a typo like `share` instead of `shares` would otherwise run the defaults without telling anyone.
  - **Errors** are 422 with the first validation message. A request whose pinned items cannot fit gets `{"error": "pinned_items_do_not_fit"}`, not a 500.
  - **The scorer loads at start-up** (FastAPI lifespan). Measured on a live uvicorn: the first request took **25.6 s** when loaded lazily (MiniLM load), and **0.31 s** with the start-up load (the server takes about 10 s to boot). Later requests take 0.24 s end to end; assembly itself is 88 ms on a cold session.
- **Bug found and fixed.** `TraceStore` defines `__len__`, so an **empty store is falsy**. `trace_store or TraceStore()` silently replaced a caller's (sqlite-backed) store with a new in-memory one, which would have lost traces on restart. It now uses `is None`, with a regression test (`test_empty_trace_store_is_not_replaced`).
- **Evidence.** `tests/test_service.py` (22 tests, FastAPI TestClient, fixture sessions, offline BM25 scorer):
  - 3 policies × 3 budgets: `used ≤ budget`, `used` equals a re-count of the returned prompt, every input item appears exactly once in included ∪ dropped, the manifest keys match the brief, and the question comes last.
  - Determinism: the same body gives the same `trace_id` and prompt, and the trace round-trips through `GET /traces`.
  - sqlite traces survive a new store on the same file.
  - Rejections: `token_count`, an unpinned user turn, unknown policy/ordering/params, budget 0, and pinned items that do not fit.
  - `include_prompt=false`, and the scorer is built once at start-up.
  - Smoke test on a live uvicorn: `/healthz`, `/policies`, `/assemble` and `/traces/{id}` all return 200.
  - `make lint test-fast` gives **281 passed** (4 min 53 s). Full `make lint test` (profile `ci`) also gives **281 passed** (23 min 34 s, slowed because it shared the CPU with the F1 run).
- **Open.**
  - No auth or rate limiting (local tool).
  - Traces hold full item content, so a shared deployment would need retention and redaction rules.
  - The in-memory LRU holds 2,000 traces.
  - Requests are not size-capped; FastAPI's defaults apply.

## M9 - Ablations: evidence order, compression, summaries; M8 F1 completed (2026-11-27)
- **Built.**
  - `eval/ablations.py` (`run --which order compress summary`, `recall`, `diff`, `report`) writes `results/ablations.md`. It uses the M8 machinery: the disk LLM cache, 180 s timeouts, the free-RAM guard and Ollama resets. Comparisons are paired, with a bootstrap 95% CI and an exact sign test. Hand-written conclusions live in `results/m9/note_*.md` and are included in the report.
    - Ordering probe: `GoldPlacement` moves only the gold pair to the start, middle or end of the evidence block. Same kept items in 30/30 questions at 4k.
    - Compression ablation: 30 questions at 1k, plus recall on all 500.
    - Summary test: 30 follow-up questions at 2k.
    - A manifest diff (no LLM) of truncate vs extractive.
  - M8 8k F1 on a fixed 50-question paired subset (`eval/pick_8k_subset.py` → `data/f1_8k_ids.json`).
  - `eval/report.py --f1-extra` merges the 8k rows: the extra file replaces the main file's rows at its budgets. `make report` passes it.
- **Results.**
  - **F1 vs `truncate_oldest`** (paired, every CI excludes 0):
    - static +0.211 / +0.141 / +0.116 / +0.107
    - adaptive +0.155 / +0.105 / +0.148 / +0.150 (at 1k / 2k / 4k / 8k)
    - At 4k adaptive scores 0.585, against 0.626 for the oracle.
  - **Adaptive − static:** −0.056 / −0.036 / +0.032 / +0.043. No CI excludes 0; the sign flips at 4k, consistent with adaptive trading memory facts for evidence at small budgets.
  - **8k:** recall saturates for every method, yet adaptive − truncate_oldest is +0.150. Layout (3.4k tokens of tool output, arrival order) separates the methods there, not evidence.
  - **Ordering:** edges 0.606, middle 0.579, end 0.556, start 0.515. No significant difference, and no lost-in-the-middle effect inside a 10-paragraph block.
  - **Compression at 1k:** extractive 0.505, summary 0.483, drop-only 0.464, truncate 0.379. Truncate − extractive = −0.126 [−0.240, −0.033], 0 wins / 6 losses, p = 0.031.
    - The manifest diff shows why. Truncate keeps head-cut tool JSON (20/21 fragments invalid, +39 tokens per question), which displaces 35 memory facts and 15 history turns; retrieval is identical.
  - **Summaries:** used in 10/30 prompts, F1 −0.012 [−0.083, 0.053], EM identical. The latest exchange already names the entity (30/30).
- **Decisions.**
  - Keep `edges` and extractive/JSON compression as defaults.
  - Summarisation stays off by default: no measured gain, and one LLM call per span.
  - Enabling summarisation reshuffles the kept raw turns even when no summary is chosen (23/30 kept sets differ). Any summary A/B must account for this; it is documented in `results/m9/note_summary.md`.
  - The next policy change to try is a memory floor in adaptive.
- **Bugs and run issues.**
  - The summary cache key ignored the model name (fixed: `summarizer_fn` sets `fn.name`, with a test).
  - llama-server grows about 0.1 GB per answer. Fixed with resets after phases, every 100 calls during 8k, and on low RAM, each logged with free RAM before and after.
  - Two clean `low_ram` stops in the summary test were caused by Chrome (up to 8.6 GB); unloading the model freed nothing. Closing Chrome fixed it, and the resume came from the cache with nothing lost.
  - Modern Standby paused the 8k run twice (one call hung 50 min, then succeeded on retry). Standby on AC power is now off.
  - Logs go through `cmd /c` redirection (PowerShell `*>` writes UTF-16).
- **Evidence.**
  - 8k: 200/200 calls, 0 failed. Summary test: 60/60 calls, 0 failed.
  - New tests: the low-RAM stop, preventive and low-RAM resets, the guarded summariser, the summary cache key, gold placement, and the report merge.
  - `make lint test` (profile `ci`, no LLM running): lint clean, **291 passed** in 6 min 42 s.
- **Open.**
  - n=30 per ablation and n=50 at 8k detect only large effects.
  - The 8k layout effect is not isolated.
  - The summariser was hardly exercised: summaries appeared in only 3/30 prompts at 1k.

## M11 - Streamlit inspector (2026-11-27)
- **Built.**
  - `ui/inspect_core.py` holds the pure logic, with no Streamlit import. `inspect_session(session, budget, method, tok, scorer, ordering)` runs one session through a policy (adaptive, static, global) or a baseline (truncate_oldest, arrival_order_fill) and returns:
    - per-source tokens plus a `template` overhead segment, so the bar sums exactly to the tokens used;
    - prompt segments in position order, taken from the result's spans;
    - the included manifest;
    - dropped items with their reason and a plain-language explanation, gold items first;
    - gold-paragraph, sentence and memory recall;
    - the full trace.
  - `budget_plan_rows` and `plan_summary` read the policy's budget plan from the trace (reserve, pinned, margin, quota vs used, and the classified need with its cues, shares, demand, redistribution and floor).
  - `ui/app.py` (`make ui`):
    - Sidebar: split, slice, session, budget (preset or custom), method, ordering, and a toggle to compare all methods.
    - Page: headline metrics, a stacked bar of tokens per source (every method at the same budget, with a table view and the budget line), the colour-coded ordered prompt with compressed and gold markers, the budget plan chart and explanation, the dropped table filterable by reason, the manifest and the full trace.
- **Decisions.**
  - **The assembler runs in-process, not through the service.** The page needs the full result (spans, decisions, plan trace) and must work offline; the service stays the shipping interface.
  - **The UI never calls an LLM.** Summarisation is off, as in the service.
  - **Gold labels are display-only.** They are attached after assembly, so the assembler never sees them; that rule is already enforced by a test.
  - **Colour follows the source in a fixed order** (categorical slots 1–6 of the validated reference palette, with a separate dark-mode set). Template overhead is grey, and the bar has a table view, so colour is never the only cue.
  - A budget smaller than the pinned items shows the assembler's own error ("pinned items alone render to 356 > limit 300"), not a traceback.
- **Evidence.**
  - `tests/test_ui.py` (14 tests): for every method at 1k and 4k, the bar sums to `used <= budget`; every candidate appears exactly once in included ∪ dropped; segments are the prompt's own text in order; and the question comes last. Also covered: gold labels with dropped gold listed first, plan vs no plan (baselines), determinism, filters, and rejection of unknown names.
  - Headless `streamlit.testing` smoke run (BM25 scorer, real 600 sessions): first render 12.8 s, no exceptions. Exercised 1k/4k/custom budgets, a policy and a baseline, DEV follow-ups and the compare toggle off.
  - `make lint test` (profile `ci`, 2026-11-29): ruff check and format clean, **305 passed** in 15 min 29 s (on battery; 291 before M11 plus the 14 inspector tests).
- **Open.**
  - Not checked visually in a browser this session (Chrome was closed to free RAM for the LLM runs). Layout and label collisions still need a look at `make ui`.
  - With the default scorer, the first load pays for the MiniLM model and tokenizing 600 sessions (cached per process).

## Backlog
- (cleared before M8; see the end of the M7 entry)

## M12 - Inspector playground (2026-12-18)

- **Built.** A Playground tab in `ui/app.py`: question, system prompt and an editable table of items (id, source, role, content, created_at, compressible), prefilled with the README France example or loaded from the sidebar's session; budget, policy, ordering, output reserve and token counter. "Assemble" shows used/budget/reserved, tokens per source, the exact rendered prompt (copyable) and every item's action, reason and score, optionally side by side with `truncate_oldest`. "Ask the model" sends the exact prompt to `ollama:qwen2.5:3b-instruct` (temperature 0, max tokens = reserve) through `eval.llm`'s client and disk cache. Logic lives in `ui/inspect_core.py` (`playground_body`, `rows_from_session`, `run_playground`, `ask_model`).
- **Decision: one request path.** `POST /assemble`'s body (build items with server-side counts, schema rules, policy params, `pinned_items_do_not_fit`) moved to `service/core.py` (`build_request`, `run_assembly`, `AssembleError`); the endpoint and the playground both call it, so the playground cannot drift from the service. Table token counts are never read. `ask_model` never raises: low free RAM (< 1.5 GB, skipped for cached answers), a prompt + reserve over Ollama's `num_ctx`, a render that differs from `prompt_text`, or a failed call come back as a message.
- **Display fixes.** The tokens-per-source y axis lost method names to Streamlit's chart theme (`labelOverlap`, `labelFlush`, `labelLimit=100`); the axis now turns those off. The dropped-items "why" column wraps: Streamlit's grid wraps text only when `row_height` > 64 px, so those tables use 68.
- **Evidence.** `make test-fast`: 316 passed (9 new playground tests: table to body, ignored token counts, the same prompt over HTTP and in-process for every policy, validation errors, session round trip, exact prompt sent to Ollama, cache, never raising). Headless `AppTest` run: assemble, compare, the error path and load-from-session all work; a live ask answered "Paris is the capital of France." with Ollama's prompt tokens = ours (222 = 222, Qwen tokenizer).
- **Open.** `make lint` fails only on README.md's Python snippet: this ruff version also formats Markdown code blocks (not touched here). The y-axis fix is checked in the chart spec, not yet by eye in a browser.

## M12.1 - Playground document upload (2026-12-21)
- Built: an "Add documents from files" box in the Playground: `.txt`/`.md`/`.pdf` files become compressible `retrieval` rows, one per chunk (`ui/inspect_core.py`: `read_document`, `chunk_text`, `document_rows`), optionally replacing the table's existing retrieval rows.
- Decision: chunk on paragraphs, then sentences, then token windows, sized by the selected tokenizer (default 200 tokens), so the engine can keep the relevant part of a long document instead of dropping or truncating it whole.
- Evidence: 7 new tests (chunks fit and keep every character, ids unique across repeat uploads, read errors, an uploaded doc assembles with the relevant chunk kept); `make test-fast` 323 passed; ruff clean; headless AppTest renders with no exceptions.
- Open: PDFs need the optional `pypdf` extra (`pip install -e .[pdf]`; pypdf 7.4.2 installed in .venv, checked on a generated text PDF); scanned PDFs have no text layer. AppTest cannot drive `st.file_uploader`, so the upload click itself was not tested end to end.

## M12.2 - Playground auto system prompt (2026-12-21)
- Built: an "Auto system prompt" toggle in the Playground; `auto_system_prompt(rows, question, titles)` in `ui/inspect_core.py` names the uploaded documents (title = first line of the file, via `document_title`), lists only the kinds of context present in the table, and fits the answer length to the question (how/why/explain -> up to three sentences, else one or two). Uploading a document turns it on; turning it off restores the hand-written prompt.
- Decision: fixed rules, not an LLM call, so the prompt is instant, deterministic, costs no RAM and is visible before Assemble; the generated text is what gets pinned as the system item.
- Evidence: 3 new tests (titles and stems, prompt follows documents/context/question, prompt is the rendered system message); headless AppTest with the user's 5-page PDF: toggle switches on after upload, prompt names the document and changes with the question; `make test-fast` 326 passed; ruff clean.
- Open: the question only changes the answer-length rule; a model-written prompt (per question) would adapt more but costs a model call per assemble.

## M12.3 - "Ask your documents" as the main tab (2026-12-21)
- Built: the Playground is now the first tab, "Ask your documents", laid out as 1. Add your documents (files are chunked into the table as soon as they are chosen; removing a file removes its rows; the first file replaces the example, the last removal restores it), 2. Ask a question (one primary "Ask" = assemble + answer, plus "Build prompt only"), then the answer, kept/left-out parts and the exact prompt. Table, system prompt and settings moved into collapsed expanders; the HotpotQA tab is "Research inspector" and its sidebar starts collapsed.
- Decision: keep the uploader in sync with the table (via the uploader's file ids, building on the table's last edits) instead of a separate "Add to table" click, which users missed.
- Evidence: headless AppTest with the user's PDF: upload -> 21 chunks, example removed, auto system prompt on; "Build prompt only" keeps the Severe-band chunk (966/1000 tokens); "Ask" shows the low-memory warning without crashing; remove/re-add works. `make test-fast` 326 passed; ruff clean.
- Open: no unit tests for the Streamlit-only upload sync (AppTest cannot drive st.file_uploader; checked with a patched uploader). Public hosting not done: "Ask" depends on a local Ollama.

## M12.4 - Hugging Face Space packaging (2026-12-21)
- Built: `deploy/hf_space/` (Dockerfile, start.sh, Space README card, .streamlit config) and `make_space.py`, which stages the Space folder (app packages, sessions, fixtures; 40 files, 31.6 MB) for `hf upload`.
- Decision: one Docker Space running both Ollama (qwen2.5:3b-instruct, the model the app answers with) and Streamlit, so "Ask" works for visitors on the free CPU tier; models are downloaded at build time; CPU-only torch keeps the image small; XSRF is off because Spaces embed the app in an iframe, which otherwise breaks uploads.
- Evidence: tests/test_deploy.py (2 tests: every Dockerfile COPY source is staged, no caches, LF line endings, refuses to stage inside the project). The image itself has not been built yet (it builds on Hugging Face; too heavy for this laptop's free RAM).
- Open: not uploaded: on 2026-12-21 Hugging Face refused to create the Space (402: Docker Spaces on free CPU now need a PRO subscription). Kept for a PRO account; the free route is M12.5. Answers on 2 shared vCPUs take about 30-60 s, and concurrent visitors queue.

## M12.5 - Streamlit Community Cloud readiness (2026-12-21)
- Built: `ui/requirements.txt` (lean: no torch, transformers or Ollama); the app falls back to BM25 scoring when sentence-transformers is missing, offers Qwen token counting only when transformers is installed, and when no Ollama answers (`model_available`, checked every 30 s) shows a single "Build prompt" button and says model answers are off online.
- Decision: free hosting without the model (user's choice after the Hugging Face 402) rather than a paid model API; prompt building, uploads and the inspector are the parts that work for every visitor.
- Evidence: fresh Python 3.11 venv with only ui/requirements.txt and Ollama unreachable: headless run of upload (21 chunks), Build prompt (980/1000 tokens, the CI-formula chunk kept), no Ask button, no exceptions; `make test-fast` 328 passed; ruff clean.
- Open: online scores use BM25 only (the evaluated default is hybrid BM25 + MiniLM), and only the 5 fixture sessions are on GitHub (data/sessions.jsonl is gitignored). Deploying needs the user's Streamlit account.

## M12.6 - Research inspector in plain language (2026-12-21)
- Built: the inspector now opens with the question and correct answer (marked grading-only), three plain metrics (context available, fits in the prompt, evidence kept "k of n") and a coloured verdict; a "How do the methods compare?" table with plain method names and one-line descriptions; "What was left out, and why" with evidence first. Latency, recalls, token chart, budget plan, reason codes, manifest and trace moved into "Details for researchers". Sidebar: test case and budget first, filters and ordering in expanders, help text on every control.
- Decision: one headline number (evidence pieces kept, from the eval-only gold labels) instead of three recall percentages, because "2 of 4" is readable without knowing the metrics; the recalls stay in the details.
- Evidence: 5 new tests (evidence counts match the gold labels, verdict level per method at three budgets); headless AppTest on the user's case ("chinese ritual" question, budget 1000): 9,830 tokens available, 992 of 1,000 used, evidence 2 of 4 with the warning; the comparison shows fixed shares keeping 4 of 4. `make test-fast` 333 passed; ruff clean.
- Open: not pushed yet (the Streamlit app deploys from the getzerobin branch).

## M12.7 - One "Ask" with a step-by-step account (2026-12-21)
- Built: the three buttons (Ask / Build prompt only / Ask the model about this prompt) are now one "Ask" (or "Build prompt" when no model is reachable), with a live status box while it works and a numbered "What happened" list beside the answer: collect the context, rank it (naming the scorer), fit it into the budget (pinned tokens, kept/shortened/left out, prompt size, answer reserve), ask the model (time, cache, or why it was not asked). "Only build the prompt" moved to Settings. `pipeline_steps` in ui/inspect_core.py builds the list.
- Decision: one action plus an honest account of each step, because the user could not tell what the separate buttons did; the model step always says why it was skipped or failed (low memory, offline, prompt-only).
- Evidence: 1 new test (step numbers match the result; done/skipped/failed; simple methods say they do not score); headless run with the user's PDF: 21 chunks, kept 5 / left out 16, 976-token prompt, model step "failed: free memory 1.0 GB". `make test-fast` 334 passed; ruff clean.
- Open: none for the flow; the Research inspector is now shown only where data/sessions.jsonl exists (local research use) or SHOW_INSPECTOR=1, so the hosted app is the single 'Ask your documents' page (checked headlessly in both modes, in the clean hosted-like venv too).
