# Context Assembler Engine for Long-Running Agents

A library, service and evaluation harness that builds an LLM prompt from candidate context
(system prompt, conversation history, long-term memory, retrieved documents, tool outputs)
under a **hard token budget**. It decides what to include, compress, drop and how to order it,
and it explains every decision.

> Status: engine, evaluation (context quality and answer F1), ablations, service and the
> Streamlit inspector are done. Milestone log: [`PROGRESS.md`](PROGRESS.md).
> Full results: [`RESULTS.md`](RESULTS.md). Ablations: [`results/ablations.md`](results/ablations.md).

## Problem

A long-running support agent accumulates far more context than fits in a prompt. A typical
synthetic session here has about 8.9k tokens of candidates (counted with `o200k_base`): about
3k of history, 4.1k of tool JSON, 1.3k of retrieved documents, a few hundred of system prompt
and memory. The usual fix is to
cut from the top until the prompt fits. That throws away whatever is oldest, which is
often exactly what matters: the documents that hold the answer, or a fact the user stated
twenty turns ago. It keeps the noisy, recent tool dumps.

The assembler treats the prompt as a budgeted selection problem with hard guarantees:

- `used ≤ budget` and `used + reserved_output ≤ model_window`, always, measured by the real
  tokenizer on the **rendered** prompt (never `len(text)/4`);
- pinned items (system prompt, safety rules, current user turn) are always present and
  byte-identical;
- the same input and seed give the same prompt;
- every candidate gets a recorded decision (kept / compressed / dropped + reason + score).

Evaluation: 600 HotpotQA questions wrapped in synthetic agent sessions, budgets of 1k / 2k /
4k / 8k, against two baselines (`truncate_oldest`, `arrival_order_fill`).

## Quickstart

Python 3.11 and `make` (on Windows, Git Bash). Only the two evaluation steps marked **LLM**
need a model; everything else runs offline once the packages and the small embedding and
tokenizer models (MiniLM, Qwen tokenizer, from the Hugging Face hub) are downloaded.

```bash
# 1. Install and test: no LLM, no dataset
make install            # Python 3.11 venv in .venv with all extras
make test-fast          # test suite, Hypothesis profile "dev" (50 examples per property)
make lint test          # ruff + full suite, Hypothesis profile "ci" (500 per property, ~7 min)

# 2. Rebuild RESULTS.md and the plots from the committed result CSVs: no LLM, no dataset
make report             # reads results/m8_recall, m8_f1, m8_f1_8k/rows.csv + results/m8_findings.md

# 3. Service and inspector: no LLM
make serve              # FastAPI on :8000 (docs at /docs)
make ui                 # Streamlit inspector on :8501 (uses 5 fixture sessions until step 4 is run)

# 4. Rebuild the data and re-run the evaluation
make data sessions      # download HotpotQA dev (27 MB, sha256-checked) + build the 600 sessions
make eval-recall        # context quality on all 500 TEST questions, no LLM (~3 min)
make eval-f1            # LLM: EM/F1 with a local model (see "Answering model" below; hours)
python -m eval.ablations run   # LLM: M9 ablations (results/ablations.md via `... report`)
```

`make report` regenerates `RESULTS.md` byte-for-byte from the committed CSVs (the bootstrap
is seeded). The raw HotpotQA file (`data/raw/`), the generated sessions (`data/sessions.jsonl`)
and the caches (`.cache/`: embeddings, LLM answers, summaries) are not committed; step 4
rebuilds them. The sample ids, DEV/TEST split, F1 subsets and sampling report in `data/` are
committed.

Try the service (with `make serve` running):

```bash
curl -s localhost:8000/assemble -H 'content-type: application/json' -d '{
  "budget": 1000, "policy": "adaptive",
  "items": [
    {"id": "sys", "source": "system", "content": "You are a support assistant.", "priority": "pinned"},
    {"id": "mem-1", "source": "memory", "content": "The customer prefers email."},
    {"id": "doc-1", "source": "retrieval", "content": "Paris is the capital of France."},
    {"id": "doc-2", "source": "retrieval", "content": "Bananas are rich in potassium."},
    {"id": "q", "source": "user_turn", "content": "What is the capital of France?",
     "priority": "pinned", "created_at": 99}
  ]}'
```

Use it as a library:

```python
from assembler.assemble import assemble
from assembler.budget import get_policy
from assembler.schema import AssemblyRequest, Priority, Source, make_item
from assembler.tokenizer import get_tokenizer

tok = get_tokenizer("o200k_base")  # or "hf:Qwen/Qwen2.5-3B-Instruct", ...
items = [
    make_item(
        tok,
        id="sys",
        source=Source.system,
        content="You are ...",
        created_at=0,
        priority=Priority.pinned,
    ),
    make_item(tok, id="doc-1", source=Source.retrieval, content="...", created_at=0),
    make_item(
        tok,
        id="q",
        source=Source.user_turn,
        content="Who ...?",
        created_at=99,
        priority=Priority.pinned,
    ),
]
req = AssemblyRequest(
    request_id="r1", query="Who ...?", items=items, model_window=128_000, budget=4000
)
result = assemble(req, tok, get_policy("adaptive"))
result.messages, result.used_tokens, result.manifest()
```

**Answering model (evaluation).** No paid API is needed. EM/F1 use
`qwen2.5:3b-instruct` through [Ollama](https://ollama.com) (`ollama pull qwen2.5:3b-instruct`),
and the assembler counts tokens with the matching `hf:Qwen/Qwen2.5-3B-Instruct` tokenizer, so
budgets are exact for that model. On a laptop with an Intel iGPU, set `OLLAMA_IGPU_ENABLE=1`
before starting Ollama (3.5× faster than CPU here). `openai:<model>` / `anthropic:<model>` are
also supported via `--llm`.

**Constraints note (long local runs).** On a 15.5 GB laptop, Ollama's `llama-server` grows by
about 0.1 GB per answer, and inference crawls once memory runs out. Pass `--min-free-gb 1.0
--reset-on-low-ram` (plus `--reset-every 100` if you like) to `eval.run_eval`. The run
checks free RAM after every call and unloads the model between calls when needed
(`ollama stop`, logged as `[reset]` with free RAM before and after). It stops cleanly only if
RAM stays low, and re-running resumes from the answer cache. Close the IDE and browser first.
Progress: `python -m eval.progress [results/<run>]`. See RESULTS.md, Constraints.

### Service API (`make serve`, docs at http://localhost:8000/docs)

- `POST /assemble` takes `{"items": [...], "budget": 4000, "policy": "adaptive", "ordering": "edges"}`. It returns the prompt (`messages` and `prompt`) and the manifest: `trace_id`, `budget`, `used`, `reserved_output`, `included[]` (id, source, tokens, score, action) and `dropped[]` (id, reason, score).
  - Items carry `id`, `source` (`system`/`history`/`memory`/`retrieval`/`tool`/`user_turn`), `content`, `created_at`, `priority` (`pinned`/`scored`), `compressible`, `compression_modes` and `metadata`.
  - The server counts every token itself; a `token_count` field is rejected. The `user_turn` item must be pinned.
  - Optional fields: `model_window`, `output_reserve`, `policy_params` (validated against `GET /policies`), `query`, `request_id` and `include_prompt`.
  - Errors return 422, for example `{"detail": {"error": "pinned_items_do_not_fit"}}`.
- `GET /policies` lists the policies with their default parameters and the orderings.
- `GET /traces/{trace_id}` returns the full trace: budget plan, packing, every decision, compression and recount.
- Environment variables:
  - `MODEL_NAME` sets the tokenizer.
  - `ASSEMBLER_SCORER=bm25` runs offline with no embedding model.
  - `ASSEMBLER_LAZY=1` skips loading the scorer at start-up (by default it loads at start-up, so the first request is fast).
  - `TRACE_DB=path.sqlite` keeps traces across restarts.

### Inspector (`make ui`, http://localhost:8501)

Pick a session (TEST or DEV split; bridge, comparison or follow-up slice), then set the budget
(1k / 2k / 4k / 8k or a custom value), the policy or baseline, and the ordering. The page shows:

- **Tokens per source:** a stacked bar, with every method at the same budget for comparison.
  Chat-template overhead gets its own segment, so the bar adds up exactly to the tokens used. A
  table view is underneath.
- **The ordered prompt:** each item in position order, colour-coded by source. Compressed items
  and ground-truth items (gold paragraph, relevant memory) are marked.
- **The budget plan** (policies only): output reserve, pinned tokens, safety margin, quota vs used
  per source, and the policy's own explanation (the need it classified and its cues, shares,
  demand, redistribution, relevance floor).
- **Dropped items:** each with its reason and what the reason means, gold items first and
  filterable by reason. There is also the included-items manifest and the full trace.

The inspector runs the assembler in-process and never calls an LLM. Gold labels are eval-only
ground truth shown for inspection; the assembler never reads them. `ASSEMBLER_SCORER=bm25` runs it
offline. The logic lives in `ui/inspect_core.py`, which has no Streamlit dependency and is tested
in `tests/test_ui.py`.

## Architecture

```
            AssemblyRequest (items, budget, window, policy, seed)
                                   │
   ┌───────────────────────────────▼────────────────────────────────┐
   │ 1. reserve    OutputReservePolicy: answer-type → output tokens  │  budget.py
   │ 2. score      relevance (hybrid BM25+MiniLM, z-scored per req)  │  scoring.py
   │               + recency + source prior → utility; dedup         │
   │ 3. allocate   policy (static / adaptive / global) → per-source  │  budget.py
   │               token quotas over the space left after pinned     │
   │ 4. pack       0/1 knapsack per quota → compress valuable misses │  pack.py
   │               → global knapsack over the leftover               │  compress.py
   │ 5. order      fixed layout; evidence "edges" within a section   │  order.py
   │ 6. render     ChatML via the template, then RECOUNT; drop the   │  template.py
   │               lowest-utility item while over; top up leftover   │  assemble.py
   └───────────────────────────────┬────────────────────────────────┘
                                   ▼
     AssemblyResult: messages, prompt_text, used_tokens, reserved_output,
     decisions[] (kept/compressed/dropped + reason + score), spans, trace → TraceStore
```

| package | contents |
|---|---|
| `assembler/` | the core: `schema.py` (Pydantic v2 types; items can only be built with a tokenizer), `tokenizer.py` (tiktoken / HF, registry, cached counts), `budget.py`, `scoring.py`, `compress.py`, `pack.py`, `order.py`, `template.py`, `assemble.py`, `baselines.py`. Pure and offline: no network, the LLM summariser is injected and cached. |
| `eval/` | `make_sessions.py` (sampling + synthetic sessions), `run_eval.py`, `metrics.py` (official HotpotQA EM/F1), `llm.py` (Ollama/OpenAI/Anthropic clients + disk cache), `report.py`, `plots.py`, `tune_weights.py`, `compression_study.py`, `progress.py` |
| `service/` | FastAPI app (`api.py`) |
| `ui/` | Streamlit inspector (M11): `inspect_core.py` (pure logic) + `app.py` |
| `tests/` | unit tests, Hypothesis property suite (`test_properties.py`), pinned counterexamples (`test_regressions.py`) |

## Design decisions

**Budget semantics.** `budget` caps the *prompt*; the output reserve comes out of the
*window*. The limit is `min(budget, window − reserve)`. The brief's example (3712 used + 512
reserved against a 4000 budget) is only legal under this reading. An early draft charged
the reserve against the budget and was changed. The reserve is chosen by answer type
(factoid 64, explanation 256, default 512, capped at 25% of the window), and an explicit
request value overrides it. Pinned items are paid for first and charged their rendered weight. If
they alone do not fit, the assembler raises `BudgetError` rather than truncate a pinned item.

**Budget policies.** `static` uses fixed shares (system 10 / history 30 / memory 15 /
retrieval 35 / tools 10, renormalised over the sources present). `adaptive` classifies the
question (knowledge / follow-up / mixed) with deterministic rules, shifts the shares
(knowledge: retrieval 55%; follow-up: history 45%), caps each source at its *relevant demand*
(items whose z-scored relevance clears a per-scorer floor), and water-fills the leftover by
unmet demand. `global` has no quotas and lets one knapsack decide (an ablation). The quotas set
**priority, not waste**. After the final recount, a `top_up` step offers any real leftover
to the dropped candidates, best first.

**Scorer.** Utility = `w_rel·relevance + w_rec·recency + w_src·prior`. Relevance is
hybrid BM25 (weight 0.2) + MiniLM embeddings, chosen on the 100-question DEV split by a rule
fixed before the sweep (best MRR, then both-gold@4). It beat BM25 alone (MRR 0.633 vs 0.563)
and embeddings alone, narrowly. After the follow-up slice rewrote 15 DEV questions, the sweep
was re-run and hybrid 0.2 still won (MRR 0.610), with the relevance floors recalibrated. A cross-encoder was evaluated as an ablation. It did not help on
DEV and is about 33× slower, so it is off by default. Relevance is **z-scored per request**, so the
adaptive floor means the same thing for every scorer.

**Weights, and a rejected grid argmax.** The first weight grid (66 points) was saturated:
64 points tied at recall@4k = 1.0, and the tie-break picked a recency-heavy 0.2/0.7/0.1. That
was an artifact. Gold is always a retrieval item, retrieval recency is constant, so "recency"
acted as a retrieval bonus and collapsed memory recall at 1k from 0.645 to 0.285. It was
rejected. The re-tune after the packer existed used the real pipeline, a harder objective
(adaptive gold recall@1k + relevant-memory recall@1k on DEV) and a switch rule fixed in advance
(switch only if the paired-bootstrap 95% CI of the gain excludes 0). Relevance-only
(1.0/0/0) won by +0.045, CI [+0.005, +0.085], and is the default. The margin is thin, and
HotpotQA has no recency signal; the follow-up slice is the check that recency is not needed.

**Packing: exact knapsack with a greedy guard.** Each quota is a 0/1 knapsack (value =
utility, weight = the item's *rendered* token cost including its label). Exact DP runs whenever
`n × capacity/16 ≤ 250k` (practically always: about 40 items × 500 buckets). Weights are rounded
**up** to 16-token buckets and capacity **down**, so a DP answer always fits. A greedy
utility-per-token answer, with the best-single-item fix (≥ ½ of optimal), is always
computed too, and the better of the two in true tokens wins. Greedy alone favours many small items
over one large relevant one and can never swap out an earlier pick. Valuable items that
miss their quota (z ≥ floor) are compressed to the remaining space and re-offered. A final global
knapsack packs the pooled leftover.

**Compression.** Strategies sit behind one `Compressor` protocol, and each output is re-counted and
hard-truncated as a last resort, so `tokens ≤ target` always holds:
- extractive: the scorer picks sentences, which are kept in their original order, and a retrieval item's title is always kept;
- head/tail truncation at sentence boundaries;
- JSON: drop empty fields, keep the top-k array elements, minify;
- history summarisation: the oldest turns are folded into one `Conversation summary` item through an injected, disk-cached `llm_fn`.

On the 200 DEV gold paragraphs at a 50% target, extractive keeps 0.50 of the supporting
sentences, against 0.36 for keeping the head. Compressed items keep `compressed_from`, `strategy` and
`original_tokens`.

**Deduplication.** Retrieval, memory and tool items are merged when they are near-duplicates
(MinHash over 3-shingles, threshold 0.8, or embedding cosine ≥ 0.95). History gets
exact-duplicate removal only, because two chat turns that look alike can differ in exactly
the detail that matters. Pinned items always win a tie.

**Ordering.** The layout is fixed for every strategy:
`[system + safety] [memory] [tools] [evidence] [history/summary] [user turn]`.
- Instructions come first.
- Sections go from most stable to most volatile, so a provider's prefix cache reuses the longest prefix.
- Facts come before the conversation, and the question comes last.
- Inside the evidence block, the default `edges` order puts the best item first, the second-best last and the weakest in the middle, against "lost in the middle".
- History stays chronological.
- Every item carries its own `[id] label:` prefix, so there are no section headers and every token belongs to some item's weight.

**Determinism.** Every random choice takes an explicit seed (`random.Random(seed)`), and there is
no global random state. Ties break by item id. The session file is canonical JSONL (sorted keys, LF),
and regenerating it gives the same sha256. Session `i` uses its own RNG stream, so the sample
size does not change other sessions. Trace ids are content hashes. Embeddings round-trip
through float32 in memory as well as on disk, so a vector computed now and one read back from
the cache later are bit-identical. LLM answers (temperature 0) are cached by
`sha256(model | max_tokens | messages)`.

**Answering-model budgets are exact.** The Qwen tokenizer counts `<|im_start|>` and
`<|im_end|>` as single special tokens, and Ollama receives the assembler's ChatML render in
raw mode. A test checks that the render equals Qwen's own `apply_chat_template` output, and
Ollama's reported prompt tokens equalled the assembler's count on every call checked.

## Overflow safety

The core invariants are enforced three times: by construction, by an `AssemblyResult`
validator that refuses to build a result with `used > budget` or `used + reserve > window`, and
by a final render-and-recount loop that drops the lowest-utility non-pinned item while over.

They are tested by a Hypothesis suite (`tests/test_properties.py`): 7 properties × 2 tokenizers
(tiktoken `o200k_base`, HF `gpt2`), both baselines, 500 derandomized examples each in CI (the shipped-scorer determinism check runs 30, because it loads the embedding model).
- Properties: no overflow; pinned items present and byte-identical; deterministic; one decision per item; compression never exceeds its target; no wasted space; determinism with the shipped hybrid scorer.
- Generated inputs include emoji/ZWJ sequences, CJK, 3,000-character unbroken runs, `\r\n` runs, special-token text (`<|endoftext|>`, `<|im_start|>`), template braces, NUL, combining marks and random nested JSON.
- Windows are drawn log-uniform from 512 to 1M.

**Writing the properties exposed four real bugs.** Each is now pinned in
`tests/test_regressions.py`:

1. **Pinned content was altered.** Rendering `rstrip()`ped messages, which removed trailing
   whitespace from a pinned user turn. Rendering no longer trims, and each item's character span
   is recorded, so byte-identity is checked exactly.
2. **`BudgetError` was raised too early.** The planner's boundary slack could declare "pinned
   items don't fit" a few tokens early. The assembler now tries a pinned-only render and raises
   only if the real render exceeds the limit.
3. **Compression targets were unverifiable.** The allotted target is now recorded per
   decision, and the validator enforces `final ≤ target`.
4. **A non-pinned user turn could be silently dropped.** The schema now requires the
   `user_turn` item to be pinned.

After the fixes, Hypothesis found no counterexample in 7,000 generated cases. The service
added one more defence: clients cannot send `token_count`, so an item cannot be
under-reported past the budget.

## Results

All tuning used the 100-question DEV split. The numbers below are on the 500-question TEST
split. Full tables with 95% bootstrap CIs, slices and plots are in [`RESULTS.md`](RESULTS.md).

**Context quality (all 500 TEST questions, no LLM).** Share of gold supporting paragraphs kept:

| method | 1k | 2k | 4k | 8k |
|---|---:|---:|---:|---:|
| adaptive | **0.63** | **0.84** | **0.98** | 0.98 |
| static | 0.56 | 0.84 | 0.98 | 0.98 |
| global | 0.34 | 0.82 | 0.98 | 0.98 |
| truncate_oldest | 0.29 | 0.70 | 0.86 | 0.99 |
| arrival_order_fill | 0.00 | 0.01 | 0.38 | 1.00 |

- Selection matters at 1k–4k, where adaptive keeps up to 2× the evidence of `truncate_oldest`.
- At 8k most sessions nearly fit, and every method keeps ≥ 0.98. The baselines' tiny lead at 8k is 16 questions whose two gold paragraphs are near-duplicates of each other: dedup keeps one, and supporting-sentence recall is 1.0.
- The cost of adaptive's evidence-first allocation is memory. At 1k it keeps 0.20 of the relevant memory facts, against 0.58 for static.
- Assembly takes 13–24 ms at p50 (49 ms for the first, cold assembly of a session) and stays under 80 ms at p95.

**Answer quality (qwen2.5:3b-instruct, stratified 100-question TEST subset; 8k on a fixed
50-question paired subset).** HotpotQA F1:

| method | 1k | 2k | 4k | 8k (n=50) |
|---|---:|---:|---:|---:|
| adaptive | 0.43 | 0.53 | **0.59** | **0.60** |
| static | **0.49** | **0.57** | 0.55 | 0.56 |
| truncate_oldest | 0.28 | 0.43 | 0.44 | 0.45 |
| arrival_order_fill | 0.13 | 0.14 | 0.39 | 0.48 |

Anchors at 4k: oracle (gold paragraphs only) 0.63, no context 0.18. 8k F1 is n=50; recall at 8k
on n=500 shows saturation.

**Where the assembler wins, where it doesn't, and why.**

- **It wins at every budget against today's behaviour.** F1 minus `truncate_oldest`, paired with
  95% CIs: static +0.21 / +0.14 / +0.12 / +0.11 and adaptive +0.16 / +0.10 / +0.15 / +0.15 at
  1k / 2k / 4k / 8k. No CI includes 0. At 4k adaptive is within 0.04 of the oracle.
- **Static vs adaptive depends on the budget.** Adaptive minus static: −0.06 [−0.15, +0.03] at
  1k, −0.04 [−0.11, +0.03] at 2k, +0.03 [−0.01, +0.08] at 4k, +0.04 [0.00, +0.10] at 8k. None is
  significant on its own, but the sign flips where Table 1 predicts it would.
  - Shifting budget to retrieval keeps more gold at 1k (0.63 vs 0.56), but it drops memory facts
    (0.20 vs 0.58 kept), and on answers that roughly cancels out.
  - Once the budget covers both (4k+), adaptive is ahead.
  - The next step is a memory floor in adaptive: a minimum memory share at small budgets.
- **At 8k, more context is not enough.** Every method keeps 0.99–1.00 of the gold paragraphs, yet
  adaptive still beats `truncate_oldest` by +0.15 [+0.05, +0.26]. What differs is the layout: the
  baseline keeps 3.4k tokens of tool output and arrival order, while ours keeps the evidence next to
  the question. Going from 4k to 8k on the same 50 questions moves F1 by less than 0.05 for every
  method except `arrival_order_fill`.
- **What didn't matter (M9 ablations, n=30 each).**
  - Gold position inside the evidence block: no lost-in-the-middle effect at 4k.
  - Summarising old turns for follow-up questions: no change. The latest exchange already names the
    entity in 30/30 prompts.
- **What did matter (M9).** Compression mode at 1k: extractive beats truncate by 0.13 F1
  [0.03, 0.24] (6 losses, 0 wins). Truncate keeps an invalid-JSON fragment of each tool output,
  which uses budget that extractive gives to memory facts and recent turns.

## How it scales: 8k, 128k, 1M windows

- **8k (this evaluation).** Nearly every session exceeds the budget, so selection is the
  whole game: quotas, relevance, compression and the knapsack all matter, and the template
  margin and BPE boundary slack are a visible fraction of the budget. The design as built
  targets this regime.
- **128k.** Most sessions fit, so the binding constraint becomes cost, latency and attention
  rather than the window.
  - The budget should be set deliberately below the window. Cost per 1,000 requests scales linearly with prompt tokens, and long-context accuracy degrades well before the nominal limit.
  - Ordering and prefix-cache layout matter more than packing: stable sections first, so the cache hit covers most of the prompt.
  - The DP's `n × capacity/16 ≤ 250k` guard starts to fail, so bucket width should scale with capacity (for example capacity/2000), with greedy plus a swap pass as the fallback.
  - Token counting becomes a real cost. Counts are already cached by content hash, and the final recount should count per section and sum, with the boundary slack, rather than re-render the whole prompt on every drop.
- **1M.**
  - The candidate set itself is large (thousands of items), so scoring every item with an embedding model per request is too slow. A cheap first stage (BM25 / ANN index, recency window) should pre-select a few hundred candidates before exact scoring and packing.
  - History should be a **hierarchy of summaries** (turn → episode → session) maintained incrementally, not re-summarised per request.
  - Dedup moves to index time.
  - The drop-and-recount loop needs incremental counting, because each full re-render costs seconds.
  - Evaluation must check that the model actually uses mid-prompt evidence: the M9 ordering probe, scaled up.

## Sampling and bias

600 questions from HotpotQA dev, distractor setting: HF revision `1908d6af`, sha256-checked.
- **Sampling:** stratified by (type, level) with proportional largest-remainder allocation and seed 42, which gives 482 bridge and 118 comparison questions. 61 questions with incomplete contexts were filtered out first. The procedure is in [`data/sampling_report.md`](data/sampling_report.md).
- **Split:** DEV (100) and TEST (500), stratified by type.
- **Follow-up slice:** 102 sessions (17%) were rewritten so the question refers back to an entity named in the previous exchange ("They are the CEO of…").
- **F1 subset:** 100 of the 500 TEST questions, stratified by question type × session type (largest remainder, seed 42), so bridge/comparison and follow-up shares match TEST. Recall is reported on all 500; F1 only on these 100, so F1 slices are small (follow-ups ≈ 17) and their CIs wide.

Biases:
- The dev split contains **only `hard` questions**, so the level stratum is degenerate, and the results say nothing about easier questions.
- Proportional allocation keeps the dev mix (about 80/20 bridge/comparison).
- The paragraphs are short English Wikipedia abstracts; real support documents are longer and noisier.
- Distractors were chosen by bigram TF-IDF, so they are lexically close to the question.
- The sessions are template-generated (see Limitations).

## Limitations

- **Synthetic sessions.**
  - History and tool outputs come from templates. The same small-talk turn can repeat inside a session, which flatters dedup's savings (about 0.55 exact-duplicate history turns per session).
  - Memory "paraphrases" are template wrappers around gold sentences, so lexical scorers find them easily.
  - The position of retrieved documents in arrival order decides the `arrival_order_fill` baseline's result.
- **HotpotQA questions are all knowledge questions**, so recency and the adaptive follow-up path are exercised only by the synthetic follow-up slice. Paragraph recall does not measure whether the turn that names the follow-up entity was kept.
- **Baseline fairness.** `truncate_oldest` never cuts pinned items, whereas real "cut from the top" behaviour can cut the system prompt. This makes the baseline stronger, so our gains are conservative. Both baselines share our tokenizer, template, labels, reserve and recount, so the comparison isolates selection and ordering.
- **Answer quality is measured with a 3B local model on a 100-question subset (50 at 8k)**, because local inference is slow (see RESULTS.md, Constraints). Absolute F1 is far below a frontier model's, and the confidence intervals are wide. The M9 ablations use 30 questions each, which detects only large effects.
- **Tokenizer coupling.** Budgets are exact only for the tokenizer passed to the assembler. For a hosted model with an unpublished tokenizer (for example Claude), counts are approximate and need a margin.
- **The real summariser (qwen2.5:3b) was used in only 3/30 prompts at 1k and 10/30 at 2k**, and showed no effect on answers there (M9). Its verbatim-sentence retention is about 0, by design. Extractive and truncation strategies under-fill their targets (about 0.3–0.4 achieved at a 50% target), because paragraphs have only 2–4 sentences.
- **Near-duplicate gold paragraphs.** In 3.2% of TEST questions dedup merges the two gold paragraphs. Paragraph recall by id counts that as a miss; sentence recall does not.
- **Service.** There is no auth or rate limiting. Traces hold full item content, so a shared deployment needs retention and redaction rules.

## Future work

- A memory floor in the adaptive policy at small budgets (M8: adaptive trades memory facts for evidence at 1k–2k and loses a little F1 to static there).
- The M9 ordering probe at larger scale and at 8k, where layout rather than recall separates the methods.
- Learn the adaptive policy's shares from logged traces instead of hand-set rules.
- A recall-on-demand tool (fetch a dropped item by id mid-turn), measuring how often the agent uses it and whether it recovers accuracy at small budgets.
- The scaling changes listed above for 128k and 1M windows.
