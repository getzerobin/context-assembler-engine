# Context Assembler Engine for Long-Running Agents

**Decides exactly what goes into an LLM's context window, under a hard token budget, and explains
every decision.**

A long-running agent can draw on a system prompt, conversation history, user memory, retrieved
documents and tool outputs. Together they routinely exceed the window. This engine sits between
the agent and the model. It allocates the budget across sources; ranks, compresses and packs
items; orders them against "lost in the middle"; and returns a prompt that can never overflow,
plus a manifest of what was kept, compressed or dropped and why.

It ships as four things:
- a Python library (`assembler/`);
- a FastAPI service (`service/`);
- a Streamlit app (`ui/`) where you upload your own documents, ask a question and see exactly
  which parts went into the prompt and why ([Try it](#try-it-ask-your-own-documents));
- an evaluation harness on HotpotQA (`eval/`).

<p align="center"><img src="results/f1_vs_budget.png" width="640" alt="Answer F1 versus token budget for the assembler policies and the two baselines"></p>

**At a glance** (500 TEST questions; answers from a local `qwen2.5:3b-instruct`):

- **Better answers at every budget.** F1 rises by +0.10 to +0.21 over today's "truncate the
  oldest" behaviour at 1k, 2k, 4k and 8k tokens, and every 95% CI excludes 0. At 4k it scores
  0.585, against 0.626 for an oracle that sees only the gold paragraphs.
- **Up to 2× the evidence at small budgets.** At 1k it keeps 0.63 of the gold paragraphs,
  against 0.29 for the baseline.
- **Never overflows.** `used ≤ budget` and `used + reserved_output ≤ window`, measured by the real
  tokenizer on the rendered prompt. This is enforced three ways and checked by a Hypothesis suite,
  where writing the properties found 4 real bugs.
- **Fast.** Assembly takes 13–24 ms at p50 and stays under 80 ms at p95.

Further reading:
- [`RESULTS.md`](RESULTS.md): every table with CIs, plus slices.
- [`results/ablations.md`](results/ablations.md): ordering and compression experiments.
- [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md): demo script and Q&A.
- [`PROGRESS.md`](PROGRESS.md): the milestone log.

## Contents

1. [Try it: ask your own documents](#try-it-ask-your-own-documents)
2. [The problem](#the-problem)
3. [Results](#results)
4. [How it works](#how-it-works)
5. [Quickstart](#quickstart)
6. [Service and app](#service-and-app)
7. [Deploying](#deploying)
8. [Design decisions](#design-decisions)
9. [Overflow safety](#overflow-safety)
10. [Evaluation setup](#evaluation-setup)
11. [How it scales: 8k, 128k, 1M](#how-it-scales-8k-128k-1m)
12. [Limitations and future work](#limitations-and-future-work)
13. [Repository map](#repository-map)

## Try it: ask your own documents

```bash
make install && make ui     # then open http://localhost:8501
```

1. **Add your documents.** PDF, Markdown or text files. Each file is split into chunks of about
   200 tokens as soon as you choose it.
2. **Ask a question** and click **Ask**.
3. **Read the answer and "What happened"**: four numbered steps with the numbers of this run.
   For example, for a 5-page dashboard summary (PDF) and *"How is the Congestion Index
   calculated?"* at the default 1,000-token budget:
   1. *Collect the context:* 21 document chunks (3,549 tokens) to choose from.
   2. *Rank the pieces by relevance:* every chunk is scored against the question.
   3. *Fit the best pieces into the budget:* the question and system prompt always go in
      (107 tokens); then the best chunks until the budget is full: kept 5, left out 16. The
      prompt is 976 tokens, and 512 more are kept free for the answer.
   4. *Ask the model:* the exact prompt goes to `qwen2.5:3b-instruct`, with the time taken, or
      the reason it was not asked.

   Below that: every chunk that went in or was left out, with the reason, and the exact prompt.

**The answer** comes from a local `qwen2.5:3b-instruct` through [Ollama](https://ollama.com)
(`ollama pull qwen2.5:3b-instruct`). The app checks free memory first (1.5 GB) and explains
instead of calling when it is low. Without Ollama, as on the hosted app, the button becomes
**Build prompt** and everything except the answer still works.

**Three collapsed sections** hold the rest:
- *Documents and other context (table):* edit, add or delete chunks, or add conversation turns,
  notes about the user and tool outputs.
- *System prompt:* written automatically from your documents, the context present and the
  question, or your own.
- *Settings:* budget, policy, ordering, answer length, chunk size, token counter, "only build the
  prompt", and a side-by-side comparison with the `truncate_oldest` baseline.

## The problem

A typical synthetic session here holds about 8.9k tokens of candidates (counted with
`o200k_base`): about 3k of history, 4.1k of tool JSON, 1.3k of retrieved documents, and a few
hundred of system prompt and memory. The usual fix is to cut from the top until the prompt fits.
That throws away whatever is oldest, which is often what matters most (the documents holding the
answer, a fact the user stated twenty turns ago) and keeps the noisy, recent tool dumps.

The assembler treats the prompt as a budgeted selection problem with hard guarantees:

- **No overflow:** `used ≤ budget` and `used + reserved_output ≤ model_window`, always, counted
  on the **rendered** prompt by the model's own tokenizer (never `len(text)/4`).
- **Pinned items are untouched:** the system prompt, safety rules and current user turn are always
  present and byte-identical.
- **Deterministic:** the same input and seed give the same prompt.
- **Explained:** every candidate gets a recorded decision (kept, compressed or dropped, with a
  reason and a score).

## Results

All tuning used a 100-question DEV split; everything below is on the 500-question TEST split.
The methods compared:
- our policies: `adaptive` (the default), `static` and `global`;
- the brief's two baselines: `truncate_oldest` (today's behaviour) and `arrival_order_fill`
  (include everything that fits, in arrival order).

**Answer quality.** HotpotQA F1 with `qwen2.5:3b-instruct`, on a stratified 100-question subset;
8k uses a fixed 50-question paired subset:

| method | 1k | 2k | 4k | 8k (n=50) |
|---|---:|---:|---:|---:|
| adaptive | 0.43 | 0.53 | **0.59** | **0.60** |
| static | **0.49** | **0.57** | 0.55 | 0.56 |
| truncate_oldest | 0.28 | 0.43 | 0.44 | 0.45 |
| arrival_order_fill | 0.13 | 0.14 | 0.39 | 0.48 |

Anchors at 4k: oracle (gold paragraphs only) 0.63, no context 0.18.

**Context quality.** Share of gold supporting paragraphs kept, on all 500 questions (no LLM
involved):

| method | 1k | 2k | 4k | 8k |
|---|---:|---:|---:|---:|
| adaptive | **0.63** | **0.84** | **0.98** | 0.98 |
| static | 0.56 | 0.84 | 0.98 | 0.98 |
| global | 0.34 | 0.82 | 0.98 | 0.98 |
| truncate_oldest | 0.29 | 0.70 | 0.86 | 0.99 |
| arrival_order_fill | 0.00 | 0.01 | 0.38 | 1.00 |

### Where it wins, where it doesn't, and why

1. **It wins at every budget against today's behaviour.** F1 minus `truncate_oldest` (paired,
   with 95% CIs):

   | policy | 1k | 2k | 4k | 8k |
   |---|---:|---:|---:|---:|
   | static | +0.21 | +0.14 | +0.12 | +0.11 |
   | adaptive | +0.16 | +0.10 | +0.15 | +0.15 |

   No CI includes 0. Selection matters most at 1k–4k: the baseline spends its budget on whatever
   is newest, while ours scores every item for relevance to the question first.

2. **Static vs adaptive depends on the budget, and the reason is memory crowd-out.** Adaptive minus
   static, in F1:

   | 1k | 2k | 4k | 8k |
   |---:|---:|---:|---:|
   | −0.06 [−0.15, +0.03] | −0.04 [−0.11, +0.03] | +0.03 [−0.01, +0.08] | +0.04 [0.00, +0.10] |

   Adaptive shifts budget to retrieval for knowledge questions. At 1k that keeps more gold (0.63 vs
   0.56) but drops relevant memory facts (0.20 vs 0.58 kept), and on answers the two roughly
   cancel. From 4k up there is room for both, and adaptive leads. No single difference is
   significant, but the sign flips where the recall data predicts. The next step is a memory floor
   at small budgets.

3. **At 8k, the layout matters, not the evidence.** Every method keeps 0.99–1.00 of the gold
   paragraphs, yet adaptive beats `truncate_oldest` by +0.15 [+0.05, +0.26].
   - The baseline keeps 3.4k tokens of tool output in arrival order, so the evidence sits
     mid-prompt among noise. Ours puts it next to the question.
   - Going from 4k to 8k on the same 50 questions moves F1 by less than 0.05 for every method
     except `arrival_order_fill`. More context is no substitute for better selection.

4. **Ablations (M9, n=30 each; [`results/ablations.md`](results/ablations.md)).**
   - **Gold position inside the evidence block: no lost-in-the-middle effect at 4k.** This probe
     only reorders the block itself; the 8k gap above is about the whole prompt.
   - **Compression mode at 1k: extractive beats truncate by 0.13 F1** [0.03, 0.24], with 0 wins and
     6 losses for truncate. A manifest diff shows why. Truncate keeps head-cut tool JSON (20 of 21
     fragments invalid), which takes 39 extra tokens per question and crowds out memory facts and
     recent turns; retrieval is identical. It's the same crowd-out as in point 2.
   - **Summarising old turns for follow-up questions: no effect.** The latest exchange already
     names the entity in 30/30 prompts.

<p align="center"><img src="results/recall_vs_budget.png" width="560" alt="Gold-paragraph recall versus token budget"></p>

## How it works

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

In one line per stage:
1. **Reserve** output tokens by expected answer type.
2. **Score** every item: relevance to the question, plus recency and a source prior, with
   near-duplicates merged.
3. **Allocate** per-source quotas. The adaptive policy reads the question (knowledge or
   follow-up) and how many relevant items each source has.
4. **Pack** each quota with an exact knapsack, compressing valuable items that just miss.
5. **Order** the prompt: stable instructions first, the evidence's best items at the edges, the
   question last.
6. **Render and recount** with the real tokenizer, so the guarantee holds on the final text.

Each stage is explained in [Design decisions](#design-decisions).

## Quickstart

You need Python 3.11 and `make` (on Windows, Git Bash).

**Offline:** steps 1–3 need no LLM and no dataset; the first run downloads the Python packages
and two small models (the MiniLM embedder and the Qwen tokenizer).

```bash
# 1. Install and test
make install            # Python 3.11 venv in .venv with all extras
make test-fast          # test suite, Hypothesis profile "dev" (50 examples per property)
make lint test          # ruff + full suite, Hypothesis profile "ci" (500 per property, ~7 min)

# 2. Rebuild RESULTS.md and the plots from the committed result CSVs
make report

# 3. Service and app
make serve              # FastAPI on :8000, docs at /docs
make ui                 # Streamlit app on :8501 (the Research inspector tab appears after step 4)

# 4. Rebuild the data and re-run the evaluation
make data sessions      # download HotpotQA dev (27 MB, sha256-checked) + build the 600 sessions
make eval-recall        # context quality on all 500 TEST questions, no LLM (~3 min)
make eval-f1            # needs the LLM: EM/F1 with a local model (hours; see below)
python -m eval.ablations run   # needs the LLM: M9 ablations (then `... report`)
```

**What is committed:** `make report` rebuilds `RESULTS.md` from the committed CSVs in `results/`,
and the bootstrap is seeded, so the tables come out the same every time. Also committed in
`data/`: the sample ids, the DEV/TEST split, the F1 subsets and the sampling report.

**What step 4 rebuilds:** the raw HotpotQA file (`data/raw/`), the generated sessions
(`data/sessions.jsonl`) and the caches (`.cache/`: embeddings, LLM answers, summaries) are not
committed.

**Use it as a library:**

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

**The answering model (only for `eval-f1` and the ablations).** No paid API is needed.
- EM/F1 use `qwen2.5:3b-instruct` through [Ollama](https://ollama.com)
  (`ollama pull qwen2.5:3b-instruct`).
- The assembler counts tokens with the matching `hf:Qwen/Qwen2.5-3B-Instruct` tokenizer, so
  budgets are exact for that model.
- On an Intel iGPU, set `OLLAMA_IGPU_ENABLE=1` before starting Ollama (3.5× faster than CPU here).
- `--llm openai:<model>` and `--llm anthropic:<model>` are also supported.

**Long local runs.** On a 15.5 GB laptop, Ollama's `llama-server` grows by about 0.1 GB per answer.
- Pass `--min-free-gb 1.0 --reset-on-low-ram` (optionally `--reset-every 100`) to
  `eval.run_eval`. The run then unloads the model between calls when free RAM runs low, logging a
  `[reset]` line, and stops cleanly only if RAM stays low.
- Re-running resumes from the answer cache.
- Check progress with `python -m eval.progress [results/<run>]`.

## Service and app

### Service API (`make serve`, docs at http://localhost:8000/docs)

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

**`POST /assemble`** returns two things:
- the prompt, as `messages` and as flat `prompt` text;
- the manifest from the brief: `trace_id`, `budget`, `used`, `reserved_output`, `included[]`
  (id, source, tokens, score, action) and `dropped[]` (id, reason, score).

Items carry `id`, `source` (`system`/`history`/`memory`/`retrieval`/`tool`/`user_turn`),
`content`, `created_at`, `priority` (`pinned`/`scored`), `compressible`, `compression_modes` and
`metadata`. Optional request fields are `model_window`, `output_reserve`, `policy_params`
(validated against `GET /policies`), `ordering`, `query`, `request_id` and `include_prompt`.
- The server counts every token itself; a client `token_count` field is rejected.
- The `user_turn` item must be pinned.
- Errors return 422, for example `{"detail": {"error": "pinned_items_do_not_fit"}}`.

**`GET /policies`** lists the policies with their default parameters, and the orderings.

**`GET /traces/{trace_id}`** returns the full trace: budget plan, packing, every decision,
compression and the recount.

Environment variables:
- `MODEL_NAME` sets the tokenizer.
- `ASSEMBLER_SCORER=bm25` runs offline with no embedding model.
- `ASSEMBLER_LAZY=1` defers loading the scorer.
- `TRACE_DB=path.sqlite` keeps traces across restarts.

### App (`make ui`, http://localhost:8501)

**Ask your documents** (the first tab) is described in [Try it](#try-it-ask-your-own-documents).
It builds the same request as `POST /assemble` and runs it in-process through the same code
(`service/core.py`), so the server counts every token and any count in the table is ignored.
Answers are cached by prompt, so asking the same thing twice is instant.

**Research inspector** (the second tab) replays the HotpotQA test cases the engine was evaluated
on. It is shown where the evaluation sessions are built (`data/sessions.jsonl`, after
`make data sessions`) and hidden otherwise, so the hosted app is the documents page alone;
`SHOW_INSPECTOR=1` or `0` overrides. Pick a test case, budget and method in the sidebar:
- **The question and the correct answer.** The answer is used only for grading; the assembler
  never sees it.
- **Three numbers and a verdict:** context available, tokens used of the budget, and *evidence
  kept* (e.g. "2 of 4"), with a green, yellow or red verdict.
- **How the methods compare** on this case, with plain names and a line on what each does.
- **What was left out, and why**, evidence first.
- **Details for researchers** (collapsed): tokens per source for every method, the budget plan
  and the policy's own explanation, reason codes, the manifest and the full trace.

Environment variables for the app: `ASSEMBLER_SCORER=bm25` (keyword scoring only, no embedding
model; also used automatically when `sentence-transformers` is not installed),
`SHOW_INSPECTOR`, and `OLLAMA_HOST` (default `http://localhost:11434`). PDF upload needs `pypdf`
(the `pdf` extra, included in `make install`).

The logic is in `ui/inspect_core.py`, which has no Streamlit dependency and is tested in
`tests/test_ui.py`.

## Deploying

**Streamlit Community Cloud (free).** Create an app from the GitHub repo with main file
`ui/app.py` and Python 3.11 (under *Advanced settings*). It installs `ui/requirements.txt`, which
is deliberately lean, so the hosted app differs from a local run:
- relevance is BM25 only (no embedding model), and tokens are counted with tiktoken;
- there is no model, so there are no answers: the button reads **Build prompt**;
- the Research inspector is hidden (the sessions file is not committed).

Uploaded files are processed in memory and not stored. The app has no login, so don't invite
visitors to upload confidential documents.

**Hugging Face Space (Docker; needs a PRO account for CPU Spaces).** `deploy/hf_space/` runs the
app and Ollama with `qwen2.5:3b-instruct` in one container, so answers work (about 30–60 s each
on the free CPU):

```bash
python deploy/hf_space/make_space.py ../space     # stage the Space folder (outside the repo)
hf upload <user>/<space> ../space . --repo-type space
```

The image builds on Hugging Face and has not been built locally yet.

## Design decisions

**Budget semantics.**
- `budget` caps the *prompt*; the output reserve comes out of the *window*:
  `limit = min(budget, window − reserve)`. The brief's example (3712 used + 512 reserved against a
  4000 budget) is only legal under this reading. An early draft charged the reserve against the
  budget, and I changed it.
- The reserve is chosen by answer type (factoid 64, explanation 256, default 512, capped at 25% of
  the window), and an explicit request value overrides it.
- Pinned items are paid for first, at their rendered weight. If they alone don't fit, the
  assembler raises `BudgetError` rather than cut a pinned item.

**Budget policies.**
- `static` uses the brief's fixed shares (system 10 / history 30 / memory 15 / retrieval 35 /
  tools 10), renormalised over the sources present.
- `adaptive` works in four steps:
  1. It classifies the question as knowledge, follow-up or mixed, using deterministic rules.
  2. It shifts the shares: retrieval gets 55% for knowledge questions, history 45% for follow-ups.
  3. It caps each source at its *relevant demand*: the items whose z-scored relevance clears a
     floor.
  4. It water-fills the leftover by unmet demand.
- `global` has no quotas and lets one knapsack decide (kept as an ablation).
- Quotas set **priority, not waste**: after the final recount, a `top_up` step offers any real
  leftover to the dropped candidates, best first.

**Scorer.** Utility = `w_rel·relevance + w_rec·recency + w_src·prior`.
- Relevance is hybrid BM25 (weight 0.2) plus MiniLM embeddings. It was chosen on DEV by a rule
  fixed before the sweep (best MRR, then both-gold@4).
- It beat BM25 alone (MRR 0.633 vs 0.563) and, narrowly, embeddings alone. It still won (MRR
  0.610) when re-run after the follow-up slice changed 15 DEV questions.
- A cross-encoder did not help on DEV and is about 33× slower, so it is off.
- Relevance is **z-scored per request**, so the adaptive floor means the same thing for every
  scorer.

**Weights, and a rejected grid argmax.**
- **Why the first grid was rejected.** The 66-point grid was saturated: 64 points tied at
  recall@4k = 1.0, and the tie-break picked a recency-heavy 0.2/0.7/0.1. That was an artifact.
  Gold is always a retrieval item and retrieval recency is constant, so "recency" acted as a
  retrieval bonus. It collapsed memory recall at 1k from 0.645 to 0.285.
- **How the re-tune worked.** It used the real pipeline, a harder objective (gold plus
  relevant-memory recall at 1k on DEV), and a switch rule fixed in advance: switch only if the
  paired-bootstrap CI of the gain excludes 0.
- **The result.** Relevance-only (1.0/0/0) won by +0.045 [+0.005, +0.085] and is the default.
  HotpotQA has no recency signal; the follow-up slice is the check that recency isn't needed.

**Packing: an exact knapsack with a greedy guard.**
- Each quota is a 0/1 knapsack (value = utility, weight = the item's *rendered* token cost
  including its label).
- Exact DP runs whenever `n × capacity/16 ≤ 250k`, which is practically always. Weights round
  **up** to 16-token buckets and capacity rounds **down**, so a DP answer always fits.
- A greedy utility-per-token answer, with the best-single-item fix (≥ ½ of optimal), is also
  computed, and the better of the two in true tokens wins. Greedy alone favours many small items
  over one large relevant one, and it can never swap out an earlier pick.
- Valuable items that miss their quota are compressed to the remaining space and re-offered. A
  final global knapsack packs the pooled leftover.

**Compression.** Strategies sit behind one `Compressor` protocol, and every output is re-counted
(with a hard truncation as a last resort), so `tokens ≤ target` always holds:
- **extractive:** the scorer picks sentences, kept in order, and a document's title is always
  kept;
- **head/tail truncation** at sentence boundaries;
- **JSON:** drop empty fields, keep the top-k array elements, minify;
- **history summarisation:** the oldest turns fold into one `Conversation summary` through an
  injected, disk-cached `llm_fn`.

At a 50% target on 200 DEV gold paragraphs, extractive keeps 0.50 of the supporting sentences,
against 0.36 for keeping the head.

**Deduplication.**
- Retrieval, memory and tool items are merged when they are near-duplicates: MinHash over
  3-shingles ≥ 0.8, or embedding cosine ≥ 0.95.
- History gets exact-duplicate removal only, because two turns that look alike can differ in
  exactly the detail that matters.
- Pinned items always win a tie.

**Ordering.** The layout is
`[system + safety] [memory] [tools] [evidence] [history/summary] [user turn]`:
- Instructions come first, and sections run from most stable to most volatile, so a provider's
  prefix cache reuses the longest prefix.
- Facts come before the conversation, and the question comes last.
- In the evidence block, the default `edges` order puts the best item first and the second-best
  last, against lost-in-the-middle.
- History stays chronological.
- Every item carries its own `[id] label:` prefix, so every token belongs to some item's weight.

**Determinism.**
- Every random choice takes an explicit seed; there is no global random state, and ties break by
  item id.
- The session file is canonical JSONL, and regenerating it gives the same sha256.
- Trace ids are content hashes. Embeddings round-trip through float32, so cached vectors are
  bit-identical.
- LLM answers (temperature 0) are cached by `sha256(model | max_tokens | messages)`.

**Answering-model budgets are exact.** Ollama receives the assembler's ChatML render in raw mode.
A test checks that it equals Qwen's own `apply_chat_template` output, and Ollama's reported prompt
tokens equalled the assembler's count on every call checked.

## Overflow safety

The invariants are enforced three times:
1. **By construction:** knapsack weights round up and capacity rounds down.
2. **By an `AssemblyResult` validator** that refuses to build a result with `used > budget` or
   `used + reserve > window`.
3. **By a final render-and-recount loop** that drops the lowest-utility non-pinned item while over.

The Hypothesis suite (`tests/test_properties.py`) runs 7 properties × 2 tokenizers (tiktoken
`o200k_base`, HF `gpt2`) against our policies and both baselines, with 500 derandomized examples
each in CI.
- **Properties:** no overflow; pinned items present and byte-identical; deterministic; one
  decision per item; compression never exceeds its target; no wasted space; determinism with the
  shipped scorer.
- **Inputs:** emoji/ZWJ, CJK, 3,000-character unbroken runs, `\r\n` runs, special-token text
  (`<|endoftext|>`, `<|im_start|>`), template braces, NUL, combining marks and nested JSON.
- **Windows:** drawn log-uniform from 512 to 1M.

**Writing the properties exposed four real bugs**, each now pinned in `tests/test_regressions.py`:

1. **Pinned content was altered.** Rendering `rstrip()`ped messages, which trimmed a pinned user
   turn. Rendering no longer trims, and each item's character span is recorded and checked.
2. **`BudgetError` fired too early.** The planner's boundary slack could declare "pinned items
   don't fit" a few tokens early. The assembler now tries the real pinned-only render first.
3. **Compression targets were unverifiable.** The target is now recorded per decision, and the
   validator enforces `final ≤ target`.
4. **A non-pinned user turn could be silently dropped.** The schema now requires it to be pinned.

After the fixes, Hypothesis found no counterexample in 7,000 generated cases. The service adds
one more defence: clients cannot send `token_count`, so an item can't be under-reported.

## Evaluation setup

**Data.** 600 questions from HotpotQA dev, distractor setting (HF revision `1908d6af`,
sha256-checked).
- **Sampling:** stratified by (type, level) with largest-remainder allocation and seed 42, giving
  482 bridge and 118 comparison questions, after filtering out 61 with incomplete contexts. See
  [`data/sampling_report.md`](data/sampling_report.md).
- **Sessions:** each question is wrapped in a synthetic session generated with a fixed seed: a
  system prompt and safety rules, 10–40 prior turns, 5–12 memory facts (1–2 relevant), and
  1–3 mock tool outputs.
- **Follow-up slice:** 102 sessions (17%) were rewritten so the question refers back to an entity
  named in the previous exchange.
- **Split:** DEV (100) for all tuning and TEST (500) for reporting, stratified by type. No setting
  was chosen by looking at TEST.

**Metrics.**
- **Supporting-paragraph and supporting-sentence recall** on all 500. Sentence recall also charges
  compression that cut the evidence out.
- **Official HotpotQA EM/F1** on a stratified 100-question subset, matching TEST's
  bridge/comparison and follow-up shares. At 8k F1 uses a fixed paired 50 (`data/f1_8k_ids.json`),
  since recall there is saturated.
- **Tokens used, with cost per 1,000 requests** (hypothetical gpt-4o-mini prices; the local model
  is free).
- **Assembly latency** p50/p95.

**Statistics.** Paired bootstrap 95% CIs (2,000 resamples, seed 42) and exact sign tests.

**Biases.**
- The dev split has only `hard` questions, so results say nothing about easier ones.
- The mix is about 80/20 bridge/comparison.
- The paragraphs are short Wikipedia abstracts, and the distractors are lexically close to the
  question (bigram TF-IDF).
- The sessions are template-generated (see Limitations).

## How it scales: 8k, 128k, 1M

- **8k (this evaluation).** Nearly every session exceeds the budget, so selection is the whole
  game: quotas, relevance, compression and the knapsack all matter, and template overhead is a
  visible share. The design as built targets this regime.
- **128k.** Most sessions fit, so the constraint becomes cost, latency and attention rather than
  the window.
  - Set the budget deliberately below the window: cost scales linearly with prompt tokens, and
    long-context accuracy degrades well before the limit.
  - Layout matters more than packing: put stable sections first, so the prefix cache covers most
    of the prompt.
  - The DP guard starts to fail, so the bucket width should scale with capacity, with greedy plus
    a swap pass as the fallback.
  - Count tokens per section and sum, instead of re-rendering the whole prompt on every drop.
- **1M.**
  - The candidate set itself is large. A cheap first stage (BM25 or an ANN index, plus a recency
    window) should pre-select a few hundred items before exact scoring and packing.
  - History becomes an incrementally maintained hierarchy of summaries (turn → episode →
    session).
  - Dedup moves to index time, and the recount needs incremental counting.
  - The evaluation must check that mid-prompt evidence is actually used: the M9 ordering probe,
    scaled up.

## Limitations and future work

**Limitations.**
- **Synthetic sessions.** History and tool outputs come from templates, and repeated small talk
  flatters dedup. Memory "paraphrases" wrap gold sentences, so lexical scorers find them easily.
  Where the documents sit in arrival order decides the `arrival_order_fill` baseline's result.
- **HotpotQA questions are all knowledge questions.** Recency and the adaptive follow-up path are
  exercised only by the synthetic follow-up slice.
- **Small samples for answer quality.** A 3B local model on 100 questions (50 at 8k), and 30 per
  ablation, because local inference is slow (about 1 answer per minute at 8k). Absolute F1 is far
  below a frontier model's and the CIs are wide; the comparisons are paired.
- **Baseline fairness.** `truncate_oldest` never cuts pinned items, whereas real "cut from the
  top" behaviour can cut the system prompt, so our gains are conservative. Both baselines share our
  tokenizer, template, reserve and recount.
- **Tokenizer coupling.** Budgets are exact only for the tokenizer passed in. For a hosted model
  with an unpublished tokenizer, counts need a margin.
- **The summariser was barely exercised.** The real one (qwen2.5:3b) was used in 3/30 prompts at
  1k and 10/30 at 2k, with no effect on answers.
- **Near-duplicate gold paragraphs.** In 3.2% of TEST questions dedup merges the two gold
  paragraphs. Paragraph recall counts that as a miss; sentence recall does not.
- **Service and app.** No auth or rate limiting, and traces hold full item content, so a shared
  deployment needs retention and redaction rules. The hosted app scores with BM25 only and gives
  no answers (see [Deploying](#deploying)).

**Future work.**
- A memory floor in the adaptive policy at small budgets (point 2 under Results).
- The ordering probe at larger scale and at 8k, where layout separates the methods.
- Learning the adaptive shares from logged traces instead of hand-set rules.
- A recall-on-demand tool (fetch a dropped item by id mid-turn), measuring how often the agent
  uses it and whether it recovers accuracy at small budgets.

## Repository map

| path | contents |
|---|---|
| `assembler/` | The core: `schema.py` (Pydantic v2 types; items can only be built with a tokenizer), `tokenizer.py` (tiktoken and HF, cached counts), `budget.py`, `scoring.py`, `compress.py`, `pack.py`, `order.py`, `template.py`, `assemble.py`, `baselines.py`. Pure and offline: the LLM summariser is injected. |
| `eval/` | `make_sessions.py` (sampling and sessions), `run_eval.py`, `metrics.py` (official EM/F1), `llm.py` (Ollama/OpenAI/Anthropic clients with a disk cache), `report.py`, `ablations.py`, `tune_weights.py`, `progress.py` |
| `service/` | FastAPI app (`api.py`) and the request path it shares with the Streamlit app (`core.py`) |
| `ui/` | Streamlit app (`app.py`: Ask your documents, Research inspector); `inspect_core.py` (pure, tested logic: request building, upload chunking, the automatic system prompt, the step summary, the inspector's verdicts); `requirements.txt` (the hosted install) |
| `deploy/` | `hf_space/`: Dockerfile, start script and staging script for a Hugging Face Space |
| `tests/` | unit tests, the Hypothesis property suite (`test_properties.py`), pinned counterexamples (`test_regressions.py`) |
| `results/` | committed result CSVs, plots, `ablations.md` and the M9 notes |
| `docs/` | [`WALKTHROUGH.md`](docs/WALKTHROUGH.md): a 10-minute demo script and likely questions |
