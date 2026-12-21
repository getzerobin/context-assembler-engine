# Context Assembler Engine

**AI models can only read a limited amount of text at once. This project decides which
information to give them, so they get what matters most and nothing important is cut off.**

## The problem, in plain words

An AI assistant that works with you for a long time collects a lot of information: its
instructions, your conversation so far, notes about you, documents it looked up, and results
from tools it used. Before every answer, all of that has to be packed into the model's
*prompt*, and the prompt has a size limit.

Think of packing a suitcase with a weight limit. Most systems today pack by throwing out the
oldest things first until it closes. That often throws out exactly what you need (the document
with the answer, something you said twenty messages ago) and keeps recent clutter.

This engine packs the suitcase carefully instead:
1. It looks at your question and scores every piece of information for how useful it is.
2. It keeps the most useful pieces, shortening some so more fit.
3. It puts them in an order the model reads well.
4. It guarantees the result never goes over the limit.
5. It explains every choice: what was kept, shortened or left out, and why.

## Try it

```bash
make install       # one-time setup (needs Python 3.11)
make ui            # then open http://localhost:8501
```

1. **Add your documents:** PDF, Markdown or text files.
2. **Ask a question** and click **Ask**.
3. **Read the answer** and the **"What happened"** list beside it, for example:
   - *Collect the context:* your PDF was split into 21 pieces (3,549 tokens).
   - *Rank the pieces:* each piece was scored for how well it matches your question.
   - *Fit the best pieces into the budget:* 5 pieces were kept and 16 left out, so the prompt
     is 976 tokens, within the 1,000 allowed.
   - *Ask the model:* that exact prompt was sent to the model, which answered.

   Below the steps you can see every piece that was used or left out, with the reason.

Answers come from a small AI model that runs on your own computer
([Ollama](https://ollama.com) with `qwen2.5:3b-instruct`; install Ollama, then run
`ollama pull qwen2.5:3b-instruct`). It needs about 1.5 GB of free memory; if there is less, the
app tells you instead of answering. Everything except the answer works without it.

## Does it work?

We tested it on 500 questions from **HotpotQA**, a public set of questions with known correct
answers, where each question needs facts from two Wikipedia paragraphs. Each question was
buried in a long made-up conversation, so most of the information could not fit. We compared
the engine with the usual "throw out the oldest" approach, at four prompt sizes:

| Prompt size (tokens) | 1,000 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| Needed facts kept: **this engine** | **63%** | **84%** | **98%** | 98% |
| Needed facts kept: throw out the oldest | 29% | 70% | 86% | 99% |
| Answer score: **this engine** | **0.43** | **0.53** | **0.59** | **0.60** |
| Answer score: throw out the oldest | 0.28 | 0.43 | 0.44 | 0.45 |

*Needed facts kept* is measured on all 500 questions. *Answer score* is the standard HotpotQA
score (0 = wrong, 1 = perfect), from a small local model, on 100 of the questions (50 at
8,000, because the model is slow). In plain words:
- **Small prompts:** it keeps about twice as many of the needed facts.
- **Every size:** it answers better, and the difference is statistically reliable.
- **Large prompts:** both approaches keep nearly everything, yet this engine still answers
  better, because it puts the useful facts next to the question instead of burying them.
- **Fast:** choosing what goes in takes 13–24 milliseconds for a typical question.

<p align="center"><img src="results/f1_vs_budget.png" width="600" alt="Answer score versus prompt size for this engine's methods and the two simple approaches"></p>

The full numbers, with confidence intervals and the other methods, are in
[docs/TECHNICAL.md](docs/TECHNICAL.md#results) and [RESULTS.md](RESULTS.md).

## How it works, in six steps

1. **Save room for the answer.** Some of the limit is kept free for the model's reply.
2. **Score every piece** for how relevant it is to the question, and merge near-duplicates.
3. **Share out the space** between kinds of information (conversation, notes, documents, tool
   results), depending on what the question needs.
4. **Pick the best combination** that fits each share, shortening valuable pieces that almost
   fit.
5. **Order the prompt:** instructions first, the most useful facts where the model pays most
   attention, the question last.
6. **Check the final text** with the model's own way of counting (tokens), and remove the least
   useful piece if anything is over.

Your instructions and the question itself are never cut or changed.

## What's in this project

| Folder | What it is |
|---|---|
| `assembler/` | The engine itself, usable as a Python library |
| `ui/` | The app: **Ask your documents**, plus a **Research inspector** that replays the test questions one at a time |
| `service/` | A web API (`POST /assemble`) so other programs can use the engine |
| `eval/` | The testing setup that produced the results above |
| `tests/` | Automatic checks (over 300 tests), including ones that try thousands of random inputs to prove the limit is never exceeded |
| `deploy/` | Files for putting the app online |
| `docs/` | The [technical details](docs/TECHNICAL.md) and a [demo script](docs/WALKTHROUGH.md) |

## Install and run

You need Python 3.11 and `make` (on Windows, use Git Bash).

```bash
make install       # set up everything in .venv
make ui            # the app, at http://localhost:8501
make serve         # the web API, at http://localhost:8000 (docs at /docs)
make test-fast     # run the automatic checks
```

The **Research inspector** tab appears once the test questions are built
(`make data sessions`, which downloads HotpotQA). Re-running the full evaluation and using the
engine from your own code are covered in [docs/TECHNICAL.md](docs/TECHNICAL.md#quickstart).

## Putting it online

The app can be hosted for free on **Streamlit Community Cloud**: create an app from this GitHub
repository with main file `ui/app.py` and Python 3.11. The online version has no AI model, so
it shows which pieces go into the prompt but does not answer, and it uses simpler (keyword)
scoring. See [Deploying](docs/TECHNICAL.md#deploying) for details and a Hugging Face option
that includes the model.

## Words used here

| Word | Meaning |
|---|---|
| **Token** | The unit AI models count text in; roughly three quarters of a word. |
| **Prompt** | Everything the model reads before it answers. |
| **Budget** | The maximum number of tokens the prompt may use. |
| **Context** | All the information that could go into the prompt. |
| **Piece / item / chunk** | One unit of context: a message, a note, a document part or a tool result. |
| **Evidence / needed facts** | The paragraphs that contain the answer (known for the test questions). |
| **Baseline** | A simple approach used for comparison, such as "throw out the oldest". |
| **HotpotQA** | A public set of questions with known answers, used to measure quality. |

## Learn more

- [docs/TECHNICAL.md](docs/TECHNICAL.md): the full technical write-up: design choices,
  guarantees, evaluation setup, scaling and limitations.
- [RESULTS.md](RESULTS.md): every result table with confidence intervals.
- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): a 10-minute demo script.
- [PROGRESS.md](PROGRESS.md): how the project was built, milestone by milestone.
