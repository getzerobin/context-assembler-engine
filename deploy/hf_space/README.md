---
title: Context Assembler
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Fit the relevant parts of your documents into an LLM prompt
---

# Context Assembler: ask your documents

Upload PDF, Markdown or text files and ask a question. The Context Assembler splits the
documents into chunks, scores them against the question and packs the most useful ones into
a fixed token budget, then a small model (Qwen2.5-3B-Instruct, via Ollama, on CPU) answers
from that prompt. You can see exactly what was kept, what was left out and why.

- **Ask your documents**: upload, ask, see the answer and the prompt it was given.
- **Research inspector**: the HotpotQA sessions the engine was evaluated on.

Answers take about 30-60 s on the free CPU. Uploaded files are processed in memory and are
not kept after the Space restarts; do not upload confidential documents to a public Space.
