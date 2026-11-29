# Sampling report

Source: HotpotQA dev, distractor setting (7405 questions), HF revision `1908d6afbbea`, sha256 `c20b638ca82b...`.
Sample: n=600, seed=42, allocation=`proportional`, strata = (type, level).

| type | level | full dev | full % | usable | sample | sample % |
|---|---|---:|---:|---:|---:|---:|
| bridge | hard | 5918 | 79.9 | 5898 | 482 | 80.3 |
| comparison | hard | 1487 | 20.1 | 1446 | 118 | 19.7 |
| **total** | | 7405 | 100.0 | 7344 | 600 | 100.0 |

Filtered out before sampling (each question needs exactly 10 paragraphs with 2 gold):
- `context_not_10_paragraphs`: 60
- `supporting_sentence_out_of_range`: 1

## How the questions were selected

1. **Load** the full dev/distractor split from the pinned HF revision and verify its sha256 before use.
2. **Filter** out questions that cannot form a clean session: fewer than 10 context paragraphs, duplicate titles, not exactly 2 gold titles in the context, or a supporting sentence index out of range (counts above).
3. **Stratify** the remaining questions by (`type`, `level`).
4. **Allocate** n=600 across strata (proportional). Proportional allocation uses largest-remainder rounding, so stratum shares match the usable pool to within one question. Equal allocation gives each stratum n/k.
5. **Draw** without replacement inside each stratum with `random.Random(42)`. Strata are visited in sorted order and ids are sorted before drawing, so the result depends only on the seed and the data, not on file or dict order.
6. **Shuffle** the combined list with the same RNG and save it to `data/sample_ids.json`. Session `i` is built from the question at position `i` with `Random(seed + i)`. Because the list is shuffled, any prefix (for example the first 100 for a cheap smoke run) is also roughly stratified.

Reproduce with `python -m eval.make_sessions --n 600 --seed 42`. `tests/test_sessions.py::test_committed_sample_ids_reproduce` checks that the committed ids are regenerated exactly.

## Bias

- **Dev set only, single level.** The dev distractor split contains only `hard` questions, so the `level` stratum is degenerate. Results say nothing about easy/medium questions, and absolute EM/F1 will be lower than on a mixed-level set.
- **Proportional allocation** keeps the dev mix (~80% bridge / ~20% comparison). Comparison questions are therefore a minority. With `--allocation equal` they would be over-represented (50%) relative to the dev set, which inflates scores if comparison questions are easier for the reader model.
- **English Wikipedia only.** Paragraphs are short, encyclopedic, first-paragraph abstracts. Real support-agent documents (manuals, tickets, logs) are longer and noisier.
- **Distractors were chosen by bigram TF-IDF retrieval**, so they are lexically close to the question. A lexical scorer may find them harder to separate than a real retriever's misses would be.
- **The filtering** above removes questions whose context is incomplete (fewer than 10 paragraphs). This is a small, likely random slice, but it means the sample is not a strict random sample of the full dev set.
- **Synthetic sessions** are template-generated. The memory paraphrases and the entity-mention turns are a deliberately weak, controlled signal and do not reflect how often real users bring up a topic earlier.
