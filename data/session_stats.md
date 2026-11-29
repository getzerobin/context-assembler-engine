# Session token statistics

600 sessions, tokenizer `tiktoken:o200k_base` (counts from the real tokenizer).

| source | mean | p50 | p95 | max |
|---|---:|---:|---:|---:|
| system | 294 | 295 | 330 | 334 |
| history | 2983 | 2980 | 4994 | 5957 |
| memory | 140 | 139 | 205 | 301 |
| retrieval | 1294 | 1270 | 1829 | 2505 |
| tool | 4136 | 4424 | 7534 | 8780 |
| user_turn | 19 | 18 | 33 | 51 |
| **total** | 8866 | 8925 | 12808 | 15602 |

Share of sessions whose total exceeds each eval budget:

- > 1000: 100.0%
- > 2000: 100.0%
- > 4000: 98.2%
- > 8000: 62.0%
