| method | budget | n | paragraph_recall | sentence_recall | memory_recall | prompt_tokens | latency_p50_ms | latency_p95_ms | hyp_usd_per_1k_if_hosted | n_answered | em | f1 | llm_mean_ms | llm_p95_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adaptive | 8000 | 50 | 0.99 | 1.0 | 0.96 | 6613 | 62.2 | 82.2 | 0.999 | 50 | 0.4 | 0.604 | 591824 | 148937 |
| static | 8000 | 50 | 0.99 | 1.0 | 0.96 | 6532 | 23.8 | 35.6 | 0.987 | 50 | 0.36 | 0.561 | 48078 | 74161 |
| truncate_oldest | 8000 | 50 | 1.0 | 1.0 | 0.21 | 6779 | 11.3 | 15.5 | 1.024 | 50 | 0.3 | 0.453 | 555091 | 147792 |
| arrival_order_fill | 8000 | 50 | 1.0 | 1.0 | 1.0 | 6628 | 11.5 | 15.0 | 1.001 | 50 | 0.3 | 0.475 | 469183 | 87114 |
