### Reading the summary test (2k, follow-up questions)

- **No measurable effect.** Paired F1 −0.012 [−0.083, 0.053], 2 wins / 2 losses / 26 ties; EM identical
  on all 30; the follow-up entity is in the prompt in 30/30 under both conditions.
- **A summary item was used in 10/30 prompts** (13 summaries in total). On those 10, F1 and EM are
  identical, so a summary of old turns neither helped nor hurt.
- **Enabling summarisation changes which raw turns are kept, even when no summary is selected.** The
  kept set differs in 23/30 questions, 13 of them with no summary in the prompt. Under
  `extractive_summary`, older history turns give way to later turns (and, in 6 questions, a memory fact).
  The candidate pool changes when old turns can be summarised, and the knapsack then chooses a different
  set. All 4 F1 differences come from this reshuffle in prompts without a summary, and 2 of them are only
  answer wording ("The Four" vs "The Four III is …").
- **Conclusion:** at 2k on these sessions the latest exchange already holds the entity a follow-up needs,
  so summarising older turns has nothing to recover. Summarisation stays off by default; it costs an extra
  LLM call per summarised span for no measured gain.
