# Context Assembler Engine — working rules

Spec: `../Project_01_Build_a_Context_Assembler_Engine_for_Long_Running_Agents.pdf`.

- Python 3.11 (`.venv`, created with `py -3.11 -m venv .venv`), type hints everywhere, Pydantic v2 schemas, pytest + hypothesis.
- Deterministic: every random choice takes an explicit seed (`random.Random(seed)` / `np.random.default_rng(seed)`); no global random state.
- Token counts ALWAYS come from the pluggable tokenizer, never `len(text)/4`.
- Small, pure modules. The `assembler/` core never calls the network; LLM summarisation is injected as a callable and cached.
- After each milestone: run the full test suite, then APPEND to PROGRESS.md: `## M<n> - <title> (<date>)` + 3-5 bullets (built, key decision + why, test/metric evidence, open issues).
- Don't build ahead of the current milestone.
