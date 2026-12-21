ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python
PYTHON311 ?= py -3.11
else
PY ?= .venv/bin/python
PYTHON311 ?= python3.11
endif

BUDGETS ?= 1000 2000 4000 8000

.PHONY: install test test-fast properties lint data sessions eval eval-recall eval-f1 report serve ui

install:
	test -f $(PY) || test -f $(PY).exe || $(PYTHON311) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev,hf,llm,pdf]"

test: export HYPOTHESIS_PROFILE := ci
test:  # Hypothesis profile ci: 500 derandomized examples per property
	$(PY) -m pytest

test-fast: export HYPOTHESIS_PROFILE := dev
test-fast:  # Hypothesis profile dev: 50 examples per property
	$(PY) -m pytest

properties:  # the M7 property suite with Hypothesis statistics
	$(PY) -m pytest tests/test_properties.py --hypothesis-show-statistics

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

data:
	$(PY) -m eval.make_sessions --download

sessions:
	$(PY) -m eval.make_sessions --n 600 --seed 42

# M8. Answers come from a LOCAL model: `ollama pull qwen2.5:3b-instruct` first (see RESULTS.md).
ALL_METHODS = adaptive static global truncate_oldest arrival_order_fill oracle no_context
F1_METHODS = adaptive static truncate_oldest arrival_order_fill oracle no_context

eval: eval-recall eval-f1 report

eval-recall:  # context quality on all 500 TEST questions, no LLM (~3 min)
	$(PY) -m eval.run_eval --split test --llm dry --budgets $(BUDGETS) --methods $(ALL_METHODS) --out results/m8_recall

eval-f1:  # EM/F1, stratified 100-question TEST subset (~6 h on the iGPU; resumable from the cache)
	$(PY) -u -m eval.run_eval --split test --sample 100 --budgets $(BUDGETS) --methods $(F1_METHODS) --anchor-budgets 4000 --out results/m8_f1

report:  # RESULTS.md and the plots
	$(PY) -m eval.report --f1-extra results/m8_f1_8k/rows.csv --f1-note '8k F1 is on a fixed 50-question paired subset of the 100 (`data/f1_8k_ids.json`, the same 50 for every method; no oracle/no_context anchors at 8k); recall at 8k on all 500 shows saturation (Table 1).'

serve:
	$(PY) -m uvicorn service.api:app --reload

ui:
	$(PY) -m streamlit run ui/app.py
