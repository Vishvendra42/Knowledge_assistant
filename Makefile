# Uses the project venv if present, otherwise whatever `python` is on PATH.
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
QUESTIONS ?= eval/questions.jsonl
PDF_DIR ?= data/corpus

.PHONY: install run ui test eval questions lint format

install:  ## create .venv (Python 3.11) and install pinned deps
	python3.11 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

run:  ## start the API on :8000
	$(PY) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

ui:  ## start the Streamlit UI on :8501 (API must be running)
	$(PY) -m streamlit run ui/streamlit_app.py

test:
	$(PY) -m pytest -q

questions:  ## draft eval questions from $(PDF_DIR) into eval/questions.draft.jsonl
	$(PY) -m eval.generate_questions --pdf-dir $(PDF_DIR)

eval:  ## run the evaluation and write results/eval_report.md
	$(PY) -m eval.run_eval --questions $(QUESTIONS) --pdf-dir $(PDF_DIR)

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .
