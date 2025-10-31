.PHONY: setup ingest qa brief test web legalbench_eval legalbench_finetune plot_results

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

ingest:
	. .venv/bin/activate && python -m src.cli ingest

qa:
	. .venv/bin/activate && python -m src.cli statute-qa "What is the penalty for trespass?"

brief:
	. .venv/bin/activate && python -m src.cli brief "A man entered private property after warnings."

test:
	. .venv/bin/activate && pytest -q

web:
	. .venv/bin/activate && uvicorn src.web.server:app --host 127.0.0.1 --port 8000

legalbench_eval:
	. .venv/bin/activate && python -m src.cli legalbench_eval

legalbench_finetune:
	. .venv/bin/activate && python -m src.cli legalbench_finetune abercrombie

plot_results:
	. .venv/bin/activate && python -m src.cli plot_results


