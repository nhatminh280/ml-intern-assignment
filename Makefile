PYTHON ?= python3
VENV   ?= .venv
PY     := $(VENV)/bin/python
export PYTHONPATH := src

.DEFAULT_GOAL := help
.PHONY: help setup train run test clean

help:  ## Show targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

setup: .setup-stamp  ## Create venv and install pinned dependencies

.setup-stamp: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --quiet -r requirements.txt
	touch .setup-stamp

train: setup  ## Retrain model -> models/model.joblib (optional: artifact is committed)
	$(PY) -m gcapp_risk.train

run: setup  ## Replay data/stream_sessions.csv through the pipeline -> outputs/
	$(PY) -m gcapp_risk.pipeline

test: setup  ## Run unit tests
	$(PY) -m pytest -q

clean:  ## Remove venv and generated outputs (keeps the model artifact)
	rm -rf $(VENV) .setup-stamp .pytest_cache
	find outputs -type f ! -name .gitkeep -delete
