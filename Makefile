PYTHON ?= python3
# numpy 2.5.5 / scipy 1.18.1 (pinned in requirements.txt) require Python >= 3.12
MIN_PY_VER ?= 3.12
VENV   ?= .venv
PY     := $(VENV)/bin/python
export PYTHONPATH := src

.DEFAULT_GOAL := help
.PHONY: help setup train run test clean

help:  ## Show targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

setup: .setup-stamp  ## Create venv and install pinned dependencies

.setup-stamp: requirements.txt
	@command -v $(PYTHON) >/dev/null || { echo "ERROR: '$(PYTHON)' not found. Install Python >= $(MIN_PY_VER) or run: make setup PYTHON=python3.12" >&2; exit 1; }
	@$(PYTHON) -c "import sys; v=tuple(map(int,'$(MIN_PY_VER)'.split('.'))); sys.exit(0 if sys.version_info[:2]>=v else 'ERROR: Python >= $(MIN_PY_VER) required (found %d.%d). Install it or run: make setup PYTHON=python3.12' % sys.version_info[:2])"
	$(PYTHON) -m venv $(VENV) || { rm -rf $(VENV); echo "ERROR: could not create a virtualenv. On Debian/Ubuntu run: sudo apt install python3-venv" >&2; exit 1; }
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
