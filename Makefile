# Reproduce everything from a clean clone:  make all
PY ?= python3
export PYTHONPATH := src
export MPLCONFIGDIR := /tmp/mpl

.PHONY: all setup data train market test lint typecheck serve clean

all: setup data train market test

setup:
	$(PY) -m pip install -e ".[dev]"

data:            ## download public data, verify SHA-256, convert to CSV
	$(PY) -m creditrisk.cli download

train:           ## full pipeline -> artifacts/ and reports/
	$(PY) -m creditrisk.cli train

market:          ## FRED market data + VaR/ES backtests -> reports/market/
	$(PY) -m creditrisk.cli market-download
	$(PY) -m creditrisk.cli market-run

test:
	$(PY) -m pytest

lint:
	ruff check src tests
	ruff format --check src tests

typecheck:
	mypy src/creditrisk

serve:           ## local API on http://localhost:8000/docs
	uvicorn creditrisk.api:app --host 0.0.0.0 --port 8000

clean:
	rm -rf artifacts/* reports/metrics.json reports/results.md reports/tables/* reports/figures/* reports/market/*
