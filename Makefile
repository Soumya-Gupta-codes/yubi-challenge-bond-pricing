ifeq ($(OS),Windows_NT)
	PYTHON := $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python)
	SEP := ;
else
	PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
	SEP := :
endif

.PHONY: install run test bench lint format serve docker-build docker-run

install:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install --no-deps --no-build-isolation -e .

run:
	$(PYTHON) -m bondengine demo

test:
	$(PYTHON) -m pytest --cov=bondengine --cov-report=term-missing --benchmark-disable

bench:
	$(PYTHON) -m bondengine.bench --output benchmarks/results.md

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m black --workers 1 --check src tests

format:
	$(PYTHON) -m ruff check --fix src tests
	$(PYTHON) -m black --workers 1 src tests

serve:
	$(PYTHON) -m uvicorn bondengine.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-bondengine:latest .

docker-run:
	docker run --rm yubi-bondengine:latest
