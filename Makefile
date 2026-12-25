# Run `make setup` once, then `make demo` once, then `make dev` to start everything.
PY := backend/.venv/bin/python
PYTHON ?= python3

.PHONY: setup demo demo-new backend frontend dev test lint build check

setup:            ## install backend + frontend dependencies
	$(PYTHON) -m venv backend/.venv
	$(PY) -m pip install -r backend/requirements-dev.txt
	npm --prefix frontend install

demo:             ## draw the demo game and process it (once, about a minute)
	cd backend && .venv/bin/python -m clipit.demo

demo-new:         ## build a fresh demo (the old one's files stay in storage/)
	cd backend && .venv/bin/python -m clipit.demo --new

backend:          ## API on http://localhost:8000
	cd backend && .venv/bin/uvicorn clipit.app:app --reload --port 8000

frontend:         ## website on http://localhost:3000
	npm --prefix frontend run dev

dev:              ## both at once
	$(MAKE) -j2 backend frontend

test:             ## backend unit tests
	cd backend && .venv/bin/pytest -q

lint:
	cd backend && .venv/bin/ruff check .
	npm --prefix frontend run lint

build:
	npm --prefix frontend run build

check: lint test build   ## run before every commit
