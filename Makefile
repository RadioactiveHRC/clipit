# Run `make setup` once, then `make demo` once, then `make dev` to start everything.
PY := backend/.venv/bin/python
PYTHON ?= python3
API_PORT ?= 8000

.PHONY: setup demo demo-new backend frontend dev test lint build check

setup:            ## install backend + frontend dependencies
	@$(PYTHON) -c 'import sys; sys.exit(sys.version_info < (3, 11))' || \
		{ echo "ClipIt needs Python 3.11 or newer. If you have one, name it: make setup PYTHON=python3.13"; exit 1; }
	@[ ! -e $(PY) ] || $(PY) -c 'import sys; sys.exit(sys.version_info < (3, 11))' || \
		{ echo "backend/.venv was made with an older Python. Delete that folder and run make setup again."; exit 1; }
	$(PYTHON) -m venv backend/.venv
	$(PY) -m pip install -r backend/requirements-dev.txt
	npm --prefix frontend install

demo:             ## draw the demo game and process it (once, one to three minutes)
	cd backend && .venv/bin/python -m clipit.demo

demo-new:         ## build a fresh demo (the old one's files stay in storage/)
	cd backend && .venv/bin/python -m clipit.demo --new

backend:          ## API on http://localhost:8000
	cd backend && .venv/bin/uvicorn clipit.app:app --reload --port $(API_PORT)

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
