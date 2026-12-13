.PHONY: up down api ui install test test-all lint typecheck check eval-fetch eval-validate eval-stats eval-review \
        models eval eval-retrieval eval-report eval-judge

CONFIG ?= configs/default.yaml
SPLIT ?= dev

up:               ## THE one command: check Ollama, pull models, start API + UI in Docker
	./scripts/up.sh

down:             ## stop the containers
	docker compose down

api:              ## run the API locally without Docker (http://localhost:8000/docs)
	uv run uvicorn codeqa.api:app --reload

ui:               ## run the UI locally without Docker (needs `make api`)
	uv run streamlit run ui/app.py

install:          ## install dependencies (all extras) into .venv
	uv sync --all-extras

test:             ## fast unit tests (no network)
	uv run pytest -m "not network"

test-all:         ## all tests, including those that need the pinned eval checkouts
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

check: lint typecheck test   ## everything CI runs

eval-fetch:       ## clone the pinned eval repositories into data/repos
	uv run codeqa eval fetch

eval-validate:    ## check every gold reference resolves at its pinned commit
	uv run codeqa eval validate

eval-stats:       ## question counts by repo, type and split
	uv run codeqa eval stats

eval-review:      ## write Markdown review sheets to data/review/
	uv run codeqa eval review flask
	uv run codeqa eval review httpx
	uv run codeqa eval review express

models:           ## pull the local models (generation, embeddings, judge)
	ollama pull qwen2.5-coder:3b
	ollama pull nomic-embed-text
	ollama pull phi3

eval-retrieval:   ## score retrieval only (no LLM): make eval-retrieval CONFIG=... SPLIT=dev
	uv run codeqa eval run --config $(CONFIG) --split $(SPLIT) --retrieval-only

eval:             ## full run with generation: make eval CONFIG=... SPLIT=dev
	uv run codeqa eval run --config $(CONFIG) --split $(SPLIT)

eval-judge:       ## LLM-judge a run in place: make eval-judge RUN=eval/results/x__test.json
	uv run codeqa eval judge $(RUN)

eval-report:      ## rebuild the ablation tables in eval/RESULTS.md
	uv run codeqa eval report
