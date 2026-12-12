.PHONY: install test test-all lint typecheck check eval-fetch eval-validate eval-stats eval-review \
        models eval eval-retrieval eval-report

CONFIG ?= configs/phase1_baseline.yaml
SPLIT ?= dev

install:          ## install dependencies into .venv
	uv sync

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

models:           ## pull the local LLM used for generation
	ollama pull qwen2.5-coder:3b

eval-retrieval:   ## score retrieval only (no LLM): make eval-retrieval CONFIG=... SPLIT=dev
	uv run codeqa eval run --config $(CONFIG) --split $(SPLIT) --retrieval-only

eval:             ## full run with generation: make eval CONFIG=... SPLIT=dev
	uv run codeqa eval run --config $(CONFIG) --split $(SPLIT)

eval-report:      ## rebuild the ablation tables in eval/RESULTS.md
	uv run codeqa eval report
