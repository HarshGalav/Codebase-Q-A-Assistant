# Codebase Q&A Assistant

Ask plain-English questions about any public GitHub repository and get answers that cite the
exact files and line ranges they rely on. When the answer isn't in the code, it says so.
It runs fully locally with free, open-source models.

> **Status: Phase 0 (scaffold and evaluation harness).** No retrieval or LLM yet.
> See [eval/RESULTS.md](eval/RESULTS.md) for the dataset and, from Phase 1 on, the ablation table.

## Quickstart (development)

```bash
make install        # uv sync
make check          # ruff + mypy (strict) + unit tests
make eval-fetch     # clone the pinned eval repos into data/repos/
make eval-validate  # every gold reference must resolve at its pinned commit
uv run codeqa scan pallets/flask   # see what would be indexed in any repo
```

## Layout

```
src/codeqa/
  spans.py          Span: a file + line range, which retrieval returns and citations point to
  ingest/fetch.py   shallow clone at a commit, cached by SHA
  ingest/files.py   which files to index; every skip is recorded with a reason
  eval/dataset.py   question schema, loader, stratified dev/test split
  eval/gold.py      resolve gold symbols (Python via ast, JS/TS via tree-sitter) to line ranges
  eval/metrics.py   recall@k, MRR, nDCG, citation validity/precision, abstention F1, Cohen's kappa
eval/
  repos.yaml        pinned repos (tag + commit SHA)
  datasets/*.yaml   120 questions with gold locations and key facts
```
