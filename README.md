# Codebase Q&A Assistant

Ask plain-English questions about any public GitHub repository and get answers that cite the
exact files and line ranges they rely on. When the answer isn't in the code, it says so.
It runs fully locally with free, open-source models.

> **Status: Phase 3 (precision).** tree-sitter chunks with file/symbol headers, hybrid BM25 + dense retrieval fused with RRF, and a source-file prior; reranking, context expansion and query expansion were measured and are available as options.
> See [eval/RESULTS.md](eval/RESULTS.md) for the dataset, the ablation table and findings.

## Quickstart (development)

```bash
make install        # uv sync
make check          # ruff + mypy (strict) + unit tests
make eval-fetch     # clone the pinned eval repos into data/repos/
make eval-validate  # every gold reference must resolve at its pinned commit
uv run codeqa scan pallets/flask   # see what would be indexed in any repo

# needs Ollama running locally
ollama pull qwen2.5-coder:3b && ollama pull nomic-embed-text
uv run codeqa ask pallets/flask "Where is the session cookie written?"
make eval-retrieval SPLIT=dev      # retrieval metrics only (fast once indexed)
make eval SPLIT=test               # full run with generation, then: make eval-report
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
  eval/runner.py    run a config over the eval set; every answer is stored for re-scoring
  chunking/         line-window chunker (baseline)
  index/            embedders (Ollama, fastembed) + exact cosine-similarity index, cached on disk
  generation/       prompt building, citation parsing, abstention detection
  pipeline.py       retrieve -> generate; shared by CLI, eval and (later) the API
configs/            one YAML per experiment = one row of the ablation table
eval/
  repos.yaml        pinned repos (tag + commit SHA)
  datasets/*.yaml   120 questions with gold locations and key facts
```
