# Codebase Q&A Assistant

Ask plain-English questions about any public GitHub repository ("Where is the session cookie
signed?", "What happens when a request times out?") and get an answer in which **every claim
cites the exact file and lines it comes from**. When the answer is not in the code, it says so.

Everything runs locally on a laptop with free, open-source models: no API keys, no cost.

<!-- demo video: add the link here once recorded (script: docs/demo-script.md) -->

## Results

Measured on 120 questions over three real repositories (flask, httpx, express) pinned to exact
commits, split into dev (for tuning) and test (reported here). Every number below is from
[`eval/RESULTS.md`](eval/RESULTS.md), regenerated from saved runs by `make eval-report`.

| test split (72 questions) | naive baseline | final pipeline |
|---|---:|---:|
| Retrieval Recall@5 (gold code in the top 5) | 33.6% | **69.7%** |
| Retrieval MRR | 0.285 | **0.690** |
| Answers that cite code | 6.7% | **96.5%** |
| Citations pointing at real lines (validity) | 66.7% | **100%** |
| Citations overlapping the gold code (precision) | 33.3% | **73.0%** |
| Gold code cited (citation recall) | 1.1% | **55.3%** |
| Refusals on answerable questions | 21.1% | **0.0%** |
| Abstention F1 on unanswerable questions | 0.683 | **0.800** |
| Key facts conveyed (LLM judge, not yet human-calibrated) | - | 72.5% |
| Cited claims supported by the cited code (LLM judge) | - | 91.9% |
| Median latency per answer (M1, 8 GB) | 22.0 s | 12.7 s |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="eval/ablation-dark.svg">
  <img alt="Recall@5 after each design step: baseline 33.6%, AST chunks 36.4%, headers 50.0%, BM25 hybrid 57.6%, source-file prior 69.7%; reranking 68.9% and query expansion 69.0% were not adopted" src="eval/ablation-light.svg">
</picture>

Every design choice was added as its own row and kept only if it helped (paired bootstrap,
10,000 resamples). Three ideas that usually make the list (a cross-encoder reranker, LLM query
expansion and symbol-graph context expansion) were built, measured, and **left out** because
they did not pay for their cost here. Why each choice was kept or dropped is in
[`eval/RESULTS.md`](eval/RESULTS.md#findings).

## How it works

```mermaid
flowchart LR
  subgraph Indexing ["Indexing (once per repo@commit)"]
    A[GitHub URL] --> B[shallow clone<br/>pinned SHA]
    B --> C[file filter<br/>skips logged]
    C --> D[tree-sitter chunks<br/>one per function/class]
    D --> E[embeddings<br/>nomic-embed-text]
    D --> F[BM25<br/>code tokenizer]
  end
  subgraph Answering
    Q[question] --> G[dense + BM25<br/>fused with RRF]
    E -.-> G
    F -.-> G
    G --> H[source-file prior<br/>tests and docs x0.5]
    H --> I[top 5 as numbered blocks]
    I --> J[qwen2.5-coder 3B<br/>JSON: answer, claims,<br/>block citations]
    J --> K[verifier<br/>citations + identifiers]
    K --> R[answer with<br/>verified citations]
  end
```

- **Chunking along code structure.** tree-sitter splits Python, JavaScript and TypeScript into
  one chunk per function, method or class (large classes become a header plus methods). Each
  chunk is indexed with a short header (`File: src/flask/app.py` / `method: Flask.wsgi_app`),
  because a method body on its own does not say where it lives. Headers were the largest
  single retrieval gain (+13.6 points Recall@5).
- **Hybrid search.** Embeddings find conceptual matches ("how are retries handled?"), BM25 with
  a tokenizer that splits `snake_case` and `camelCase` finds exact identifiers. Reciprocal Rank
  Fusion combines them using ranks only, so no score calibration is needed.
- **Source-file prior.** Tests and docs repeat the names of the code they describe and crowded
  the implementation out of the top results. Halving their fused score lifted Recall@5 by 12
  points (p < .001).
- **Citations by construction.** The model sees numbered code blocks and must return JSON
  (Ollama's schema-constrained output) whose citations are block numbers, so it cannot cite a
  file or line range it was not shown.
- **Deterministic verifier.** Plain code, no LLM: every citation must name a block that was in
  the context, and every identifier in backticks must exist somewhere in the repository.
  Claims that fail are kept but marked *unverified* in the UI. On the test split it flagged
  names like `UnimplementedMethodError` (invented) and third-party packages the model
  suggested for features the repository does not have.

## Run it

Requirements: [Docker](https://www.docker.com/) and [Ollama](https://ollama.com) (native, so it
can use the Apple GPU; Docker on macOS cannot). 8 GB of RAM is enough; close your browser
while it answers for the best speed.

```bash
make up
```

This checks that Ollama is running, pulls the two models if missing (`qwen2.5-coder:3b`,
`nomic-embed-text`, about 2.2 GB), and starts:

- **UI** at http://localhost:8501: index a repository, ask questions, expand citations to
  see the cited code with line numbers.
- **API** at http://localhost:8000 (interactive docs at `/docs`).

Flask is indexed on startup (`CODEQA_PRELOAD`). Indexing a medium-sized repository takes a few
minutes on a laptop and is cached on disk. On Linux with a GPU, or to keep everything in
containers: `CODEQA_OLLAMA_URL=http://ollama:11434 make up`.

```bash
curl -X POST localhost:8000/repos -H 'content-type: application/json' -d '{"repo": "encode/httpx"}'
curl localhost:8000/repos/encode__httpx          # status and progress
curl -X POST localhost:8000/repos/encode__httpx/ask -H 'content-type: application/json' \
     -d '{"question": "How are redirects followed?"}'
```

The answer contains `answer`, `answerable`, and `claims[]`, each with `verified`,
`unknown_identifiers` and `citations[]` (`path`, `start`, `end` and the cited `code`).

## Evaluation

```bash
make install && make check            # deps, ruff, strict mypy, 200+ unit tests
make eval-fetch && make eval-validate # clone pinned repos; every gold span must resolve
make eval-retrieval CONFIG=configs/default.yaml SPLIT=dev   # retrieval only, fast
make eval CONFIG=configs/default.yaml SPLIT=test            # with generation
make eval-judge RUN=eval/results/default__test.json         # LLM judge, cached
make eval-report                      # rebuild RESULTS.md tables and the chart
```

- **Dataset** (`eval/datasets/*.yaml`): 120 questions, 40 per repository: lookup, conceptual,
  multi-hop and *unanswerable but plausible* (e.g. OAuth in a framework that has none). Gold
  locations are symbol names resolved to line ranges at the pinned commit, so they cannot
  silently drift. A stratified split puts 48 in dev and 72 in test.
- **Metrics** are implemented by hand in `src/codeqa/eval/metrics.py` (no RAGAS), each with
  hand-computed unit tests: span-level Recall@k, MRR, nDCG, citation validity, precision and
  recall, abstention precision, recall and F1, Cohen's kappa, paired bootstrap.
- **One YAML per experiment** (`configs/`) is one row of the ablation table, so every number is
  reproducible. Each run stores every answer, so runs can be re-scored later.
- **LLM judge** (`phi3`, a different model family from the generator) scores key-fact recall
  and faithfulness. `codeqa eval label-sheet` produces 30 blind items to label by hand, and
  `codeqa eval kappa` measures the judge's agreement with them.

## Design decisions

| decision | why | trade-off |
|---|---|---|
| No LangChain / LlamaIndex | about 2,500 lines of pipeline code I can explain, test and ablate step by step | more glue code |
| Exact NumPy search, not a vector DB | ~1,000 chunks per repo: milliseconds, never misses | not for millions of chunks |
| Ollama on the host, not in Docker | Docker on macOS has no GPU access: 5-10x slower | one native install |
| `qwen2.5-coder:3b` | fits in 8 GB next to Docker and an IDE | weaker reasoning than 7B+ |
| Citations by block number | the model cannot invent a path | it can still cite the wrong block (precision 73%) |
| Verifier marks, does not delete | the user sees what was unsupported | the UI must show the badge clearly |
| No abstain gate | tuned on dev, it refused more answerable questions than it caught unanswerable ones | unanswerable questions still cost an LLM call |

## Limitations

- **The question set is a draft.** It was written semi-automatically and has not yet been
  fully reviewed by a second person. Numbers may shift after review.
- **Small samples.** 72 test questions: differences under ~8 points are usually not
  significant, which is why every comparison in `RESULTS.md` reports a confidence interval.
- **The source-file prior is partly a property of the dataset.** Every gold answer is in source
  code, so the benchmark rewards ranking source above docs more than real use would ("how do I
  configure X?" is often best answered by docs). Docs are down-weighted, not removed.
- **AST chunking covers Python, JavaScript and TypeScript.** Other languages fall back to
  line windows.
- **Single-user demo service.** Repository state lives in memory (indexes are on disk); no
  auth, no streaming responses.

## Project layout

```
src/codeqa/
  ingest/         clone at a pinned commit; decide which files to index (every skip logged)
  chunking/       tree-sitter chunker (Python/JS/TS) and line-window fallback
  index/          embedders, exact cosine index, BM25 with a code tokenizer
  retrieval.py    dense / BM25 / hybrid (RRF), source prior, optional rerank and query expansion
  context.py      symbol table and callee expansion (measured, off by default)
  generation/     naive prompt (baseline) and grounded JSON prompt
  verify.py       citation and identifier verifier
  pipeline.py     retrieve -> build context -> generate -> verify
  service.py      background indexing and answering, used by the API
  api.py          FastAPI app
  eval/           dataset, gold resolution, metrics, runner, judge, report, chart
ui/app.py         Streamlit UI (talks to the API only)
configs/          one YAML per experiment; default.yaml is what the app runs
eval/             pinned repos, questions, run files, RESULTS.md, chart
tests/            unit tests with a fixture repo, a fake LLM and a fake embedder
```
