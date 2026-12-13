# Demo video script (about 3 minutes)

Goal: show in three minutes that answers are **grounded**, **cited**, **honest when the answer
is not in the code**, and that every design choice was **measured**.

Before recording:
- Run `make up` once and let `pallets/flask` finish indexing, so nothing waits on camera.
- Close the browsers you are not recording in. On an 8 GB laptop this roughly halves answer time.
- Zoom the browser to about 125% so the code in citations is readable.
- Re-check the numbers quoted at 2:15 against `eval/RESULTS.md` after the dataset review.

| time | on screen | say |
|---|---|---|
| 0:00 | Terminal: `make up` | "One command starts everything. It runs locally with open models: no API keys, no cost." |
| 0:15 | UI, sidebar: flask is ready | "I point it at any public GitHub repository. Flask is already indexed: about 1,300 chunks, one per function or class." |
| 0:30 | Ask: *Where is the session cookie signed?* | "A plain-English question." |
| 0:45 | Answer with claims; expand a citation | "Every claim cites exact lines. Click one and you see the code it is based on, with line numbers. The model cites block numbers, not file paths, so it cannot invent a file." |
| 1:10 | Ask: *How does Flask handle OAuth login?* | "Now a trap: Flask has no OAuth." |
| 1:20 | "Not found in the indexed code" | "It says so instead of making something up." |
| 1:35 | An answer with an "unverified" badge or a red "names do not exist" warning (express: *How does Express locate view template files?* usually triggers one) | "A deterministic verifier checks every name in backticks against the repository. Here the model mentioned a function that does not exist, and the UI flags it instead of hiding it." |
| 2:00 | Index a new repo: paste `https://github.com/encode/httpx`, show the progress bar | "Indexing any repository takes a couple of minutes on a laptop." |
| 2:15 | README: ablation table and chart | "The part I care most about: 120 questions with gold code locations over three repositories, and one row per design choice. Retrieval recall at 5 went from 34% to 70%. Some ideas, like a reranker and query expansion, did not help, so they are not in the pipeline." |
| 2:45 | README: architecture diagram | "Plain Python, no framework: tree-sitter chunking, hybrid BM25 and embedding search, a source-file prior, structured generation and a citation verifier. Everything is tested." |
| 3:00 | end | |

Backup questions that answer well (all checked against the eval set):
- flask: "What happens when a view function raises an exception?", "How does `url_for` build URLs?"
- express: "How does `res.json` set the Content-Type?", "Where is the ETag generated?"
- httpx: "How are redirects followed?", "Where are request timeouts enforced?"
