# Evaluation results

Each design choice adds a row, measured on the same dataset so rows are directly comparable.
Thresholds are tuned on **dev**; headline numbers are reported on **test**.

## Dataset

120 questions over three repositories pinned to exact commits (`eval/repos.yaml`).
Gold locations are symbol names, resolved to line ranges at the pinned commit (`make eval-validate`).

| repo | pinned | lookup | conceptual | multi-hop | unanswerable | dev | test |
|---|---|---:|---:|---:|---:|---:|---:|
| flask | pallets/flask@3.1.3 | 14 | 10 | 8 | 8 | 16 | 24 |
| httpx | encode/httpx@0.29.0 | 14 | 10 | 8 | 8 | 16 | 24 |
| express | expressjs/express@v5.3.0 | 14 | 10 | 8 | 8 | 16 | 24 |
| **all** | | **42** | **30** | **24** | **24** | **48** | **72** |

Status: **draft, pending human review.**

## Ablation table

| # | configuration | R@5 (span) | R@10 (file) | MRR | nDCG@10 | cit. validity | cit. precision | key-fact recall | abstain F1 | p50 latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | _no runs yet: Phase 1 adds the baseline_ | | | | | | | | | |
