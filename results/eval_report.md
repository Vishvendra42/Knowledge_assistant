# Evaluation report

Generated 2026-11-29 22:50 in 49.4s by `eval/run_eval.py` (questions: `eval/questions.jsonl`).

## 1. Retrieval quality (answerable questions only)

n = 41 answerable questions

| Config | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| dense | 0.610 | 0.878 | 0.724 |
| bm25 | 0.780 | 0.951 | 0.846 |
| hybrid | 0.683 | 0.951 | 0.799 |
| hybrid + rerank | 0.805 | 0.976 | 0.882 |

## 2. Abstention threshold sweep (best dense cosine similarity)

| Threshold | Answer rate (answerable) | False-answer rate (unanswerable) |
|---|---|---|
| 0.20 | 1.000 | 1.000 |
| 0.25 | 1.000 | 1.000 |
| 0.30 | 1.000 | 0.905 |
| 0.35 | 1.000 | 0.857 |
| 0.40 | 1.000 | 0.857 |
| 0.45 | 1.000 | 0.619 |
| 0.50 | 0.976 | 0.333 |
| 0.55 | 0.927 | 0.286 |
| 0.60 | 0.732 | 0.143 |
| 0.65 | 0.537 | 0.048 |
| 0.70 | 0.220 | 0.000 |

**Recommended:** `ABSTAIN_THRESHOLD=0.65` — highest answer rate with false-answer rate ≤ 10%. Add that line to `.env`.

## 3. Latency, hybrid + rerank, provider `extractive` (ms, 62 queries)

| Stage | p50 | p95 |
|---|---|---|
| retrieve | 3.4 | 3.7 |
| rerank | 455.8 | 475.8 |
| generate | 0.1 | 0.2 |
| total | 460.4 | 480.3 |

## 4. Dataset and config

- PDFs: 4 · chunks: 178
- Questions: 62 (41 answerable, 21 unanswerable)
- Embedder: `sentence-transformers/all-MiniLM-L6-v2` · reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` · device: `cpu`
- chunk_chars=800, overlap_sentences=1, candidate_k=20, rrf_k=60, abstain_threshold (used for latency run)=0.35
- Seed: 0
- Versions: python 3.11.18, numpy 2.4.6, faiss-cpu 1.16.0, torch 2.15.0, sentence-transformers 6.3.0, transformers 5.24.1, rank-bm25 0.2.2, pypdf 7.2.0
