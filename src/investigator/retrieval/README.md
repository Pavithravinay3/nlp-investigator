# Retrieval (Requirement B)

| File | Approach | Good for |
|---|---|---|
| `bm25.py` | Lexical, **from scratch** | exact terms, tickers, numbers, product names ("H100", "Item 1A") |
| `dense.py` | Semantic: sentence-transformers + FAISS (Flat vs. HNSW) | paraphrases ("how did sales develop" ≈ "revenue increased") |
| `temporal.py` | Metadata filter / boost on `report_date`, `filing_date` | "in fiscal 2024", "latest quarter", "between 2023 and 2025" |
| `graph.py` | Entity-relation graph (from NER + relation extraction) | "which companies mention NVIDIA as a competitor?" |
| `hybrid.py` | Reciprocal Rank Fusion: `score(d) = Σ 1 / (k + rank_i(d))` | combining the above |
| `router.py` | Picks / weights approaches from query features (intent classifier + rules) | the "adaptive" part |

Router signals to implement:
- quoted phrases, tickers, numbers, form names → weight BM25 up
- years, quarters, "latest", "before/after" → add temporal filter
- two or more known entities + relation words ("supplier", "competitor", "customer") → add graph retrieval
- otherwise → hybrid BM25 + dense

The examiner must be able to **compare strategies** in the app, so every retriever has the same interface:
`search(query: str, k: int) -> list[(chunk_id, score)]`.
