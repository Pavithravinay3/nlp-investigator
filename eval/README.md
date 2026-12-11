# Evaluation set (≥ 50 queries)

File: `eval/queries.jsonl`, one JSON object per line:

```json
{"id": "q001",
 "type": "exact | semantic | temporal | relationship | multi_hop | contradiction | unanswerable",
 "query": "...",
 "reference_answer": "...",
 "evidence": [{"local_path": "data/raw/html/....html", "quote": "exact sentence from the filing"}],
 "requires_multi_doc": true,
 "verified_by": "your name, date, how (re-read source / cross-checked XBRL value)"}
```

Rules from the exam PDF:
- **Write every reference answer yourself from the source document** and record the supporting quote. Never let an LLM produce the ground truth unchecked.
- Keep these queries out of any training/tuning (e.g. don't tune thresholds on them; use a separate small `dev_queries.jsonl` for tuning).
- Suggested mix: 10 exact, 10 semantic, 8 temporal, 7 relationship, 10 multi-hop, 5 contradiction, 5 unanswerable (tests abstention).

Metrics to report (`run_eval.py`):
- Retrieval: Recall@k, MRR, nDCG@10 — per strategy and per query type
- Answer: exact-match / token-F1 for short factual answers, claim-level faithfulness (% claims supported), abstention accuracy on unanswerable queries
- Verifier (F), evaluated **independently**: precision/recall of flagging unsupported claims on a hand-labelled set of claims
- Runtime: latency per stage (retrieval, generation, verification)
- Ablation: full system vs. without router / without verifier / without decomposition
