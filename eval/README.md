# Evaluation

## 1. Build the evaluation set (≥ 50 queries)

```
python eval/make_candidates.py
```
Proposes candidates in `eval/candidates.jsonl`:
- **exact / temporal / multi-hop**: reference numbers come from the structured XBRL data, and a matching
  quote must be found in the 10-K text: two independent sources agree.
- **unanswerable**: questions the corpus cannot answer (tests abstention).
- **relationship**: from extracted relations. **These must be checked**: the extraction can be wrong.

Then, for each candidate:
1. open the source file (`local_path`) and find the quote, then check the reference answer;
2. set `"status": "verified"` and fill `"verified_by"` (your name, date, what you checked),
   or fix it, or set `"status": "rejected"`;
3. copy the accepted lines into `eval/queries.jsonl`.

Write by hand (same JSON format): about **10 semantic** questions (risks, strategy, demand: answer
from Item 1A / Item 7 text) and about **5 contradiction** questions (press release vs 10-K, GAAP vs
non-GAAP, quarter vs year). Target mix: 10 exact, 10 semantic, 8 temporal, 7 relationship,
10 multi-hop, 5 contradiction, 5 unanswerable.

Rules (from the exam): reference answers are checked against the source by you, never copied from
an LLM unchecked; evaluation queries are never used to tune thresholds.

## 2. Run

| Command | What | Output |
|---|---|---|
| `python eval/run_eval.py --retrieval` | hit@k, MRR, nDCG, evidence recall for all 6 strategies, per query type | `experiments/eval_retrieval.json` |
| `python eval/run_eval.py --answers --ablation` | full system vs no decomposition / no verifier / no router / BM25 only | `experiments/eval_answers.json` |
| `python eval/verifier_eval.py` | verifier alone: precision/recall of catching wrong numbers, years, companies, negations | `experiments/verifier_eval.json` |
| `python experiments/part_g.py --retrieval` | chunk size × top-k, embedding models, Flat vs HNSW | `experiments/part_g_retrieval.json` |
| `python experiments/part_g.py --generation` | LLM size × context length (latency vs quality) | `experiments/part_g_generation.json` |

Per-query results for the failure analysis: `experiments/eval_per_query.csv`.
