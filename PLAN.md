# Plan until the exam (Tuesday 15 Dec 2026)

Rule: keep every part **small and working**, measure it, write down *why*. Write ~10 eval queries every day.

## Thu 10 Dec: data + ingestion (A)
- [ ] Run `scripts/download_sec.py`, check `manifest.jsonl` (~50–60 docs)
- [ ] Add 3–5 PDFs by hand (docs/DATASET.md)
- [ ] `classify.py` (rules on form type + TF-IDF/LogReg as a check), `dedup.py` (SHA-1 + MinHash)
- [ ] `chunking.py`, `entities.py` (spaCy NER + pattern relations: competitor/customer/supplier)
- [ ] `store.py` with incremental add
- [ ] Write eval queries q001–q010

## Fri 11 Dec: retrieval (B) + fine-tuning (C)
- [ ] BM25 from scratch + test vs. rank_bm25
- [ ] Dense (MiniLM + FAISS Flat/HNSW), temporal filter, entity graph, RRF hybrid
- [ ] Router (rules + small intent classifier)
- [ ] Start NLI fine-tuning of deberta-v3-small (runs while you code); baseline = zero-shot / TF-IDF+LogReg
- [ ] Eval queries q011–q020

## Sat 12 Dec: reasoning (D, E, F) + app
- [ ] Query decomposition, evidence merging
- [ ] Contradiction detection with period/entity/scope/unit checks
- [ ] Answer generation with sections (facts / conflicts / inferences / missing / uncertainty) + citations
- [ ] Verifier: claim split → NLI vs. cited evidence → retry → abstain
- [ ] Streamlit app wired up
- [ ] Eval queries q021–q035

## Sun 13 Dec: evaluation + experiments (G)
- [ ] Eval queries q036–q050+, verify every reference answer against the source
- [ ] `run_eval.py`: metrics per strategy, per query type
- [ ] Ablation (−router, −verifier, −decomposition)
- [ ] Part G grid: chunk size, top-k, embedding model, Flat vs. HNSW, LLM size, context length, latency
- [ ] Failure analysis: collect 5+ concrete failures with explanation

## Mon 14 Dec: write-up + rehearsal
- [ ] REPORT.md, README, AI_USAGE.md complete
- [ ] Fresh clone → install → run, to prove it is reproducible
- [ ] Repo public / accessible, link submitted on eCampus
- [ ] Rehearse 5-minute demo + BM25 formula + architecture diagram

## Fallbacks if time runs out
- No time for the graph retriever → relationship queries via entity metadata filter on BM25 (still 3+ approaches)
- Fine-tuning too slow → LoRA on a smaller model, or 20k MNLI samples, 1 epoch
- LLM too slow on laptop → smaller model (qwen2.5:1.5b) and report the trade-off in Part G
