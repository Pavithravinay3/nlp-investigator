# Module map → exam requirements

```
src/investigator/
├── ingestion/
│   ├── loaders.py      A  HTML / PDF / JSON / TXT → Document   (DONE)
│   ├── classify.py     A  doc type: annual report / quarterly / earnings release / financial facts / other
│   ├── dedup.py        A  exact (SHA-1) + near-duplicate (MinHash + LSH via datasketch)
│   ├── chunking.py     A  token-based chunks with overlap, keep section headings ("Item 7. MD&A")
│   ├── entities.py     A/C  NER (spaCy baseline vs. transformer NER) + simple relation extraction
│   └── store.py        A  SQLite/JSONL metadata store, incremental add without rebuild
├── retrieval/          B  bm25.py (from scratch), dense.py, temporal.py, graph.py, hybrid.py, router.py
├── nlu/
│   ├── intent.py       C  query intent: factual / temporal / comparison / relationship / multi-hop
│   ├── nli_finetune.py C  fine-tune deberta-v3-small on NLI (MNLI subset + FinNLI-style pairs) — TRAINED COMPONENT
│   └── similarity.py   C  semantic similarity (sentence-transformers)
├── reasoning/
│   ├── decompose.py    D  split complex query → sub-queries → retrieve each → merge evidence
│   ├── contradictions.py E  NLI "contradiction" + checks for different period / entity / scope / unit
│   ├── generate.py     D/E answer with sections: Facts · Conflicts · Inferences · Missing · Uncertainty
│   └── verify.py       F  split answer into claims → NLI each claim vs. cited evidence → retry or abstain
└── pipeline.py            glues everything; used by app/ and eval/
```

Contradiction rule of thumb (E): two statements only **genuinely** contradict if the
**entity**, **period**, **metric definition** (GAAP vs. non-GAAP, segment vs. total) and
**unit/scale** all match. Otherwise label as "different period / entity / scope / terminology".
