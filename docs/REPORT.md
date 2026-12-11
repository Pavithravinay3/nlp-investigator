# Technical Report — Multi-Document Investigation System

> Outline matches the exam requirements. Fill every section with **your own** reasoning and **measured** numbers.

## 1. Introduction and problem statement
## 2. Dataset (summary; details in DATASET.md)
## 3. System architecture
- Diagram: ingestion → store/indexes → router → retrievers → decomposition → generation → contradiction analysis → verification → UI
## 4. Methodology and design decisions
### 4.1 Document processing (A): formats, classification, dedup, NER/relations, metadata, incremental updates, text representation
### 4.2 Adaptive retrieval (B): BM25 derivation, dense retrieval, temporal, graph, fusion, router logic
### 4.3 Transformer components (C): tasks, model choice, fine-tuning setup, baseline comparison
### 4.4 Multi-step retrieval (D): decomposition, evidence combination, proof that answers need several documents
### 4.5 Contradiction and evidence intelligence (E)
### 4.6 Self-evaluating generation (F): claim verification, retry, abstention
## 5. Resource-constrained optimisation (G): tables + trade-offs + final configuration
## 6. Evaluation
### 6.1 Evaluation set construction and verification
### 6.2 Retrieval results (per strategy, per query type)
### 6.3 Answer quality and verifier evaluation
### 6.4 Baselines
### 6.5 Ablation study
### 6.6 Runtime
## 7. Failure analysis (concrete cases + causes)
## 8. Limitations
## 9. Conclusions and recommendations
## References
