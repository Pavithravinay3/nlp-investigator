"""
Part G: resource-constrained optimisation - measured trade-offs.

  python experiments/part_g.py --retrieval      # chunk size x top-k, embedding models, Flat vs HNSW (~10-20 min CPU)
  python experiments/part_g.py --generation     # LLM size x context length (needs the Ollama models pulled)

Retrieval experiments use the verified evaluation queries (eval/queries.jsonl) and the same
relevance judgement as eval/run_eval.py. Each configuration re-chunks the cached document text
and builds its own BM25 + dense index in memory (embeddings cached per config in experiments/_cache).
Results -> experiments/part_g_*.json  (+ printed tables to copy into the report)
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))
import yaml  # noqa: E402
from common import is_relevant, load_queries, ranking_metrics, token_f1, answer_text  # noqa: E402

from investigator.ingestion.chunking import chunk_document  # noqa: E402
from investigator.retrieval.bm25 import BM25  # noqa: E402
from investigator.retrieval.dense import DenseRetriever  # noqa: E402

EXP = ROOT / "experiments"
CACHE = EXP / "_cache"
KS = [3, 5, 10, 20]


def load_docs():
    from build_index import cached_load
    db = sqlite3.connect(ROOT / "data/processed/store.db")
    docs = []
    for src, meta in db.execute("SELECT source_path, meta_json FROM documents"):
        p = Path(src)
        if p.exists():
            docs.append(cached_load(p, json.loads(meta or "{}")))
    return docs


def build(docs, size, model):
    ids, texts, seen = [], [], set()
    for d in docs:
        for c in chunk_document(d.doc_id, d.text, size, max(16, size // 6), d.metadata):
            key = c.text.lower()
            if key in seen:                      # exact duplicates removed, like the real pipeline
                continue
            seen.add(key)
            ids.append(c.chunk_id)
            texts.append(c.text)
    t = time.time()
    bm = BM25()
    bm.add_many(zip(ids, texts))
    t_bm = time.time() - t
    t = time.time()
    dense = DenseRetriever(model, CACHE / f"cs{size}", "flat")
    dense.build(ids, texts)
    t_dense = time.time() - t
    return {"ids": ids, "text": dict(zip(ids, texts)), "bm25": bm, "dense": dense,
            "n_chunks": len(ids), "bm25_build_s": round(t_bm, 2), "embed_s": round(t_dense, 1),
            "avg_words": round(st.mean(len(x.split()) for x in texts), 1)}


def rrf(lists, k=60):
    sc = {}
    for hits in lists:
        for r, (cid, _) in enumerate(hits, 1):
            sc[cid] = sc.get(cid, 0) + 1 / (k + r)
    return sorted(sc.items(), key=lambda x: -x[1])


def evaluate(idx, queries, method):
    res = {k: [] for k in KS}
    lat = []
    for q in queries:
        t = time.time()
        if method == "bm25":
            hits = idx["bm25"].search(q["query"], max(KS))
        elif method == "dense":
            hits = idx["dense"].search(q["query"], max(KS))
        else:
            hits = rrf([idx["bm25"].search(q["query"], 60), idx["dense"].search(q["query"], 60)])[:max(KS)]
        lat.append((time.time() - t) * 1000)
        rels = [is_relevant(idx["text"][cid], q["evidence"]) for cid, _ in hits]
        for k in KS:
            res[k].append(ranking_metrics(rels, len(q["evidence"]), k))
    out = {f"hit@{k}": round(st.mean(m[f"hit@{k}"] for m in res[k]), 3) for k in KS}
    out["mrr"] = round(st.mean(m["mrr"] for m in res[max(KS)]), 3)
    out["ndcg@10"] = round(st.mean(m["ndcg@10"] for m in res[10]), 3)
    out["latency_ms"] = round(st.median(lat), 1)
    return out


def retrieval_experiments(cfg, queries):
    docs = load_docs()
    print(f"{len(docs)} documents, {len(queries)} queries with evidence\n")
    base_model = cfg["retrieval"]["embedding_model"]
    results = {"chunk_size": {}, "embedding_model": {}, "index": {}}

    print("== Chunk size x top-k (hybrid = BM25 + dense with RRF)")
    for size in (128, 256, 384, 512):
        idx = build(docs, size, base_model)
        row = {m: evaluate(idx, queries, m) for m in ("bm25", "dense", "hybrid")}
        results["chunk_size"][size] = {**{k: idx[k] for k in ("n_chunks", "avg_words", "bm25_build_s", "embed_s")}, **row}
        print(f"  {size:4} tokens: chunks={idx['n_chunks']:6}  embed={idx['embed_s']}s  "
              + "  ".join(f"{m}: hit@5={row[m]['hit@5']} hit@10={row[m]['hit@10']} mrr={row[m]['mrr']}" for m in row))

    size = cfg["chunking"]["chunk_size_tokens"]
    print(f"\n== Embedding models (chunk size {size}, dense only)")
    for model in ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2"):
        try:
            CACHE_M = CACHE / f"cs{size}"
            idx = build(docs, size, model)
            r = evaluate(idx, queries, "dense")
            results["embedding_model"][model] = {"embed_s": idx["embed_s"], **r}
            print(f"  {model:42} embed={idx['embed_s']}s  hit@10={r['hit@10']}  mrr={r['mrr']}  latency={r['latency_ms']}ms")
        except Exception as e:                    # noqa: BLE001
            print(f"  {model}: failed ({e})")

    print(f"\n== Exact (Flat) vs approximate (HNSW) index, {base_model}, chunk size {size}")
    import faiss
    import numpy as np
    idx = build(docs, size, base_model)
    vecs = idx["dense"].vecs
    flat = faiss.IndexFlatIP(vecs.shape[1])
    flat.add(vecs)
    qv = idx["dense"].encoder([q["query"] for q in queries], is_query=True)
    t = time.time()
    _, gold = flat.search(qv, 10)
    flat_ms = (time.time() - t) * 1000 / len(queries)
    results["index"]["flat"] = {"ms_per_query": round(flat_ms, 3), "recall_vs_exact@10": 1.0}
    print(f"  flat          {flat_ms:.3f} ms/query  recall=1.000")
    for ef in (16, 64, 256):
        h = faiss.IndexHNSWFlat(vecs.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        t = time.time()
        h.add(vecs)
        build_s = time.time() - t
        h.hnsw.efSearch = ef
        t = time.time()
        _, approx = h.search(qv, 10)
        ms = (time.time() - t) * 1000 / len(queries)
        rec = float(np.mean([len(set(a) & set(g)) / 10 for a, g in zip(approx, gold)]))
        results["index"][f"hnsw_ef{ef}"] = {"ms_per_query": round(ms, 3), "recall_vs_exact@10": round(rec, 3),
                                            "build_s": round(build_s, 2)}
        print(f"  hnsw ef={ef:<4} {ms:.3f} ms/query  recall={rec:.3f}  build={build_s:.2f}s")
    (EXP / "part_g_retrieval.json").write_text(json.dumps(results, indent=2))
    print("\nSaved experiments/part_g_retrieval.json")


def generation_experiments(cfg, queries, models, contexts, limit):
    from investigator.pipeline import Investigator
    from investigator.reasoning.llm import LLM
    qs = [q for q in queries if q["type"] != "unanswerable"][:limit]
    inv = Investigator(cfg)
    results = {}
    for model in models:
        llm = LLM(model, 0.0)
        if not llm.available:
            print(f"  {model}: not available (run: ollama pull {model})")
            continue
        inv.llm = llm
        for ctx in contexts:
            inv.cfg["generation"]["max_context_tokens"] = ctx
            lat, f1, faith = [], [], []
            for q in qs:
                r = inv.ask(q["query"])
                lat.append(r["timings"].get("generation", 0))
                f1.append(token_f1(answer_text(r), q["reference_answer"]))
                faith.append(r["verification"]["supported_ratio"])
            key = f"{model} | ctx {ctx}"
            results[key] = {"gen_latency_s_median": round(st.median(lat), 2), "token_f1": round(st.mean(f1), 3),
                            "faithfulness": round(st.mean(faith), 3), "n": len(qs)}
            print(f"  {key:40} {results[key]}")
    (EXP / "part_g_generation.json").write_text(json.dumps(results, indent=2))
    print("Saved experiments/part_g_generation.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--generation", action="store_true")
    ap.add_argument("--models", nargs="+", default=["qwen2.5:1.5b-instruct", "qwen2.5:3b-instruct"])
    ap.add_argument("--contexts", nargs="+", type=int, default=[1000, 3000])
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    queries = [q for q in load_queries() if q["evidence"]]
    if args.retrieval:
        retrieval_experiments(cfg, queries)
    if args.generation:
        generation_experiments(cfg, load_queries(), args.models, args.contexts, args.limit)
    if not (args.retrieval or args.generation):
        ap.print_help()


if __name__ == "__main__":
    main()
