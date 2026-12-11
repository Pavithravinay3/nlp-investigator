"""
Quick test of the from-scratch BM25 on the real downloaded filings.
Splits each document into ~200-word passages (proper chunking comes later in chunking.py).

Usage:
    python scripts/try_bm25.py "NVIDIA data center revenue"
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from investigator.ingestion.loaders import load_manifest  # noqa: E402
from investigator.retrieval.bm25 import BM25  # noqa: E402


def passages(text: str, size: int = 200):
    words = text.split()
    for i in range(0, len(words), size):
        yield " ".join(words[i:i + size])


def main():
    query = " ".join(sys.argv[1:]) or "NVIDIA data center revenue"
    t0 = time.time()
    docs = load_manifest(ROOT / "data/raw/manifest.jsonl", ROOT)
    bm = BM25()
    store = {}
    for d in docs:
        for j, p in enumerate(passages(d.text)):
            pid = f"{Path(d.source_path).name}#{j}"
            bm.add(pid, p)
            store[pid] = p
    t1 = time.time()
    print(f"Indexed {len(docs)} documents -> {bm.N} passages in {t1 - t0:.1f}s (avg {bm.avgdl:.0f} tokens)")

    hits = bm.search(query, k=5)
    print(f"Query: {query!r}  ({(time.time() - t1) * 1000:.1f} ms)\n")
    for rank, (pid, score) in enumerate(hits, 1):
        print(f"{rank}. [{score:.2f}] {pid}\n   {store[pid][:300]}...\n")


if __name__ == "__main__":
    main()
