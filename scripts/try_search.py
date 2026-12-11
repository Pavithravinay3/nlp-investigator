"""
Compare retrieval strategies on one query (Part B demo).

    python scripts/try_search.py "Who does NVIDIA name as competitors?"
    python scripts/try_search.py "revenue in fiscal 2025" --strategy auto

The first run embeds all chunks (a few minutes on CPU); later runs reuse the cache.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from investigator.retrieval.engine import STRATEGIES, RetrievalEngine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("query", nargs="+")
ap.add_argument("--strategy", default="all", choices=["all"] + STRATEGIES)
ap.add_argument("-k", type=int, default=3)
args = ap.parse_args()
query = " ".join(args.query)

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
t0 = time.time()
eng = RetrievalEngine(ROOT / "data/processed/store.db", cfg)
print(f"Engine ready in {time.time() - t0:.1f}s ({len(eng.meta)} chunks)\n")

for s in (STRATEGIES if args.strategy == "all" else [args.strategy]):
    t = time.time()
    hits, plan = eng.search(query, s, args.k)
    ms = (time.time() - t) * 1000
    print(f"=== {s.upper()}  ({ms:.0f} ms)")
    if s == "auto":
        print(f"    router: intent={plan.intent} weights={plan.weights}")
        for r in plan.reasons:
            print(f"      - {r}")
    for i, h in enumerate(hits, 1):
        extra = f" (+{len(h['also_in'])} near-duplicates)" if h["also_in"] else ""
        print(f"  {i}. [{h['score']}] {h['ticker']} {h['form']} {h['report_date']} | {h['section'][:40]}{extra}")
        print(f"     {h['text'][:220]}...")
    if not hits:
        print("  (no results)")
    print()
