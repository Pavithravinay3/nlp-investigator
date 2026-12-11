"""
Evaluation (exam section 5): retrieval metrics per strategy, answer quality, ablation, runtime.

  python eval/run_eval.py --retrieval            # fast: all strategies, no LLM   (~1-2 min)
  python eval/run_eval.py --answers              # full system on every query     (slow with LLM)
  python eval/run_eval.py --answers --ablation   # + without decomposition / verifier / router
  python eval/run_eval.py --answers --limit 15   # quicker subset

Outputs: experiments/eval_retrieval.json, eval_answers.json, eval_per_query.csv
Only queries with status "verified" (or no status field) are used.

Metrics
  Retrieval (per strategy, per query type):
    hit@k   - at least one gold evidence passage in the top k
    MRR     - 1 / rank of the first relevant passage (rewards ranking it high)
    nDCG@k  - graded ranking quality, normalised to the ideal ranking
    evidence_recall@k - share of the gold evidence items found (matters for multi-doc questions)
  Answers:
    numeric_match - all numbers of the reference answer appear in the generated answer (exact questions)
    token_f1      - word overlap with the reference answer
    faithfulness  - share of generated claims the verifier marked as supported
    abstention    - for unanswerable questions: did the system abstain / give no facts?
                    for answerable ones: did it wrongly abstain?
    multi_doc     - for multi-doc questions: # distinct documents among cited evidence of kept claims
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from common import answer_text, is_relevant, load_queries, numbers_in, ranking_metrics, token_f1  # noqa: E402

EXP = ROOT / "experiments"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 4) if xs else None


def eval_retrieval(engine, queries, k=10):
    from investigator.retrieval.engine import STRATEGIES
    out, rows = {}, []
    for s in STRATEGIES:
        per_type, lat = defaultdict(list), []
        for q in queries:
            if not q["evidence"]:
                continue                                        # unanswerable: no gold passages
            t = time.time()
            hits, _ = engine.search(q["query"], s, k)
            lat.append((time.time() - t) * 1000)
            rels = [is_relevant(h["text"], q["evidence"]) for h in hits]
            m = ranking_metrics(rels, len(q["evidence"]), k)
            found = sum(any(is_relevant(h["text"], [ev]) for h in hits) for ev in q["evidence"])
            m["evidence_recall"] = found / len(q["evidence"])
            per_type[q["type"]].append(m)
            per_type["ALL"].append(m)
            rows.append({"strategy": s, "id": q["id"], "type": q["type"], **m})
        out[s] = {t: {m: mean([x[m] for x in ms]) for m in ms[0]} | {"n": len(ms)} for t, ms in per_type.items()}
        out[s]["ALL"]["latency_ms_median"] = round(st.median(lat), 1) if lat else None
        print(f"{s:9} " + "  ".join(f"{m}={v}" for m, v in out[s]["ALL"].items()))
    return out, rows


def score_answer(q, r):
    a = r["answer"]
    text = answer_text(r)
    unans = q["type"] == "unanswerable"
    gave_facts = bool(a.get("facts") or a.get("inferences"))
    m = {"latency_s": round(sum(r["timings"].values()), 2),
         "faithfulness": r["verification"]["supported_ratio"] if r.get("verification") else None,
         "n_removed_claims": len(a.get("unverified", []))}
    if unans:
        m["abstention_correct"] = float(r["abstained"] or not gave_facts)
    else:
        m["wrong_abstention"] = float(r["abstained"] and not gave_facts)
        m["token_f1"] = token_f1(text, q["reference_answer"])
        ref_nums = numbers_in(q["reference_answer"])
        if ref_nums and q["type"] in ("exact", "temporal", "multi_hop"):
            got = numbers_in(text)
            m["numeric_match"] = float(all(any(g.startswith(n[:3]) for g in got) for n in ref_nums))
        if q.get("requires_multi_doc"):
            ev = r["evidence"]
            used = set()
            for x in a.get("facts", []) + a.get("inferences", []):
                for s in x.get("sources", []):
                    i = int(s[1:]) - 1 if s[1:].isdigit() else -1
                    if 0 <= i < len(ev):
                        used.add(ev[i]["source_path"])
            m["multi_doc_sources"] = len(used)
            m["multi_doc_ok"] = float(len(used) >= 2)
    return m


def eval_answers(inv, queries, configs):
    results, rows = {}, []
    for name, kw in configs.items():
        per = defaultdict(list)
        for i, q in enumerate(queries, 1):
            r = inv.ask(q["query"], **kw)
            m = score_answer(q, r)
            per[q["type"]].append(m)
            per["ALL"].append(m)
            rows.append({"config": name, "id": q["id"], "type": q["type"], "query": q["query"],
                         "answer": answer_text(r)[:300], "abstained": r["abstained"], **m})
            print(f"  [{name}] {i}/{len(queries)} {q['id']} {m}")
        keys = sorted({k for ms in per.values() for m in ms for k in m})
        results[name] = {t: {k: mean([m.get(k) for m in ms]) for k in keys} | {"n": len(ms)} for t, ms in per.items()}
        print(f"== {name}: {results[name]['ALL']}")
    return results, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()
    queries = load_queries()
    if args.limit:
        queries = queries[:args.limit]
    print(f"{len(queries)} evaluation queries: "
          f"{dict(sorted({t: sum(q['type'] == t for q in queries) for t in {q['type'] for q in queries}}.items()))}")
    EXP.mkdir(exist_ok=True)
    rows = []

    from investigator.pipeline import Investigator
    inv = Investigator()

    if args.retrieval or not args.answers:
        res, r = eval_retrieval(inv.engine, queries, args.k)
        rows += r
        (EXP / "eval_retrieval.json").write_text(json.dumps(res, indent=2))

    if args.answers:
        configs = {"full_system": {}}
        if args.ablation:
            configs |= {"no_decomposition": {"use_decomposition": False},
                        "no_verifier": {"use_verifier": False},
                        "no_router_hybrid": {"strategy": "hybrid"},
                        "bm25_only": {"strategy": "bm25"}}
        res, r = eval_answers(inv, queries, configs)
        rows += r
        res["_models"] = {"nli": getattr(inv.nli, "name", None), "llm": getattr(inv.llm, "model", None)
                          if getattr(inv.llm, "available", False) else "extractive"}
        (EXP / "eval_answers.json").write_text(json.dumps(res, indent=2))

    if rows:
        keys = sorted({k for r in rows for k in r})
        with (EXP / "eval_per_query.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"Saved results in {EXP}")


if __name__ == "__main__":
    main()
