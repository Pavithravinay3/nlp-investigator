"""
Evaluation (exam section 5): retrieval metrics per strategy, answer quality, ablation, runtime.

  python eval/run_eval.py --retrieval            # fast: all strategies, no LLM   (~1-2 min)
  python eval/run_eval.py --answers              # full system on every query     (slow with LLM)
  python eval/run_eval.py --answers --ablation   # + without decomposition / verifier / router
  python eval/run_eval.py --answers --limit 15   # quicker subset (first 15)
  python eval/run_eval.py --answers --ablation --ablation-n 15
        # full system on all queries, ablation variants on 15 type-balanced queries;
        # the full system's scores on the same 15 are reported as "ABLATION_SUBSET" for comparison

Outputs: experiments/eval_retrieval.json, eval_answers.json, eval_per_query.csv
Only queries with status "verified" (or no status field) are used.

Metrics
  Retrieval (per strategy, per query type), each in two variants:
    strict  - only the annotated gold passage counts as relevant
    answer  - any passage from the same company's filings that states the answer value counts
              (the same figure appears in several filings: prior-year columns, press releases,
              XBRL facts; strict judgments therefore UNDER-estimate retrieval quality)
    hit@k   - at least one relevant passage in the top k
    MRR     - 1 / rank of the first relevant passage (rewards ranking it high)
    nDCG@k  - graded ranking quality, normalised to the ideal ranking
    evidence_recall@k - share of the gold evidence items found (matters for multi-doc questions)
  Answers:
    numeric_match - every reference value appears in the generated answer, compared by VALUE
                    (scale- and format-independent, 0.3% tolerance for rounding)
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
from common import (answer_text, is_answer_bearing, is_relevant, load_queries, numbers_in,  # noqa: E402
                    ranking_metrics, reference_values, token_f1)

EXP = ROOT / "experiments"
SHOW = False


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 4) if xs else None


def eval_retrieval(inv, queries, k=10):
    from investigator.reasoning.decompose import decompose
    from investigator.retrieval.engine import STRATEGIES
    engine = inv.engine
    out, rows = {}, []
    for s in STRATEGIES + ["auto+decomposition"]:
        per_type, lat = defaultdict(list), []
        for q in queries:
            if not q["evidence"]:
                continue                                        # unanswerable: no gold passages
            t = time.time()
            if s == "auto+decomposition":                       # what the full pipeline retrieves (Part D)
                hits, _ = inv._retrieve(decompose(q["query"]), "auto", k)
            else:
                hits, _ = engine.search(q["query"], s, k)
            lat.append((time.time() - t) * 1000)
            strict = [is_relevant(h["text"], q["evidence"]) for h in hits]
            lenient = [is_answer_bearing(h["text"], h.get("ticker"), q["evidence"], q["reference_answer"]) for h in hits]
            m = {f"strict_{k_}": v for k_, v in ranking_metrics(strict, len(q["evidence"]), k).items()}
            m |= {f"answer_{k_}": v for k_, v in ranking_metrics(lenient, len(q["evidence"]), k).items()}
            m["strict_evidence_recall"] = sum(any(is_relevant(h["text"], [ev]) for h in hits)
                                              for ev in q["evidence"]) / len(q["evidence"])
            m["answer_evidence_recall"] = sum(any(is_answer_bearing(h["text"], h.get("ticker"), [ev], q["reference_answer"])
                                                  for h in hits) for ev in q["evidence"]) / len(q["evidence"])
            per_type[q["type"]].append(m)
            per_type["ALL"].append(m)
            rows.append({"strategy": s, "id": q["id"], "type": q["type"], **m})
        out[s] = {t: {m: mean([x[m] for x in ms]) for m in ms[0]} | {"n": len(ms)} for t, ms in per_type.items()}
        out[s]["ALL"]["latency_ms_median"] = round(st.median(lat), 1) if lat else None
        a_ = out[s]["ALL"]
        print(f"{s:19} strict: hit@{k}={a_[f'strict_hit@{k}']:.3f} mrr={a_['strict_mrr']:.3f} | "
              f"answer-bearing: hit@{k}={a_[f'answer_hit@{k}']:.3f} mrr={a_['answer_mrr']:.3f} "
              f"ev_recall={a_['answer_evidence_recall']:.3f} | {a_['latency_ms_median']} ms")
    print("\nanswer-bearing hit@10 by question type:")
    types = sorted({t for s in out for t in out[s]} - {"ALL"})
    print(f"{'':19} " + " ".join(f"{t:>13}" for t in types))
    for s in out:
        print(f"{s:19} " + " ".join(f"{(out[s].get(t) or {}).get(f'answer_hit@{k}', 0) or 0:13.3f}" for t in types))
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
        ref_vals = reference_values(q["reference_answer"])
        if ref_vals and q["type"] in ("exact", "temporal", "multi_hop"):
            # value-based: '31,370,000,000 USD', '31,370' (table, millions) and '$31.4 billion' all equal $31.37 billion
            from investigator.reasoning.contradictions import _numbers
            from investigator.reasoning.verify import _match
            got = [v for v, u in _numbers(text) if u == "abs"]
            m["numeric_match"] = float(all(any(_match(g, r, 0.003) for g in got) for r in ref_vals))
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


def stratified(queries, n, seed=0):
    """n questions spread evenly over question types (round-robin, deterministic)."""
    import random
    rnd = random.Random(seed)
    by = defaultdict(list)
    for q in queries:
        by[q["type"]].append(q)
    for v in by.values():
        rnd.shuffle(v)
    out = []
    while len(out) < min(n, len(queries)):
        for t in sorted(by):
            if by[t] and len(out) < n:
                out.append(by[t].pop())
    return out


def eval_answers(inv, queries, configs, ablation_n=0):
    results, rows = {}, []
    subset = stratified(queries, ablation_n) if ablation_n else queries
    for name, kw in configs.items():
        per = defaultdict(list)
        qs = queries if name == "full_system" else subset
        if name == "full_system" and ablation_n:
            # the full system's scores on the SAME subset, for a fair comparison with the ablations
            sub_ids = {q["id"] for q in subset}
        for i, q in enumerate(qs, 1):
            r = inv.ask(q["query"], **kw)
            m = score_answer(q, r)
            per[q["type"]].append(m)
            per["ALL"].append(m)
            if name == "full_system" and ablation_n and q["id"] in sub_ids:
                per["ABLATION_SUBSET"].append(m)
            rows.append({"config": name, "id": q["id"], "type": q["type"], "query": q["query"],
                         "answer": answer_text(r)[:300], "abstained": r["abstained"], **m})
            print(f"  [{name}] {i}/{len(qs)} {q['id']} {m}", flush=True)
            if SHOW:
                print(f"      Q: {q['query']}\n      ref: {q['reference_answer']}\n      A: {answer_text(r)[:400]}\n"
                      f"      subqueries: {[s_['text'] for s_ in r['subqueries']]}  abstained={r['abstained']}", flush=True)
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
    ap.add_argument("--ids", default="", help="comma-separated query ids to run, e.g. cand038,cand041")
    ap.add_argument("--show", action="store_true", help="print each answer (for debugging)")
    ap.add_argument("--ablation-n", type=int, default=0,
                    help="run the ablation variants on a type-balanced subset of this size (full system: all queries)")
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()
    global SHOW
    SHOW = args.show
    queries = load_queries()
    if args.ids:
        wanted = [x.strip() for x in args.ids.split(",")]
        queries = [q for q in queries if q["id"] in wanted]
    if args.limit:
        queries = queries[:args.limit]
    print(f"{len(queries)} evaluation queries: "
          f"{dict(sorted({t: sum(q['type'] == t for q in queries) for t in {q['type'] for q in queries}}.items()))}")
    EXP.mkdir(exist_ok=True)
    rows = []

    from investigator.pipeline import Investigator
    inv = Investigator()

    if args.retrieval or not args.answers:
        res, r = eval_retrieval(inv, queries, args.k)
        rows += r
        (EXP / "eval_retrieval.json").write_text(json.dumps(res, indent=2))

    if args.answers:
        configs = {"full_system": {}}
        if args.ablation:
            configs |= {"no_decomposition": {"use_decomposition": False},
                        "no_verifier": {"use_verifier": False},
                        "no_router_hybrid": {"strategy": "hybrid"},
                        "bm25_only": {"strategy": "bm25"}}
        res, r = eval_answers(inv, queries, configs, args.ablation_n)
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
