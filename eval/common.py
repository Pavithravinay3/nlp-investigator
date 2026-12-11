"""Shared helpers for evaluation: loading queries, relevance judgement, ranking metrics, answer metrics."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%$.,]+", " ", t.lower())).strip()


def load_queries(path: str | Path = ROOT / "eval" / "queries.jsonl") -> list[dict]:
    qs = []
    for line in Path(path).open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        q = json.loads(line)
        if q["id"].startswith("TEMPLATE") or q.get("status") == "rejected":
            continue
        qs.append(q)
    return qs


def is_relevant(chunk_text: str, evidence: list[dict], min_overlap: float = 0.8) -> bool:
    """A retrieved chunk is relevant if it contains (most of) one of the gold evidence quotes.
    Token containment instead of exact substring: robust to whitespace / table formatting."""
    ct = norm(chunk_text)
    ctoks = set(ct.split())
    for ev in evidence:
        q = norm(ev.get("quote", ""))
        if not q:
            continue
        if q in ct:
            return True
        qt = q.split()
        if len(qt) >= 5 and sum(t in ctoks for t in qt) / len(qt) >= min_overlap:
            return True
    return False


def ranking_metrics(rels: list[bool], n_relevant: int, k: int) -> dict:
    """rels: relevance of each retrieved item in rank order."""
    rels = rels[:k]
    hit = any(rels)
    rr = next((1 / (i + 1) for i, r in enumerate(rels) if r), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(rels) if r)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(max(n_relevant, 1), k)))
    return {f"hit@{k}": float(hit), "mrr": rr, f"ndcg@{k}": dcg / idcg if idcg else 0.0}


NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    out = set()
    for n in NUM.findall(text or ""):
        v = n.replace(",", "")
        out.add(v.rstrip("0").rstrip(".") if "." in v else v)
    return out


def token_f1(pred: str, ref: str) -> float:
    p, r = norm(pred).split(), norm(ref).split()
    if not p or not r:
        return 0.0
    common = sum(min(p.count(t), r.count(t)) for t in set(p))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def answer_text(result: dict) -> str:
    a = result["answer"]
    return " ".join(x["claim"] for x in a.get("facts", []) + a.get("inferences", []))
