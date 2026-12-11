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


# ---------------- answer-bearing relevance (lenient) ----------------
MONEY = re.compile(r"\$?\s?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(billion|million)?", re.I)


def reference_values(answer: str) -> list[float]:
    """'$93.74 billion' -> [93.74e9]; 'From $25.79 billion to $34.64 billion' -> two values."""
    vals = []
    for num, unit in MONEY.findall(answer or ""):
        if not unit:
            continue
        vals.append(float(num.replace(",", "")) * (1e9 if unit.lower() == "billion" else 1e6))
    return vals


def answer_tokens(quote: str, ref_vals: list[float], tol: float = 0.015) -> set[str]:
    """Strings in the gold quote that express a reference value: '93,736' (table, in millions)
    or '25.8 billion' (text). Used to recognise OTHER passages that state the same answer."""
    toks = set()
    for m in MONEY.finditer(quote or ""):
        num, unit = m.group(1), (m.group(2) or "").lower()
        v = float(num.replace(",", ""))
        if unit == "billion":
            v, tok = v * 1e9, f"{num} billion"
        elif unit == "million":
            v, tok = v * 1e6, f"{num} million"
        elif "," in num and v >= 100:          # table value, filings report in millions
            v, tok = v * 1e6, num
        else:
            continue
        if any(abs(v - r) <= tol * abs(r) for r in ref_vals):
            toks.add(norm(tok))
    return toks


def is_answer_bearing(chunk_text: str, chunk_ticker: str | None, evidence: list[dict], reference: str) -> bool:
    """Lenient relevance: the chunk comes from the same company's filings and contains the
    answer value in the same written form as the gold evidence. XBRL sentences such as
    '93,736,000,000 USD' also match '93,736'."""
    ref = reference_values(reference)
    if not ref:
        return is_relevant(chunk_text, evidence)
    ct = norm(chunk_text)
    for ev in evidence:
        tick = Path(ev.get("local_path") or "x").name.split("_")[0]
        if chunk_ticker and tick and chunk_ticker != tick:
            continue
        for tok in answer_tokens(ev.get("quote", ""), ref):
            if re.search(rf"(?<![\d,.]){re.escape(tok)}", ct):
                return True
    return is_relevant(chunk_text, evidence)
