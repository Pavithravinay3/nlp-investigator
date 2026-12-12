"""
Requirement D: combining evidence from several documents - for NUMERIC questions.

Why a separate step: a small local LLM (3B) reliably copies a number from one passage, but often
fails to pick two numbers from two documents and compute a change or comparison correctly
(measured: numeric_match 0/6 on temporal + multi-hop questions with LLM-only answers).

What it does, per sub-question (company + fiscal year + metric):
  1. structured lookup: the XBRL facts chunk of that company and fiscal year (one dated chunk per
     company-year, see loaders.companyfacts_blocks) - a retrieval operation of its own
  2. extract the value with its source chunk           -> a FACT with a citation
Then across sub-questions:
  3. same company, two years  -> change (absolute and %)          -> an INFERENCE citing both sources
     two companies, same year -> which is higher, by how much     -> an INFERENCE citing both sources
The inference only exists because BOTH facts were found: remove one document and it disappears.
That is the demonstration that the answer depends on the combined evidence (exam requirement D).
All produced claims still go through the verifier like every other claim.
"""
from __future__ import annotations

import re

from ..ingestion.entities import TICKER_TO_NAME
from ..retrieval.router import FISCAL_RE, YEAR_RE, find_companies

# question wording -> label used in the XBRL facts text (loaders.KEY_CONCEPTS)
METRIC_WORDS = [
    ("research and development", ["research and development expense"]),
    (r"r&d|r and d", ["research and development expense"]),
    ("net income|net earnings|profit", ["net income"]),
    ("gross profit", ["gross profit"]),
    ("operating income", ["operating income"]),
    ("revenue|net sales|sales", ["total revenue", "revenue"]),
]
NAME_TO_TICKER = {v: k for k, v in TICKER_TO_NAME.items()}


def metric_of(text: str) -> tuple[str, list[str]] | None:
    low = text.lower()
    for pat, labels in METRIC_WORDS:
        if re.search(rf"\b({pat})\b", low):
            return labels[0], labels
    return None


def years_of(text: str) -> list[int]:
    ys = {int(y) for y in YEAR_RE.findall(text)}
    for a, b in FISCAL_RE.findall(text):
        y = a or b
        ys.add(int(y) if len(y) == 4 else 2000 + int(y))
    return sorted(ys)


def fmt(v: float) -> str:
    return f"${v / 1e9:.2f} billion" if abs(v) >= 1e9 else f"${v / 1e6:,.0f} million"


def lookup(meta: dict, company: str, year: int, labels: list[str]) -> tuple[float, str] | None:
    """Find '<Company> reported <label> of $X billion (N USD) for fiscal year <year>' in that
    company's XBRL chunk for that year. Returns (value in USD, chunk_id)."""
    tick = NAME_TO_TICKER.get(company)
    for cid, m in meta.items():
        if m.get("ticker") != tick or not str(m.get("section", "")).startswith(f"XBRL facts FY{year}"):
            continue
        for label in labels:
            mm = re.search(rf"reported {re.escape(label)} of [^(]*\(([\d,.]+) USD\) for fiscal year {year}\b", m["text"])
            if mm:
                return float(mm.group(1).replace(",", "")), cid
    return None


def numeric_reasoning(question: str, subqueries, meta: dict) -> dict | None:
    """Returns {"facts": [...], "inferences": [...], "chunks": [chunk_id, ...]} with sources given as
    chunk ids (the pipeline maps them to E-numbers), or None if the question is not numeric."""
    m = metric_of(question)
    if not m:
        return None
    metric, labels = m
    companies = [c for c in find_companies(question) if c in NAME_TO_TICKER]
    years = years_of(question)
    if not companies or not years:
        return None
    found = {}                                             # (company, year) -> (value, chunk)
    for c in companies:
        for y in years:
            hit = lookup(meta, c, y, labels)
            if hit:
                found[(c, y)] = hit
    if not found:
        return None
    facts = [{"claim": f"{c}'s {metric} for fiscal year {y} was {fmt(v)}.", "chunk_ids": [cid]}
             for (c, y), (v, cid) in sorted(found.items())]
    inferences = []
    if len(companies) == 1 and len(years) >= 2:            # change over time
        c = companies[0]
        ys = [y for y in years if (c, y) in found]
        for y0, y1 in zip(ys, ys[1:]):
            (a, ca), (b, cb) = found[(c, y0)], found[(c, y1)]
            pct = (b - a) / abs(a) if a else 0.0
            verb = "increased" if b > a else "decreased" if b < a else "was unchanged"
            inferences.append({"claim": f"{c}'s {metric} {verb} from {fmt(a)} in fiscal {y0} to {fmt(b)} in "
                                        f"fiscal {y1} ({pct:+.1%}).", "chunk_ids": [ca, cb]})
    if len(companies) >= 2:                                # comparison between companies, per year
        for y in years:
            vals = [(found[(c, y)][0], c, found[(c, y)][1]) for c in companies if (c, y) in found]
            if len(vals) >= 2:
                vals.sort(reverse=True)
                (va, a, ca), (vb, b, cb) = vals[0], vals[1]
                inferences.append({"claim": f"In fiscal {y}, {a} reported higher {metric} ({fmt(va)}) than "
                                            f"{b} ({fmt(vb)}).", "chunk_ids": [ca, cb]})
        if len(years) == 1 and re.search(r"\b(grow|grew|growth|faster|increase)", question, re.I):
            y = years[0]                                    # growth comparison needs the previous year too
            growth = []
            for c in companies:
                cur, prev = found.get((c, y)), lookup(meta, c, y - 1, labels)
                if cur and prev:
                    growth.append(((cur[0] - prev[0]) / abs(prev[0]), c, prev, cur))
            if len(growth) >= 2:
                growth.sort(reverse=True)
                (ga, a, pa, ca_), (gb, b, pb, cb_) = growth[0], growth[1]
                for c, p in ((a, pa), (b, pb)):
                    facts.append({"claim": f"{c}'s {metric} for fiscal year {y - 1} was {fmt(p[0])}.",
                                  "chunk_ids": [p[1]]})
                inferences.append({"claim": f"{a}'s {metric} grew faster in fiscal {y} ({ga:+.1%}) than {b}'s "
                                            f"({gb:+.1%}).", "chunk_ids": [ca_[1], pa[1], cb_[1], pb[1]]})
    chunks = list(dict.fromkeys(cid for x in facts + inferences for cid in x["chunk_ids"]))
    return {"facts": facts, "inferences": inferences, "chunks": chunks}
