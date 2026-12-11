"""
Requirement E: find conflicting statements and tell GENUINE contradictions apart from
differences in reporting period, entity, scope or terminology.

Pipeline:
 1. From the retrieved evidence, extract "claim sentences": sentences that mention a
    financial metric (revenue, net income, gross margin, ...) and a number.
 2. Candidate pairs = two claim sentences from DIFFERENT chunks about the SAME metric.
 3. Each sentence gets attributes:
       entity  - company (named in the sentence, else the filing company)
       period  - fiscal year / quarter named in the sentence, else the filing period
       scope   - segment words (data center, gaming, client, cloud, ...) vs. total company
       basis   - GAAP vs non-GAAP / adjusted
 4. A pair is a CONFLICT if the NLI model says "contradiction" (prob >= threshold)
    OR the numbers for the same metric differ.
 5. Classification of a conflict:
       entity differs  -> different_entity
       period differs  -> different_period
       scope differs   -> different_scope
       basis differs   -> different_terminology
       none differs    -> GENUINE contradiction  (flag to the user!)
Why both NLI and attributes: NLI alone calls "revenue was $26B (FY24)" vs "revenue was $60B (FY25)"
a contradiction; the attributes explain that it is just a different period.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

from ..ingestion.entities import TICKER_TO_NAME, canonical
from ..retrieval.router import FISCAL_RE, QUARTER_RE, YEAR_RE

METRICS = {
    "revenue": r"\b(total )?revenues?\b|\bnet sales\b",
    "net income": r"\bnet (income|earnings|loss)\b",
    "gross margin": r"\bgross margins?\b",
    "operating income": r"\boperating (income|loss)\b",
    "eps": r"\b(earnings|net income) per (diluted )?share\b|\bEPS\b",
    "r&d": r"\bresearch and development\b|\bR&D\b",
    "headcount": r"\bemployees\b|\bheadcount\b",
}
METRIC_RES = {k: re.compile(v, re.I) for k, v in METRICS.items()}
# phrases that contain a metric word but are a DIFFERENT quantity
METRIC_EXCLUDE = {
    "revenue": re.compile(r"\b(deferred|unearned|cost of|remaining performance|recognized over|"
                          r"revenue from contracts|percent(age)? of (total )?revenue|% of (total )?revenue)\b", re.I),
}
COMPARISON_YEAR_RE = re.compile(r"\b(?:compared (?:to|with)|from|versus|vs\.?|prior year|a year ago)\b(?:[^.;]|\.(?=\d)){0,80}?\b(20[0-4]\d)\b", re.I)
SCOPE_RE = re.compile(r"\b(data cent(er|re)|gaming|professional visualization|automotive|client|server|"
                      r"embedded|foundry|cloud|intelligent cloud|productivity|personal computing|iphone|mac|ipad|"
                      r"services|wearables|segment|americas|europe|china|greater china|japan)\b", re.I)
NONGAAP_RE = re.compile(r"\bnon-?gaap\b|\badjusted\b|\bexcluding\b", re.I)
NUM_RE = re.compile(r"\$?\s?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(billion|million|thousand|%|percent)?", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


@dataclass
class Claim:
    sentence: str
    chunk_id: str
    metric: str
    entity: str | None
    period: str | None
    scope: str
    basis: str
    numbers: tuple


def _numbers(s: str) -> tuple:
    vals = []
    for num, unit in NUM_RE.findall(s):
        v = float(num.replace(",", ""))
        if 1990 <= v <= 2049 and not unit:      # a year, not an amount
            continue
        mult = {"billion": 1e9, "million": 1e6, "thousand": 1e3}.get((unit or "").lower(), 1)
        vals.append((round(v * mult, 2), "%" if unit and unit.lower() in ("%", "percent") else "abs"))
    return tuple(vals)


QUARTERLY_RE = re.compile(r"\b(quarter|quarterly|three months|q[1-4])\b", re.I)
ANNUAL_RE = re.compile(r"\b(fiscal year|full year|full-year|annual|twelve months|year ended)\b", re.I)


def _period(s: str, report_date: str | None, form: str | None) -> str | None:
    """Period = granularity + time. 'FY2025' (annual) is never equal to '2025-Q1'/'quarter ending 2025-04'.
    Uses the sentence first, then the filing (10-K -> annual, 10-Q -> quarter)."""
    fy = FISCAL_RE.search(s)
    comparison = set(COMPARISON_YEAR_RE.findall(s))          # "... compared to $3.6B in 2024" -> 2024 is NOT the period
    years = [y for y in YEAR_RE.findall(s) if y not in comparison]
    q = QUARTER_RE.search(s)
    if fy and (fy.group(1) or "") not in comparison:
        year = fy.group(1) or fy.group(2)
    elif years:
        year = max(years)                                     # statements report the newest period first
    else:
        year = (report_date or "")[:4] or None
    if q:
        n = q.group(1) or ["first", "second", "third", "fourth"].index(q.group(2).lower()) + 1
        return f"{year}-Q{n}"
    quarterly = bool(QUARTERLY_RE.search(s)) or (form == "10-Q" and not ANNUAL_RE.search(s))
    if quarterly:
        # unnamed quarter -> identify it by the filing's period end month
        return f"quarter ending {(report_date or year or '')[:7]}"
    return f"FY{year}" if year else None


def extract_claims(evidence: list[dict]) -> list[Claim]:
    claims = []
    for ev in evidence:
        filer = TICKER_TO_NAME.get(ev.get("ticker") or "")
        for s in SENT_SPLIT.split(ev["text"]):
            if len(s) > 400 or not re.search(r"\d", s):
                continue
            nums = _numbers(s)
            if not nums or len(nums) > 6:           # >6 numbers = a flattened table row, not a statement
                continue
            for metric, rx in METRIC_RES.items():
                if rx.search(s) and not (metric in METRIC_EXCLUDE and METRIC_EXCLUDE[metric].search(s)):
                    named = [canonical(w) for w in re.findall(r"\b[A-Z][A-Za-z]+\b", s)]
                    named = [n for n in named if n]
                    scope = ", ".join(sorted({m.group(0).lower() for m in SCOPE_RE.finditer(s)})) or "total"
                    claims.append(Claim(s.strip(), ev["chunk_id"], metric, named[0] if named else filer,
                                        _period(s, ev.get("report_date"), ev.get("form")), scope,
                                        "non-GAAP" if NONGAAP_RE.search(s) else "GAAP", nums))
                    break
    return claims


def classify_pair(a: Claim, b: Claim) -> str:
    if a.entity and b.entity and a.entity != b.entity:
        return "different_entity"
    if a.period and b.period and a.period != b.period:
        return "different_period"
    if a.scope != b.scope:
        return "different_scope"
    if a.basis != b.basis:
        return "different_terminology"
    return "genuine_contradiction"


def find_conflicts(evidence: list[dict], nli=None, threshold: float = 0.6, max_pairs: int = 120) -> list[dict]:
    claims = extract_claims(evidence)
    pairs = [(a, b) for a, b in itertools.combinations(claims, 2)
             if a.metric == b.metric and a.chunk_id != b.chunk_id and a.sentence != b.sentence][:max_pairs]
    if not pairs:
        return []
    probs = nli.predict([(a.sentence, b.sentence) for a, b in pairs]) if nli else [None] * len(pairs)
    out = []
    for (a, b), p in zip(pairs, probs):
        same_unit = {u for _, u in a.numbers} & {u for _, u in b.numbers}
        num_a = {v for v, u in a.numbers if u in same_unit}
        num_b = {v for v, u in b.numbers if u in same_unit}
        numbers_differ = bool(num_a and num_b and not (num_a & num_b))
        nli_contra = p is not None and p.get("contradiction", 0) >= threshold
        if not (nli_contra or numbers_differ):
            continue
        label = classify_pair(a, b)
        # With an NLI model, a pair is only reported if the model also sees a contradiction:
        # different numbers alone often describe different things (customer share vs contract revenue).
        # Without a model (tests), the number check alone is used.
        if nli is not None and not nli_contra:
            continue
        out.append({
            "metric": a.metric, "label": label,
            "a": {"sentence": a.sentence, "chunk_id": a.chunk_id, "entity": a.entity, "period": a.period,
                  "scope": a.scope, "basis": a.basis},
            "b": {"sentence": b.sentence, "chunk_id": b.chunk_id, "entity": b.entity, "period": b.period,
                  "scope": b.scope, "basis": b.basis},
            "nli_contradiction": round(p["contradiction"], 3) if p else None,
            "numbers_differ": numbers_differ,
        })
    order = {"genuine_contradiction": 0, "different_terminology": 1, "different_scope": 2,
             "different_period": 3, "different_entity": 4}
    return sorted(out, key=lambda c: order[c["label"]])[:15]
