"""
Requirement B: adaptive selection / combination of retrieval approaches.

The router looks at the QUERY ONLY and produces a plan:
    weights for each retriever (used in weighted Reciprocal Rank Fusion),
    an optional time filter, and a human-readable explanation (shown in the app).

Signals (each is a cheap, explainable feature):
  exact      quoted phrases, numbers/percentages, tickers, form names (10-K), "Item 7", product codes
             -> lexical evidence matters -> BM25 weight up
  temporal   years, "fiscal 2025", "Q3", "latest", "before/after/since/between"
             -> restrict candidates to matching periods (+ prefer recent for "latest")
  relation   >= 1 company + relation word (competitor, supplier, customer, partner, acquire)
             -> entity graph retriever on
  semantic   descriptive / paraphrase questions ("why", "how", "explain", long questions)
             -> dense weight up

Why rules first: transparent, zero training data, easy to defend and to debug.
In Part C, a fine-tuned intent classifier can replace detect_intent() and be compared
against these rules (that comparison is a good experiment for the report).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..ingestion.entities import ALIASES, RELATION_RES

TICKERS = {"nvda", "amd", "intc", "msft", "aapl"}
EXACT_RE = re.compile(r'"[^"]+"|\b\d+(?:[.,]\d+)*\s*%?|\b10-[kq]\b|\b8-k\b|\bitem\s+\d+[a-c]?\b|\b[a-z]+\d{2,}\b', re.I)
YEAR_RE = re.compile(r"\b(20[0-4]\d)\b")
FISCAL_RE = re.compile(r"\bfiscal(?:\s+year)?\s+(20[0-4]\d)\b|\bfy\s?'?(\d{2,4})\b", re.I)
QUARTER_RE = re.compile(r"\bq([1-4])\b|\b(first|second|third|fourth) quarter\b", re.I)
LATEST_RE = re.compile(r"\b(latest|most recent|recent|current|newest|last (year|quarter))\b", re.I)
SEMANTIC_RE = re.compile(r"\b(why|how|explain|describe|reason|impact|strategy|risk|outlook|trend)\b", re.I)


@dataclass
class Plan:
    weights: dict = field(default_factory=dict)
    years: set = field(default_factory=set)
    prefer_recent: bool = False
    entities: list = field(default_factory=list)
    relations: list = field(default_factory=list)
    intent: str = "semantic"
    reasons: list = field(default_factory=list)


def find_companies(query: str) -> list[str]:
    low = query.lower()
    found = [canon for alias, canon in ALIASES.items() if re.search(rf"\b{re.escape(alias)}\b", low)]
    tick = {"nvda": "NVIDIA", "amd": "AMD", "intc": "Intel", "msft": "Microsoft", "aapl": "Apple"}
    found += [tick[t] for t in TICKERS if re.search(rf"\b{t}\b", low)]
    return list(dict.fromkeys(found))


def route(query: str) -> Plan:
    p = Plan(weights={"bm25": 1.0, "dense": 1.0, "graph": 0.0})

    exact_hits = EXACT_RE.findall(query)
    if exact_hits:
        p.weights["bm25"] += 1.0
        p.reasons.append(f"exact terms {exact_hits[:4]} -> BM25 weight up")

    years = {int(y) for y in YEAR_RE.findall(query)}
    for a, b in FISCAL_RE.findall(query):
        y = a or b
        years.add(int(y) if len(y) == 4 else 2000 + int(y))
    if years:
        p.years = years
        p.reasons.append(f"time expression -> only documents for period(s) {sorted(years)}")
    if LATEST_RE.search(query):
        p.prefer_recent = True
        p.reasons.append("'latest/recent' -> newer filings ranked higher")
    if QUARTER_RE.search(query):
        p.reasons.append("quarter mentioned -> quarterly reports / earnings releases relevant")

    p.entities = find_companies(query)
    p.relations = [r for r, rx in RELATION_RES.items() if rx.search(query)]
    if p.entities and p.relations:
        p.weights["graph"] = 1.5
        p.reasons.append(f"companies {p.entities} + relation {p.relations} -> entity-graph retrieval on")

    if SEMANTIC_RE.search(query) or len(query.split()) > 12:
        p.weights["dense"] += 1.0
        p.reasons.append("descriptive / long question -> dense (semantic) weight up")

    # coarse intent label (used by the app and for evaluation per query type)
    if p.weights["graph"] > 0:
        p.intent = "relationship"
    elif p.years or p.prefer_recent:
        p.intent = "temporal"
    elif exact_hits and not SEMANTIC_RE.search(query):
        p.intent = "exact"
    else:
        p.intent = "semantic"
    if not p.reasons:
        p.reasons.append("no special signal -> balanced hybrid BM25 + dense")
    return p
