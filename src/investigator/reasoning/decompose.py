"""
Requirement D: decompose complex questions into sub-questions.

Rule-based decomposition (deterministic, explainable, testable):
  1. several companies  -> one sub-question per company   ("Did NVIDIA or AMD grow faster ...")
  2. several periods    -> one sub-question per period    ("... between fiscal 2024 and 2025")
     (1 and 2 combine: 2 companies x 2 years = 4 sub-questions)
  3. clause conjunctions ("..., and does/how/what ...") -> separate clauses
Each sub-question is retrieved SEPARATELY, so evidence for every part is guaranteed a place
in the context, instead of one company's documents crowding out the other's in a single top-k.

Optional: an LLM decomposer (Ollama) for questions the rules cannot split (true multi-hop
like "Who supplies NVIDIA's main competitor?"); its output is still retrieved step by step.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..retrieval.router import FISCAL_RE, YEAR_RE, find_companies

CLAUSE_SPLIT = re.compile(r",?\s+and\s+(?=(?:how|what|which|who|does|did|do|is|are|was|were|why|when)\b)", re.I)
RANGE_RE = re.compile(r"\b(?:between|from)\s+(?:fiscal\s+(?:year\s+)?)?(20[0-4]\d)\s+(?:and|to)\s+(?:fiscal\s+(?:year\s+)?)?(20[0-4]\d)\b", re.I)


@dataclass
class SubQuery:
    text: str
    company: str | None = None
    year: int | None = None
    origin: str = "original"


def _years(q: str) -> list[int]:
    ys = [int(y) for y in YEAR_RE.findall(q)]
    for a, b in FISCAL_RE.findall(q):
        y = a or b
        ys.append(int(y) if len(y) == 4 else 2000 + int(y))
    m = RANGE_RE.search(q)
    if m:
        a, b = sorted(int(x) for x in m.groups())
        ys += list(range(a, b + 1))
    return sorted(set(ys))


def _strip_others(q: str, keep: str, companies: list[str]) -> str:
    """Rewrite a comparison so it only asks about ONE company:
       'Did NVIDIA or AMD grow faster'          -> 'Did AMD grow faster'
       'How did Apple's revenue change vs Microsoft?' -> 'How did Microsoft revenue change?'
    1. collapse lists 'X, Y and Z' into the kept company
    2. drop comparison tails ('vs X', 'than X', 'compared to X')
    3. replace any remaining other company by the kept one"""
    alt = "|".join(re.escape(c) for c in companies)
    group = re.compile(rf"\b(?:{alt})(?:'s)?(?:\s*(?:,|and|or|vs\.?|versus)\s*(?:{alt})(?:'s)?)+", re.I)
    out = group.sub(keep, q)
    tail = re.compile(rf"\s*,?\s*(?:vs\.?|versus|compared (?:to|with)|than)\s+(?:{alt})(?:'s)?\b", re.I)
    out = tail.sub("", out)
    for c in companies:
        if c != keep:
            out = re.sub(rf"\b{re.escape(c)}('s)?\b", keep, out, flags=re.I)
    return re.sub(r"\s{2,}", " ", out).strip()


def decompose(query: str, llm=None) -> list[SubQuery]:
    clauses = [c.strip() for c in CLAUSE_SPLIT.split(query) if c and c.strip()]
    subs: list[SubQuery] = []
    for clause in clauses:
        companies = find_companies(clause) or find_companies(query)
        years = _years(clause) or _years(query)
        comps = companies if len(companies) > 1 else [companies[0] if companies else None]
        yrs = years if len(years) > 1 else [years[0] if years else None]
        for c in comps:
            for y in yrs:
                text = _strip_others(clause, c, companies) if c and len(companies) > 1 else clause
                if c and len(companies) > 1:
                    # a single-company sub-question has nothing to compare: drop comparative words so
                    # retrieval looks for the underlying fact ("revenue fiscal 2025"), not for "faster"
                    text = re.sub(r"\s*\b(faster|slower|more|less|better|worse|higher|lower|the most|the least)\b", "", text, flags=re.I)
                    text = re.sub(r"\s{2,}", " ", text).strip()
                if c and c.lower() not in text.lower():
                    text = f"{c}: {text}"
                if y and len(yrs) > 1:
                    text = re.sub(RANGE_RE, f"in fiscal {y}", text) if RANGE_RE.search(text) else f"{text} (fiscal {y})"
                subs.append(SubQuery(text, c, y, "rules"))
    if len(subs) <= 1 and llm is not None:
        subs = llm_decompose(query, llm) or subs
    return subs or [SubQuery(query)]


def llm_decompose(query: str, llm) -> list[SubQuery]:
    prompt = ("Split the question into at most 4 simple sub-questions that can each be answered from "
              "one document. Return JSON: {\"sub_questions\": [\"...\"]}. If it is already simple, return it alone.\n"
              f"Question: {query}")
    try:
        data = llm.json(prompt)
        return [SubQuery(s, origin="llm") for s in data.get("sub_questions", [])[:4] if isinstance(s, str)]
    except Exception:
        return []
