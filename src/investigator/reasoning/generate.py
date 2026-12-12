"""
Requirements D + E: answer generation with separated sections and citations.

The LLM sees numbered evidence [E1]..[En] (each with company, form, date, section) and the
sub-questions, and must return JSON:
    facts         claims directly stated in the evidence, each with its [E#] sources
    inferences    conclusions that COMBINE or interpret evidence (e.g. "grew faster than"), with sources
    missing       what the question asks that the evidence does not contain
    uncertainty   short note on confidence / caveats
Conflicting evidence is NOT left to the LLM: it comes from contradictions.py (deterministic + NLI).

Fallback without an LLM (extractive): for every sub-question, the best-matching sentence of its
top evidence chunk becomes a "fact". Less fluent, but every claim is a verbatim source sentence.
"""
from __future__ import annotations

import re

from ..retrieval.bm25 import tokenize

SYSTEM = ("You are a careful financial analyst. Use ONLY the evidence provided. Never use outside knowledge. "
          "Every claim must cite evidence ids like [E2]. If the evidence does not answer part of the question, "
          "say so under 'missing' instead of guessing. Answer exactly the company, metric and period that is asked: "
          "for a 'fiscal year' question use the annual figure, never a quarterly one; do not report other "
          "metrics or other companies. Pay attention to segments and GAAP vs non-GAAP. Answer in JSON only.")

TEMPLATE = """Question: {question}

Sub-questions:
{subs}

Evidence:
{evidence}

Return JSON with exactly these keys:
{{"facts": [{{"claim": "...", "sources": ["E1"]}}],
  "inferences": [{{"claim": "...", "sources": ["E1", "E3"]}}],
  "missing": ["..."],
  "uncertainty": "..."}}"""


def format_evidence(evidence: list[dict], max_words: int) -> str:
    lines, used = [], 0
    for i, ev in enumerate(evidence, 1):
        words = ev["text"].split()
        take = words[: max(40, min(len(words), max_words - used))]
        used += len(take)
        lines.append(f"[E{i}] ({ev.get('ticker')} {ev.get('form')} {ev.get('report_date')}, {ev.get('section', '')[:40]})\n"
                     + " ".join(take))
        if used >= max_words:
            break
    return "\n\n".join(lines)


def generate(question: str, subqueries, evidence: list[dict], llm=None, max_context_tokens: int = 3000) -> dict:
    if llm is not None and getattr(llm, "available", False):
        prompt = TEMPLATE.format(
            question=question,
            subs="\n".join(f"- {s.text}" for s in subqueries),
            evidence=format_evidence(evidence, int(max_context_tokens * 0.75)))
        try:
            out = llm.json(prompt, SYSTEM)
            return _normalise(out, mode=f"llm:{llm.model}")
        except Exception as e:                       # noqa: BLE001
            ans = extractive(subqueries, evidence)
            ans["uncertainty"] += f" (LLM failed: {e}; extractive fallback used)"
            return ans
    return extractive(subqueries, evidence)


def _normalise(out: dict, mode: str) -> dict:
    def items(key):
        res = []
        for x in out.get(key, []) or []:
            if isinstance(x, dict) and x.get("claim"):
                srcs = [s if str(s).startswith("E") else f"E{s}" for s in x.get("sources", []) or []]
                res.append({"claim": str(x["claim"]), "sources": [re.sub(r"[\[\]]", "", s) for s in srcs]})
            elif isinstance(x, str):
                res.append({"claim": x, "sources": re.findall(r"E\d+", x)})
        return res
    missing = out.get("missing", []) or []
    return {"facts": items("facts"), "inferences": items("inferences"),
            "missing": [m if isinstance(m, str) else str(m) for m in missing],
            "uncertainty": str(out.get("uncertainty", "")), "mode": mode}


def extractive(subqueries, evidence: list[dict]) -> dict:
    facts, missing = [], []
    for sq in subqueries:
        q = set(tokenize(sq.text))
        best = None
        for i, ev in enumerate(evidence, 1):
            if sq.text not in ev.get("subqueries", [sq.text]):
                continue
            for s in re.split(r"(?<=[.!?])\s+", ev["text"]):
                overlap = len(q & set(tokenize(s)))
                if 8 <= len(s.split()) <= 60 and (best is None or overlap > best[0]):
                    best = (overlap, s.strip(), f"E{i}")
        if best and best[0] >= 2:
            facts.append({"claim": best[1], "sources": [best[2]]})
        else:
            missing.append(f"No clear evidence found for: {sq.text}")
    return {"facts": facts, "inferences": [], "missing": missing,
            "uncertainty": "Extractive mode (no LLM): claims are verbatim source sentences.", "mode": "extractive"}
