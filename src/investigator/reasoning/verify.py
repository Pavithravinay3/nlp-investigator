"""
Requirement F: self-evaluating response generation.

NOT "ask the LLM if it is right". Three independent checks per claim:
  1. Citation check  - does the claim cite evidence that exists?
  2. NLI entailment  - premise = best sentences of the cited evidence, hypothesis = claim.
                       supported     if max P(entailment)    >= entail_threshold
                       contradicted  if max P(contradiction) >= entail_threshold
                       unsupported   otherwise
  3. Number check    - every number in the claim must appear in the cited evidence
                       (catches hallucinated figures that NLI models often miss).
  4. Year check      - every year in the claim must appear in the cited evidence or be the
                       period of the cited filing (catches "fiscal 2023" vs "fiscal 2025" swaps).
  5. Entity check    - every company named in the claim must appear in the cited evidence or be
                       the company that filed it (catches "AMD" <-> "Intel" swaps).
Answer-level decision:
  * coverage: every sub-question needs >= 1 supported claim, else it is reported as missing
  * supported_ratio < min_supported_claim_ratio  -> RETRY (more evidence), then ABSTAIN
  * unsupported claims are never shown as facts; they are moved to "unverified".

The verifier is evaluated on its own in eval/ (labelled claims -> precision/recall of flagging
unsupported claims), independent of answer quality.
"""
from __future__ import annotations

import re

from ..ingestion.entities import ALIASES, TICKER_TO_NAME
from ..retrieval.bm25 import tokenize
from .contradictions import _numbers

YEAR = re.compile(r"\b(20[0-4]\d)\b")


def _companies(text: str) -> set[str]:
    low = text.lower()
    return {canon for alias, canon in ALIASES.items() if re.search(rf"\b{re.escape(alias)}\b", low)}


def _years_ok(claim: str, texts: list[str], periods: set[str] = frozenset()) -> bool:
    ev_years = {y for t in texts for y in YEAR.findall(t)} | set(periods)
    return all(y in ev_years for y in YEAR.findall(claim))


def _entities_ok(claim: str, texts: list[str], filers: set[str] = frozenset()) -> bool:
    ev = {c for t in texts for c in _companies(t)} | set(filers)
    return _companies(claim) <= ev

SENT = re.compile(r"(?<=[.!?])\s+")


def _best_sentences(claim: str, texts: list[str], n: int = 4) -> list[str]:
    q = set(tokenize(claim))
    sents = [s for t in texts for s in SENT.split(t) if 5 <= len(s.split()) <= 80]
    return sorted(sents, key=lambda s: -len(q & set(tokenize(s))))[:n]


def _numbers_ok(claim: str, texts: list[str]) -> bool:
    claim_nums = {v for v, _ in _numbers(claim)}
    if not claim_nums:
        return True
    ev_nums = {v for t in texts for v, _ in _numbers(t)}
    # allow rounding: $26.97 billion in evidence vs "$27 billion" in claim
    return all(any(abs(c - e) <= max(0.02 * abs(e), 0.051) for e in ev_nums) for c in claim_nums)


def verify(answer: dict, evidence: list[dict], subqueries, nli=None, threshold: float = 0.6) -> dict:
    results = []
    for kind in ("facts", "inferences"):
        for item in answer.get(kind, []):
            idx = [int(s[1:]) - 1 for s in item.get("sources", []) if re.fullmatch(r"E\d+", s)]
            cited = [evidence[i]["text"] for i in idx if 0 <= i < len(evidence)]
            r = {"kind": kind, "claim": item["claim"], "sources": item.get("sources", []),
                 "citation_ok": bool(cited)}
            if not cited:
                r.update(status="unsupported", reason="no valid citation", entail=0.0)
                results.append(r)
                continue
            cited_ev = [evidence[i] for i in idx if 0 <= i < len(evidence)]
            periods = {str(e.get("report_date") or "")[:4] for e in cited_ev}
            filers = {TICKER_TO_NAME.get(e.get("ticker") or "", "") for e in cited_ev}
            r["numbers_ok"] = _numbers_ok(item["claim"], cited)
            r["years_ok"] = _years_ok(item["claim"], cited, periods)
            r["entities_ok"] = _entities_ok(item["claim"], cited, filers)
            premises = _best_sentences(item["claim"], cited)
            if nli is not None and premises:
                probs = nli.predict([(p, item["claim"]) for p in premises]
                                    + [(" ".join(premises), item["claim"])])
                ent = max(p.get("entailment", 0) for p in probs)
                con = max(p.get("contradiction", 0) for p in probs)
            else:                       # lexical fallback when no NLI model is loaded
                q = set(tokenize(item["claim"]))
                ent = max((len(q & set(tokenize(p))) / max(len(q), 1) for p in premises), default=0)
                con = 0.0
            r["entail"], r["contra"] = round(ent, 3), round(con, 3)
            # inferences combine evidence, so a single sentence rarely entails them: lower bar, but numbers must match
            thr = threshold if kind == "facts" else threshold * 0.6
            if con >= threshold and con > ent:
                r.update(status="contradicted", reason="evidence contradicts the claim")
            elif not r["numbers_ok"]:
                r.update(status="unsupported", reason="a number in the claim is not in the cited evidence")
            elif not r["years_ok"]:
                r.update(status="unsupported", reason="a year in the claim does not match the cited evidence")
            elif not r["entities_ok"]:
                r.update(status="unsupported", reason="a company in the claim is not in the cited evidence")
            elif ent >= thr:
                r.update(status="supported", reason="entailed by cited evidence")
            else:
                r.update(status="unsupported", reason="cited evidence does not entail the claim")
            results.append(r)

    supported = [r for r in results if r["status"] == "supported"]
    ratio = len(supported) / len(results) if results else 0.0
    covered = []
    for sq in subqueries:
        words = set(tokenize(sq.text)) - {"what", "how", "did", "does", "which", "fiscal"}
        hit = any(len(words & set(tokenize(r["claim"]))) >= 2 for r in supported)
        covered.append({"subquery": sq.text, "covered": hit})
    return {"claims": results, "supported_ratio": round(ratio, 3),
            "coverage": covered, "n_claims": len(results)}
