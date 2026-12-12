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
  6. Metric check    - a metric named in the claim (revenue, net income, ...) must be named in the evidence.
Decision: contradiction (NLI) -> contradicted; any rule fails -> unsupported; NLI entails -> supported;
numeric claim with all rules passing -> supported (rule-verified, because NLI is unreliable on tables);
otherwise unsupported.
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
    """Premises for NLI: the sentences sharing most words with the claim. Filings contain long
    flattened tables without full stops, so we also add a ~40-word window around every place
    where one of the claim's numbers occurs."""
    q = set(tokenize(claim))
    sents = [s for t in texts for s in SENT.split(t) if 5 <= len(s.split()) <= 80]
    best = sorted(sents, key=lambda s: -len(q & set(tokenize(s))))[:n]
    nums = {m.group(0) for m in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?", claim) if not YEAR.fullmatch(m.group(0))}
    for t in texts:
        words = t.split()
        for i, w in enumerate(words):
            if any(_same_value(w, n_) for n_ in nums):
                best.append(" ".join(words[max(0, i - 25):i + 15]))
    return list(dict.fromkeys(best))[:n + 3]


SCALES = (1.0, 1e3, 1e6, 1e9)


def _match(c: float, e: float, tol: float = 0.02) -> bool:
    """Equal up to rounding AND up to a reporting scale: tables say '93,736' (in millions),
    text says '$93.7 billion', the LLM may write '$93.74 billion'."""
    for s_ in SCALES:
        for a, b in ((c, e * s_), (c * s_, e)):
            if abs(a - b) <= max(tol * abs(b), 0.051 * (s_ if b == e * s_ else 1)):
                return True
    return False


def _same_value(word: str, num: str) -> bool:
    try:
        return _match(float(num.replace(",", "")), float(re.sub(r"[^\d.]", "", word) or "nan"))
    except ValueError:
        return False


def _numbers_ok(claim: str, texts: list[str], ignore_percent: bool = False) -> bool:
    claim_nums = [(v, u) for v, u in _numbers(claim) if not (ignore_percent and u == "%")]
    if not claim_nums:
        return True
    ev_nums = [(v, u) for t in texts for v, u in _numbers(t)]
    return all(any((u == eu or (u == "abs" and eu == "abs")) and _match(c, e) for e, eu in ev_nums)
               for c, u in claim_nums)


def _metric_ok(claim: str, texts: list[str]) -> bool:
    """Every financial metric named in the claim (revenue, net income, R&D, ...) must also be named in the evidence."""
    from .contradictions import METRIC_RES
    joined = " ".join(texts)
    return all(rx.search(joined) for rx in METRIC_RES.values() if rx.search(claim))


def verify(answer: dict, evidence: list[dict], subqueries, nli=None, threshold: float = 0.6) -> dict:
    results = []
    asked = set().union(*(_companies(sq.text) for sq in subqueries)) if subqueries else set()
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
            # inferences may contain DERIVED percentages (growth rates) that are not in any source
            r["numbers_ok"] = _numbers_ok(item["claim"], cited, ignore_percent=(kind == "inferences"))
            r["metric_ok"] = _metric_ok(item["claim"], cited)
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
            if asked and _companies(item["claim"]) and not (_companies(item["claim"]) & asked):
                r.update(status="off_topic", reason="true for its source, but about a company the question does not ask about")
            elif con >= threshold and con > ent:
                r.update(status="contradicted", reason="evidence contradicts the claim")
            elif not r["numbers_ok"]:
                r.update(status="unsupported", reason="a number in the claim is not in the cited evidence")
            elif not r["years_ok"]:
                r.update(status="unsupported", reason="a year in the claim does not match the cited evidence")
            elif not r["entities_ok"]:
                r.update(status="unsupported", reason="a company in the claim is not in the cited evidence")
            elif ent >= thr:
                r.update(status="supported", reason="entailed by cited evidence (NLI)")
            elif _numbers(item["claim"]) and r["metric_ok"]:
                # NLI models are trained on sentences and are unreliable on flattened tables
                # ("Net income $ 93,736 $ 96,995 ..."). For numeric claims the rule checks decide:
                # number, year, company and metric all match the cited evidence; NLI only vetoes.
                r.update(status="supported", reason="rule-verified: number, year, company and metric match "
                                                    "(NLI inconclusive on table text)")
            else:
                r.update(status="unsupported", reason="cited evidence does not entail the claim")
            results.append(r)

    supported = [r for r in results if r["status"] == "supported"]
    on_topic = [r for r in results if r["status"] != "off_topic"]       # off-topic claims are dropped, not "wrong"
    ratio = len(supported) / len(on_topic) if on_topic else 0.0
    covered = []
    for sq in subqueries:
        words = set(tokenize(sq.text)) - {"what", "how", "did", "does", "which", "fiscal", "year"}
        wanted = _companies(sq.text)
        # a claim only answers a sub-question about Apple if it is about Apple (true but off-topic
        # claims about another company must not make the question look answered)
        hit = any(len(words & set(tokenize(r["claim"]))) >= 2 and wanted <= _companies(r["claim"])
                  for r in supported)
        covered.append({"subquery": sq.text, "covered": hit})
    return {"claims": results, "supported_ratio": round(ratio, 3), "coverage": covered,
            "n_claims": len(results), "n_off_topic": len(results) - len(on_topic)}
