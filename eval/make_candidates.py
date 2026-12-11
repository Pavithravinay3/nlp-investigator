"""
Propose CANDIDATE evaluation questions with reference answers + evidence quotes.

How the reference answers are verified independently:
  The answer comes from the structured XBRL data (data.sec.gov, JSON), and the evidence quote
  must be found in the filing TEXT (HTML) of the same company and fiscal year. Two independent
  sources must agree on the number, otherwise no candidate is produced.
  -> YOU must still open each candidate's source, check it, and set "status": "verified"
     (or edit / reject it). Write the remaining types (semantic, relationship, contradiction)
     by hand; this script only prints templates for them.

Writes eval/candidates.jsonl. Copy accepted lines into eval/queries.jsonl.
Fiscal year = calendar year in which the fiscal year ENDS (NVIDIA FY2025 ends Jan 2025,
Microsoft FY2025 ends June 2025) — consistent with how the system dates documents.

Usage:  python eval/make_candidates.py
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from investigator.ingestion.entities import TICKER_TO_NAME  # noqa: E402

CONCEPTS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "net income": ["NetIncomeLoss"],
    "research and development expense": ["ResearchAndDevelopmentExpense"],
}


def annual_values(facts_json: dict, concepts: list[str]) -> dict[int, float]:
    """fiscal-year-end year -> value, using 10-K facts that cover ~one year."""
    out = {}
    for c in concepts:
        node = facts_json.get("facts", {}).get("us-gaap", {}).get(c)
        if not node:
            continue
        for f in node["units"].get("USD", []):
            if f.get("form") != "10-K" or "start" not in f:
                continue
            days = (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days
            if 350 <= days <= 380:
                out[int(f["end"][:4])] = f["val"]          # later filings overwrite -> latest restated value
        if out:
            break
    return out


def find_quote(db, ticker: str, year: int, value: float) -> tuple[str, str] | None:
    """Look for the value (as written in filings: '$ 130,497' million or '$130.5 billion') in that year's 10-K text."""
    millions = f"{round(value / 1e6):,}"
    billions = f"{value / 1e9:.1f}"
    rows = db.execute("SELECT c.text, d.source_path FROM chunks c JOIN documents d ON c.doc_id=d.doc_id "
                      "WHERE c.ticker=? AND c.form='10-K' AND substr(c.report_date,1,4)=?",
                      (ticker, str(year))).fetchall()
    for text, src in rows:
        for pat in (rf"\$\s?{re.escape(billions)} billion", rf"(?<![\d,.]){re.escape(millions)}(?![\d,])"):
            m = re.search(pat, text)
            if m:
                a, b = max(0, m.start() - 120), min(len(text), m.end() + 60)
                try:
                    src = str(Path(src).resolve().relative_to(ROOT)).replace("\\", "/")
                except ValueError:
                    pass
                return text[a:b].strip(), src
    return None


def fmt(v: float) -> str:
    return f"${v / 1e9:.2f} billion" if abs(v) >= 1e9 else f"${v / 1e6:,.0f} million"


def more(db):
    """Second batch (python eval/make_candidates.py --more): temporal + multi-hop questions for
    net income and R&D, and comparisons of absolute values. Ids 'more###' so the first batch
    (and its review) stays untouched. Same two-source verification as the first batch."""
    existing = {json.loads(l)["query"] for l in (ROOT / "eval" / "candidates.jsonl").open(encoding="utf-8")}
    vals = {}
    for jf in sorted((ROOT / "data/raw/json").glob("*_companyfacts.json")):
        ticker = jf.name.split("_")[0]
        data = json.loads(jf.read_text(encoding="utf-8"))
        for metric, concepts in CONCEPTS.items():
            vals[(ticker, metric)] = annual_values(data, concepts)
    cands, n = [], 0

    def add(c):
        nonlocal n
        if c["query"] in existing:
            return
        n += 1
        c["id"] = f"more{n:03d}"
        cands.append(c)
        existing.add(c["query"])

    # temporal: every metric, every consecutive pair of years with both values in the text
    for (ticker, metric), series in vals.items():
        name = TICKER_TO_NAME.get(ticker, ticker)
        ys = sorted(series)
        for y0, y1 in zip(ys, ys[1:]):
            if y1 < 2024:
                continue
            a, b = series[y0], series[y1]
            qa, qb = find_quote(db, ticker, y0, a), find_quote(db, ticker, y1, b)
            if not (qa and qb):
                continue
            add({"type": "temporal",
                 "query": f"How did {name}'s {metric} change from fiscal {y0} to fiscal {y1}?",
                 "reference_answer": f"From {fmt(a)} to {fmt(b)} ({(b - a) / abs(a):+.1%}).",
                 "evidence": [{"local_path": qa[1], "quote": qa[0]}, {"local_path": qb[1], "quote": qb[0]}],
                 "requires_multi_doc": qa[1] != qb[1], "status": "unverified",
                 "verified_by": "XBRL values matched in 10-K text - CHECK MANUALLY"})

    # multi-hop: which of two companies had the higher value (net income, R&D) in the same fiscal year
    tick = [t for t in TICKER_TO_NAME]
    for metric, verb in (("net income", "report higher net income"), ("research and development expense", "spend more on research and development")):
        for i, t1 in enumerate(tick):
            for t2 in tick[i + 1:]:
                s1, s2 = vals.get((t1, metric), {}), vals.get((t2, metric), {})
                for y in sorted(set(s1) & set(s2))[-1:]:
                    q1, q2 = find_quote(db, t1, y, s1[y]), find_quote(db, t2, y, s2[y])
                    if not (q1 and q2):
                        continue
                    n1, n2 = TICKER_TO_NAME[t1], TICKER_TO_NAME[t2]
                    winner = n1 if s1[y] > s2[y] else n2
                    add({"type": "multi_hop", "query": f"Did {n1} or {n2} {verb} in fiscal {y}?",
                         "reference_answer": f"{winner}. {n1}: {fmt(s1[y])}; {n2}: {fmt(s2[y])}.",
                         "evidence": [{"local_path": q1[1], "quote": q1[0]}, {"local_path": q2[1], "quote": q2[0]}],
                         "requires_multi_doc": True, "status": "unverified",
                         "verified_by": "XBRL values matched in 10-K text - CHECK MANUALLY"})

    out = ROOT / "eval" / "candidates_more.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    by = {}
    for c in cands:
        by[c["type"]] = by.get(c["type"], 0) + 1
    print(f"{len(cands)} more candidates -> {out}\nby type: {by}")
    print("Add them to your sheet (close Excel first):  python eval/review_tool.py add")


def main():
    db = sqlite3.connect(ROOT / "data/processed/store.db")
    if "--more" in sys.argv:
        more(db)
        return
    cands, n = [], 0
    vals = {}
    for jf in sorted((ROOT / "data/raw/json").glob("*_companyfacts.json")):
        ticker = jf.name.split("_")[0]
        name = TICKER_TO_NAME.get(ticker, ticker)
        data = json.loads(jf.read_text(encoding="utf-8"))
        for metric, concepts in CONCEPTS.items():
            series = annual_values(data, concepts)
            vals[(ticker, metric)] = series
            for year in sorted(series)[-3:]:
                found = find_quote(db, ticker, year, series[year])
                if not found:
                    continue
                quote, src = found
                n += 1
                cands.append({"id": f"cand{n:03d}", "type": "exact",
                              "query": f"What was {name}'s {metric} for fiscal year {year}?",
                              "reference_answer": fmt(series[year]),
                              "evidence": [{"local_path": src, "quote": quote}],
                              "requires_multi_doc": False, "status": "unverified",
                              "verified_by": "XBRL value matched in 10-K text - CHECK MANUALLY"})

    # temporal: change between the last two years, same company (needs two values)
    for (ticker, metric), series in vals.items():
        ys = sorted(series)[-2:]
        if metric != "revenue" or len(ys) < 2:
            continue
        a, b = series[ys[0]], series[ys[1]]
        qa, qb = find_quote(db, ticker, ys[0], a), find_quote(db, ticker, ys[1], b)
        if not (qa and qb):
            continue
        n += 1
        name = TICKER_TO_NAME.get(ticker, ticker)
        cands.append({"id": f"cand{n:03d}", "type": "temporal",
                      "query": f"How did {name}'s revenue change from fiscal {ys[0]} to fiscal {ys[1]}?",
                      "reference_answer": f"From {fmt(a)} to {fmt(b)} ({(b - a) / a:+.1%}).",
                      "evidence": [{"local_path": qa[1], "quote": qa[0]}, {"local_path": qb[1], "quote": qb[0]}],
                      "requires_multi_doc": qa[1] != qb[1], "status": "unverified",
                      "verified_by": "XBRL values matched in 10-K text - CHECK MANUALLY"})

    # multi-hop comparisons: growth of two companies in the same fiscal year
    tick = [t for t in TICKER_TO_NAME if (t, "revenue") in vals]
    for i, t1 in enumerate(tick):
        for t2 in tick[i + 1:]:
            s1, s2 = vals[(t1, "revenue")], vals[(t2, "revenue")]
            for y in sorted(set(s1) & set(s2) & {y + 1 for y in s1} & {y + 1 for y in s2})[-1:]:
                g1, g2 = s1[y] / s1[y - 1] - 1, s2[y] / s2[y - 1] - 1
                q1, q2 = find_quote(db, t1, y, s1[y]), find_quote(db, t2, y, s2[y])
                if not (q1 and q2):
                    continue
                n += 1
                n1, n2 = TICKER_TO_NAME[t1], TICKER_TO_NAME[t2]
                winner = n1 if g1 > g2 else n2
                cands.append({"id": f"cand{n:03d}", "type": "multi_hop",
                              "query": f"Did {n1} or {n2} grow revenue faster in fiscal {y}?",
                              "reference_answer": f"{winner}. {n1}: {g1:+.1%} ({fmt(s1[y])}); {n2}: {g2:+.1%} ({fmt(s2[y])}).",
                              "evidence": [{"local_path": q1[1], "quote": q1[0]}, {"local_path": q2[1], "quote": q2[0]}],
                              "requires_multi_doc": True, "status": "unverified",
                              "verified_by": "XBRL values matched in 10-K text - CHECK MANUALLY"})

    # unanswerable (tests abstention): periods / facts not in the corpus
    for name in ("NVIDIA", "Apple", "Intel"):
        n += 1
        cands.append({"id": f"cand{n:03d}", "type": "unanswerable",
                      "query": f"What was {name}'s revenue in fiscal 2031?", "reference_answer": "ABSTAIN",
                      "evidence": [], "requires_multi_doc": False, "status": "verified",
                      "verified_by": "no 2031 filings exist in the corpus"})
    for q in ("What was Microsoft's revenue from its Mars colony operations?",
              "How many employees does AMD have in Antarctica?"):
        n += 1
        cands.append({"id": f"cand{n:03d}", "type": "unanswerable", "query": q, "reference_answer": "ABSTAIN",
                      "evidence": [], "requires_multi_doc": False, "status": "verified",
                      "verified_by": "not reported in any filing"})

    # relationship candidates from the extracted relations (MUST be checked: extraction can be wrong)
    for subj, rel, obj, sent, cnt, src in db.execute(
            "SELECT r.subject, r.relation, r.object, r.sentence, COUNT(*) c, MIN(d.source_path) FROM relations r "
            "JOIN chunks ch ON ch.chunk_id = r.chunk_id JOIN documents d ON d.doc_id = ch.doc_id "
            "WHERE r.relation IN ('competitor','supplier','customer') GROUP BY r.subject, r.relation, r.object "
            "ORDER BY c DESC LIMIT 8"):
        try:
            src = str(Path(src).resolve().relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            pass
        n += 1
        q = {"competitor": f"Does {subj} name {obj} as a competitor?",
             "supplier": f"Does {subj} rely on {obj} as a supplier or manufacturer?",
             "customer": f"Is {obj} described as a customer of {subj}?"}[rel]
        cands.append({"id": f"cand{n:03d}", "type": "relationship", "query": q,
                      "reference_answer": f"Yes - {sent[:200]}", "evidence": [{"local_path": src, "quote": sent[:200]}],
                      "requires_multi_doc": False, "status": "unverified",
                      "verified_by": f"extracted relation (seen {cnt}x) - CHECK THE SENTENCE"})

    out = ROOT / "eval" / "candidates.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    by = {}
    for c in cands:
        by[c["type"]] = by.get(c["type"], 0) + 1
    print(f"{len(cands)} candidates -> {out}\nby type: {by}")
    print("\nWrite these by hand (about 10 semantic, 5 contradiction), e.g.:\n"
          "  semantic:      'What does Intel say are the main risks of its foundry strategy?'\n"
          "  semantic:      'How does NVIDIA describe demand for its data center products?'\n"
          "  contradiction: 'Do NVIDIA's press release and 10-K report the same full-year revenue?'\n"
          "  contradiction: 'Is AMD's non-GAAP gross margin the same as its GAAP gross margin?'")


if __name__ == "__main__":
    main()
