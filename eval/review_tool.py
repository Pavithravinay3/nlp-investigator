"""
Review the evaluation questions in Excel instead of editing JSON by hand.

  python eval/review_tool.py export    # candidates.jsonl (+ suggested hand-written questions) -> eval/review.xlsx
  ... open eval/review.xlsx in Excel, review, save ...
  python eval/review_tool.py import    # eval/review.xlsx -> eval/queries.jsonl (only rows with keep = y)
  python eval/review_tool.py add       # append eval/candidates_more.jsonl to the EXISTING sheet
                                       # (your keep / verified_by entries are not touched)

Columns you fill in:
  keep         y = use it, n = reject   (only rows with y are exported)
  verified_by  e.g. "Pavithra 12.12.2026 - checked quote in 10-K Item 7"
  You may edit query / reference_answer / quotes. For hand-written rows, fill
  reference_answer, quote1 + path1 (and quote2 + path2 for multi-document questions).
  quote = a short exact sentence from the filing that proves the answer;
  path  = the file it is in, e.g. data/raw/html/NVDA_10-K_2025-01-26_....html
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "eval" / "review.xlsx"
COLS = ["id", "keep", "type", "query", "reference_answer", "quote1", "path1", "quote2", "path2",
        "requires_multi_doc", "verified_by"]

SUGGESTED = [
    ("semantic", "What does Intel say are the main risks of its foundry strategy?"),
    ("semantic", "How does NVIDIA describe demand for its data center products?"),
    ("semantic", "What does AMD say drives its data center segment growth?"),
    ("semantic", "Which risks related to export controls does NVIDIA describe?"),
    ("semantic", "How does Microsoft describe the growth of its cloud business?"),
    ("semantic", "What does Apple say about its dependence on manufacturing partners in Asia?"),
    ("semantic", "What restructuring or cost-reduction actions does Intel describe?"),
    ("semantic", "How does AMD describe competition in the data center GPU market?"),
    ("semantic", "What does NVIDIA say about supply constraints or inventory?"),
    ("semantic", "How does Microsoft describe its investments in AI infrastructure?"),
    ("contradiction", "Do NVIDIA's earnings press release and 10-K report the same full-year revenue for fiscal 2025?"),
    ("contradiction", "Is AMD's non-GAAP gross margin the same as its GAAP gross margin?"),
    ("contradiction", "Does NVIDIA's quarterly revenue in a 10-Q contradict its annual revenue in the 10-K?"),
    ("contradiction", "Is Intel's segment revenue for its client business the same as its total revenue?"),
    ("contradiction", "Do Microsoft's reported operating income figures differ between documents for the same year?"),
    ("temporal", "What was Intel's net income in its latest annual report?"),
    ("temporal", "How did AMD's data center revenue change between fiscal 2024 and fiscal 2025?"),
    ("temporal", "What was NVIDIA's revenue in the most recent quarter in the corpus?"),
    ("multi_hop", "Which of the five companies reported the highest research and development expense in fiscal 2025?"),
    ("multi_hop", "Did Intel or AMD report higher net income in fiscal 2025?"),
    ("multi_hop", "Who does NVIDIA name as competitors, and what was that competitor's revenue in fiscal 2025?"),
    ("relationship", "Which company manufactures NVIDIA's chips?"),
]


def export():
    rows = []
    cand = ROOT / "eval" / "candidates.jsonl"
    for line in cand.open(encoding="utf-8"):
        c = json.loads(line)
        ev = c.get("evidence", []) + [{}, {}]
        rows.append({"id": c["id"], "keep": "", "type": c["type"], "query": c["query"],
                     "reference_answer": c["reference_answer"],
                     "quote1": ev[0].get("quote", ""), "path1": ev[0].get("local_path", ""),
                     "quote2": ev[1].get("quote", ""), "path2": ev[1].get("local_path", ""),
                     "requires_multi_doc": "y" if c.get("requires_multi_doc") else "n",
                     "verified_by": "" if c.get("status") != "verified" else c.get("verified_by", "")})
    for i, (t, q) in enumerate(SUGGESTED, 1):
        rows.append({"id": f"hand{i:02d}", "keep": "", "type": t, "query": q, "reference_answer": "",
                     "quote1": "", "path1": "", "quote2": "", "path2": "",
                     "requires_multi_doc": "y" if t in ("multi_hop", "contradiction") else "n", "verified_by": ""})
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "review"
    ws.append(COLS)
    for r in rows:
        ws.append([r[c] for c in COLS])
    widths = {"id": 9, "keep": 6, "type": 13, "query": 45, "reference_answer": 30, "quote1": 60, "path1": 25,
              "quote2": 45, "path2": 20, "requires_multi_doc": 9, "verified_by": 30}
    for i, c in enumerate(COLS, 1):
        col = ws.cell(1, i).column_letter
        ws.column_dimensions[col].width = widths[c]
        ws.cell(1, i).font = Font(bold=True)
        if c in ("keep", "verified_by"):
            ws.cell(1, i).fill = PatternFill("solid", fgColor="FFF2CC")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"
    wb.save(XLSX)
    print(f"{len(rows)} rows -> {XLSX}\nOpen it in Excel, set keep = y/n, fill verified_by, save (Ctrl+S).")


def add_more():
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment
    wb = load_workbook(XLSX)
    ws = wb.active
    header = [c.value for c in ws[1]]
    have = {row[0] for row in ws.iter_rows(min_row=2, values_only=True) if row and row[0]}
    added = 0
    for line in (ROOT / "eval" / "candidates_more.jsonl").open(encoding="utf-8"):
        c = json.loads(line)
        if c["id"] in have:
            continue
        ev = c.get("evidence", []) + [{}, {}]
        r = {"id": c["id"], "keep": "", "type": c["type"], "query": c["query"],
             "reference_answer": c["reference_answer"],
             "quote1": ev[0].get("quote", ""), "path1": ev[0].get("local_path", ""),
             "quote2": ev[1].get("quote", ""), "path2": ev[1].get("local_path", ""),
             "requires_multi_doc": "y" if c.get("requires_multi_doc") else "n", "verified_by": ""}
        ws.append([r.get(h, "") for h in header])
        for cell in ws[ws.max_row]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        added += 1
    wb.save(XLSX)
    print(f"{added} new rows added at the bottom of {XLSX} (existing rows unchanged)")


def do_import():
    from openpyxl import load_workbook
    ws = load_workbook(XLSX, read_only=True).active
    data = list(ws.iter_rows(values_only=True))
    header = [str(h) for h in data[0]]
    rows = [{h: ("" if v is None else str(v)) for h, v in zip(header, row)} for row in data[1:] if any(row)]
    out, problems = [], []
    for r in rows:
        if (r.get("keep") or "").strip().lower() not in ("y", "yes", "j", "ja", "1"):
            continue
        ev = [{"local_path": (r.get(f"path{i}") or "").strip(), "quote": (r.get(f"quote{i}") or "").strip()}
              for i in (1, 2) if (r.get(f"quote{i}") or "").strip()]
        q = {"id": r["id"], "type": r["type"].strip(), "query": r["query"].strip(),
             "reference_answer": (r.get("reference_answer") or "").strip(), "evidence": ev,
             "requires_multi_doc": (r.get("requires_multi_doc") or "n").strip().lower().startswith("y"),
             "status": "verified", "verified_by": (r.get("verified_by") or "").strip()}
        if not q["reference_answer"]:
            problems.append(f"{q['id']}: no reference_answer")
        if not q["verified_by"]:
            problems.append(f"{q['id']}: verified_by is empty")
        if q["type"] != "unanswerable" and not ev:
            problems.append(f"{q['id']}: no evidence quote")
        out.append(q)
    with (ROOT / "eval" / "queries.jsonl").open("w", encoding="utf-8") as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    by = {}
    for q in out:
        by[q["type"]] = by.get(q["type"], 0) + 1
    print(f"{len(out)} queries -> eval/queries.jsonl   by type: {by}")
    if len(out) < 50:
        print(f"!! The exam requires at least 50 queries - {50 - len(out)} more needed.")
    for p in problems:
        print("  check:", p)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export()
    elif cmd == "import":
        do_import()
    elif cmd == "add":
        add_more()
    else:
        print(__doc__)
