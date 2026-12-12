"""
Requirement A: support >= 3 document formats / source types.

Every loader returns a `Document` with plain text + metadata, so everything
downstream (dedup, NER, chunking, indexing) is format-independent.

Formats: HTML (10-K/10-Q/press releases), JSON (XBRL company facts),
PDF (annual reports / investor presentations), TXT/MD (anything pasted by the examiner).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    text: str
    source_path: str
    fmt: str
    metadata: dict = field(default_factory=dict)


def _doc_id(path: Path) -> str:
    return hashlib.sha1(str(path.name).encode()).hexdigest()[:12]


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def load_html(path: Path) -> str:
    import warnings
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    # Inline-XBRL hidden header (ix:header) holds machine data, not prose
    for tag in soup.find_all(re.compile(r"^ix:header$", re.I)):
        tag.decompose()
    return _clean(soup.get_text("\n"))


def load_pdf(path: Path) -> str:
    import fitz  # PyMuPDF
    with fitz.open(path) as pdf:
        return _clean("\n\n".join(page.get_text() for page in pdf))


# A small set of headline XBRL concepts turned into sentences so they become
# searchable and comparable with the prose (useful for contradiction detection).
KEY_CONCEPTS = {
    "Revenues": "total revenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "NetIncomeLoss": "net income",
    "GrossProfit": "gross profit",
    "OperatingIncomeLoss": "operating income",
    "ResearchAndDevelopmentExpense": "research and development expense",
    "EarningsPerShareDiluted": "diluted earnings per share",
}


def companyfacts_blocks(path: Path, since_year: int = 2021) -> list[tuple[int, str, str]]:
    """XBRL company facts -> one text block per fiscal year: [(year, latest period end, text)].

    * Fiscal year = calendar year in which the period ENDS (same rule as for the filings:
      NVIDIA FY2025 ends Jan 2025, Microsoft FY2025 ends June 2025). The XBRL field 'fy' is the
      fiscal year of the FILING that reported the value, not of the period itself (a FY2010 10-K
      also reports 2008 values) - using it mislabels history, so it is NOT used.
    * Only annual (~1 year) periods ending in/after `since_year` (see comment below on quarters).
    * The same value is reported again in later filings (prior-year columns): keep one copy,
      the most recently filed (restatements win).
    """
    from datetime import date
    data = json.loads(path.read_text(encoding="utf-8"))
    name = data.get("entityName", path.stem)
    facts = {}
    for concept, label in KEY_CONCEPTS.items():
        node = data.get("facts", {}).get("us-gaap", {}).get(concept)
        if not node:
            continue
        for unit, items in node["units"].items():
            for f in items:
                if f.get("form") not in ("10-K", "10-Q") or "start" not in f or int(f["end"][:4]) < since_year:
                    continue
                days = (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days
                # annual periods only: quarter-ends cannot be mapped to fiscal years by calendar year
                # (Apple's quarter ending Dec 2025 belongs to FY2026), and quarterly lines next to
                # annual ones made the LLM answer "fiscal year" questions with quarterly values.
                # Quarterly figures remain available from the 10-Q text.
                kind = "annual" if 350 <= days <= 380 else None
                if not kind:
                    continue
                key = (label, f["start"], f["end"])
                if key not in facts or f.get("filed", "") > facts[key][1].get("filed", ""):
                    facts[key] = (unit, f, kind)
    by_year: dict[int, list] = {}
    for (label, start, end), (unit, f, kind) in sorted(facts.items(), key=lambda x: (x[0][2], x[0][0])):
        v = f["val"]
        if unit == "USD":
            amount = (f"${v / 1e9:.2f} billion ({v:,} USD)" if abs(v) >= 1e9
                      else f"${v / 1e6:,.0f} million ({v:,} USD)")
        else:
            amount = f"{v} {unit}"
        year = int(end[:4])
        when = (f"for fiscal year {year} (period {start} to {end})" if kind == "annual"
                else f"for the quarter ended {end} (fiscal year {year})")
        by_year.setdefault(year, []).append(
            (end, f"{name} reported {label} of {amount} {when}; source: form {f['form']} filed {f.get('filed')}."))
    return [(y, max(e for e, _ in rows), "\n".join(t for _, t in rows)) for y, rows in sorted(by_year.items())]


def load_companyfacts_json(path: Path) -> str:
    return "\n\n".join(f"Fiscal year {y}:\n{text}" for y, _, text in companyfacts_blocks(path))


def load_txt(path: Path) -> str:
    return _clean(path.read_text(encoding="utf-8", errors="ignore"))


LOADERS = {
    ".html": ("html", load_html), ".htm": ("html", load_html),
    ".pdf": ("pdf", load_pdf),
    ".json": ("json", load_companyfacts_json),
    ".txt": ("txt", load_txt), ".md": ("txt", load_txt),
}


def load_document(path: str | Path, metadata: dict | None = None) -> Document:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported format: {ext}. Supported: {sorted(LOADERS)}")
    fmt, fn = LOADERS[ext]
    return Document(_doc_id(path), fn(path), str(path), fmt, dict(metadata or {}))


def load_manifest(manifest_path: str | Path, root: str | Path) -> list[Document]:
    """Load every file listed by scripts/download_sec.py, keeping its provenance metadata."""
    root = Path(root)
    docs = []
    for line in Path(manifest_path).open(encoding="utf-8"):
        meta = json.loads(line)
        docs.append(load_document(root / meta["local_path"], meta))
    return docs
