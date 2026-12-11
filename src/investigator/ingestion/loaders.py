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


def load_companyfacts_json(path: Path, forms=("10-K", "10-Q")) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    name = data.get("entityName", path.stem)
    lines = []
    for concept, label in KEY_CONCEPTS.items():
        node = data.get("facts", {}).get("us-gaap", {}).get(concept)
        if not node:
            continue
        for unit, facts in node["units"].items():
            for f in facts:
                if f.get("form") not in forms or "start" not in f:
                    continue
                lines.append(
                    f"{name} reported {label} of {f['val']:,} {unit} for the period "
                    f"{f['start']} to {f['end']} (fiscal year {f.get('fy')}, {f.get('fp')}; "
                    f"form {f['form']} filed {f.get('filed')}; accession {f.get('accn')})."
                )
    return "\n".join(lines)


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
