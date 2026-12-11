"""
Requirement A: text representation -> overlapping chunks that remember their section.

Design decisions (defend these):
* Word-based windows (~1 word ≈ 1.3 tokens) keep it model-independent and fast; the
  size is a Part G parameter (config.yaml: chunking.chunk_size_tokens).
* Overlap (default 64) so a fact that straddles a boundary is fully inside at least one chunk.
* Section-aware: 10-K/10-Q text is organised in "Item 1A. Risk Factors", "Item 7. MD&A", ...
  We detect those headings and (1) never let a chunk span two sections and (2) store the
  section name as metadata, so the router/answer can say *where* a fact came from.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# "Item 7." / "ITEM 1A." / "Item 7A —" at the start of a short line
ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[a-c]?)\s*[.:\-—–]?\s*(.{0,120})$", re.IGNORECASE)

WORDS_PER_TOKEN = 0.75  # rough average for English financial text


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int
    section: str = ""
    metadata: dict = field(default_factory=dict)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return [(section_name, section_text)]. Text before the first heading -> 'Preamble'."""
    sections, name, buf = [], "Preamble", []
    for line in text.splitlines():
        m = ITEM_RE.match(line)
        if m and len(line) < 140:
            if buf:
                sections.append((name, "\n".join(buf)))
            title = m.group(2).strip(" .")
            name = f"Item {m.group(1).upper()}" + (f". {title}" if title else "")
            buf = []
        else:
            buf.append(line)
    if buf:
        sections.append((name, "\n".join(buf)))
    # Table of contents lists all items with tiny bodies; merge empty sections away
    return [(n, t) for n, t in sections if len(t.split()) >= 20] or [("Full text", text)]


def chunk_document(doc_id: str, text: str, size_tokens: int = 384, overlap_tokens: int = 64,
                   metadata: dict | None = None) -> list[Chunk]:
    size = max(20, int(size_tokens * WORDS_PER_TOKEN))
    step = max(1, size - int(overlap_tokens * WORDS_PER_TOKEN))
    chunks, pos = [], 0
    for section, body in split_sections(text):
        words = body.split()
        for start in range(0, len(words), step):
            piece = words[start:start + size]
            if len(piece) < 15 and start > 0:   # tiny tail already covered by the overlap
                break
            chunks.append(Chunk(f"{doc_id}:{pos}", doc_id, " ".join(piece), pos, section, dict(metadata or {})))
            pos += 1
            if start + size >= len(words):
                break
    return chunks
