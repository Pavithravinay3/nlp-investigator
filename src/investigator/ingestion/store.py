"""
Requirement A: metadata management + incremental updates.

One SQLite file (data/processed/store.db). Why SQLite: zero setup, a single file,
real SQL for metadata filters (ticker, form, period, section), and safe incremental inserts.
Every chunk keeps its provenance (document, URL, filing date, section) so every answer can cite it.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, source_path TEXT, fmt TEXT, sha1 TEXT UNIQUE,
    doc_type TEXT, doc_type_conf REAL, ticker TEXT, form TEXT,
    filing_date TEXT, report_date TEXT, url TEXT, n_chunks INTEGER, meta_json TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT, position INTEGER, section TEXT, text TEXT,
    dup_status TEXT, dup_of TEXT, ticker TEXT, form TEXT, report_date TEXT
);
CREATE TABLE IF NOT EXISTS entities (chunk_id TEXT, text TEXT, label TEXT);
CREATE TABLE IF NOT EXISTS relations (subject TEXT, relation TEXT, object TEXT, sentence TEXT, chunk_id TEXT);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS ix_ent_text ON entities(text);
CREATE INDEX IF NOT EXISTS ix_rel_subj ON relations(subject, object);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def has_sha1(self, sha1: str) -> bool:
        return self.db.execute("SELECT 1 FROM documents WHERE sha1=?", (sha1,)).fetchone() is not None

    def add_document(self, doc, sha1: str, doc_type: str, conf: float, n_chunks: int) -> None:
        m = doc.metadata
        self.db.execute(
            "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (doc.doc_id, doc.source_path, doc.fmt, sha1, doc_type, conf, m.get("ticker"), m.get("form"),
             m.get("filing_date"), m.get("report_date"), m.get("url"), n_chunks, json.dumps(m)),
        )

    def add_chunk(self, c, dup: dict) -> None:
        m = c.metadata
        self.db.execute(
            "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
            (c.chunk_id, c.doc_id, c.position, c.section, c.text, dup["status"], dup["of"],
             m.get("ticker"), m.get("form"), m.get("report_date") or m.get("filing_date")),
        )

    def add_entities(self, chunk_id: str, ents, rels) -> None:
        self.db.executemany("INSERT INTO entities VALUES (?,?,?)", [(chunk_id, t, l) for t, l in ents])
        self.db.executemany("INSERT INTO relations VALUES (?,?,?,?,?)",
                            [(r.subject, r.relation, r.object, r.sentence, r.chunk_id) for r in rels])

    def commit(self) -> None:
        self.db.commit()

    def chunks(self, include_exact_dups: bool = False):
        q = "SELECT * FROM chunks" + ("" if include_exact_dups else " WHERE dup_status != 'exact'")
        return self.db.execute(q + " ORDER BY doc_id, position").fetchall()

    def stats(self) -> dict:
        one = lambda q: self.db.execute(q).fetchone()[0]
        return {
            "documents": one("SELECT COUNT(*) FROM documents"),
            "chunks": one("SELECT COUNT(*) FROM chunks"),
            "exact_duplicate_chunks": one("SELECT COUNT(*) FROM chunks WHERE dup_status='exact'"),
            "near_duplicate_chunks": one("SELECT COUNT(*) FROM chunks WHERE dup_status='near'"),
            "entities": one("SELECT COUNT(*) FROM entities"),
            "relations": one("SELECT COUNT(*) FROM relations"),
            "doc_types": dict(self.db.execute("SELECT doc_type, COUNT(*) FROM documents GROUP BY doc_type").fetchall()),
        }
