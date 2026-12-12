"""
Part A pipeline: load -> classify -> chunk -> deduplicate -> NER + relations -> store.

INCREMENTAL: documents already in the store (same SHA-1 of content) are skipped, and the
dedup index + classifier are reloaded from disk, so adding one new file only processes that file.

Usage:
    python scripts/build_index.py                 # everything in manifest + data/raw/pdf + data/raw/uploads
    python scripts/build_index.py --no-ner        # faster, skips spaCy
    python scripts/build_index.py --file some.pdf # add a single new document
    python scripts/build_index.py --reset         # delete the store and rebuild from scratch
    python scripts/build_index.py --reload-json   # replace the XBRL JSON documents (after a loader change)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from investigator.ingestion.chunking import chunk_document  # noqa: E402
from investigator.ingestion.classify import DocClassifier, label_of  # noqa: E402
from investigator.ingestion.dedup import Deduplicator  # noqa: E402
from investigator.ingestion.loaders import LOADERS, Document, load_document  # noqa: E402
from investigator.ingestion.store import Store  # noqa: E402

PROC = ROOT / "data" / "processed"
TEXT_CACHE = PROC / "text"
STATE = PROC / "ingest_state.pkl"       # dedup index + classifier


def cached_load(path: Path, meta: dict) -> Document:
    """Parsing big 10-K HTML is the slow part (~1 s/file): cache the cleaned text."""
    TEXT_CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{path.name}:{path.stat().st_size}".encode()).hexdigest()[:16]
    cache = TEXT_CACHE / f"{key}.txt"
    if path.suffix.lower() == ".json":           # cheap to parse and the loader evolves: never cached
        return load_document(path, meta)
    if cache.exists():
        from investigator.ingestion.loaders import _doc_id
        return Document(_doc_id(path), cache.read_text(encoding="utf-8"), str(path), LOADERS[path.suffix.lower()][0], meta)
    doc = load_document(path, meta)
    cache.write_text(doc.text, encoding="utf-8")
    return doc


def discover(single: str | None) -> list[tuple[Path, dict]]:
    if single:
        return [(Path(single).resolve(), {"source": "upload"})]
    items = []
    manifest = ROOT / "data" / "raw" / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.open(encoding="utf-8"):
            m = json.loads(line)
            items.append((ROOT / m["local_path"], m))
    for folder in ("pdf", "uploads"):
        d = ROOT / "data" / "raw" / folder
        if d.exists():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in LOADERS:
                    items.append((p, {"source": folder}))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--no-ner", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--reload-json", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())

    if args.reset and PROC.exists():
        for p in [PROC / "store.db", STATE]:
            p.unlink(missing_ok=True)
    store = Store(PROC / "store.db")
    if args.reload_json:
        old = [r[0] for r in store.db.execute("SELECT doc_id FROM documents WHERE fmt='json'")]
        for d in old:
            store.db.execute("DELETE FROM entities WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id=?)", (d,))
            store.db.execute("DELETE FROM relations WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id=?)", (d,))
            store.db.execute("DELETE FROM chunks WHERE doc_id=?", (d,))
            store.db.execute("DELETE FROM documents WHERE doc_id=?", (d,))
        store.commit()
        print(f"removed {len(old)} old XBRL documents; they are re-added below")

    if STATE.exists():
        state = pickle.loads(STATE.read_bytes())
        dedup, clf, clf_report = state["dedup"], state["clf"], state.get("clf_report")
    else:
        dedup = Deduplicator(cfg["dedup"]["near_duplicate_jaccard"], cfg["dedup"]["minhash_num_perm"])
        clf, clf_report = None, None

    t0 = time.time()
    items = discover(args.file)
    docs = []
    for path, meta in items:
        if not path.exists():
            print(f"  missing: {path}")
            continue
        doc = cached_load(path, meta)
        sha1 = hashlib.sha1(doc.text.encode("utf-8")).hexdigest()
        if store.has_sha1(sha1):
            continue                                  # incremental: already processed
        docs.append((doc, sha1))
    print(f"{len(docs)} new documents to process (of {len(items)} found) - loading took {time.time() - t0:.1f}s")
    if not docs:
        print(store.stats()); return

    # ---- classification: train once on SEC-labelled docs, evaluate leave-one-out ----
    if clf is None:
        labelled = [(d.text, label_of(d.metadata)) for d, _ in docs if label_of(d.metadata) and d.fmt != "json"]
        texts, labels = zip(*labelled)
        clf = DocClassifier()
        clf_report = clf.evaluate(list(texts), list(labels))
        clf.fit(list(texts), list(labels))
        print(f"Classifier leave-one-out accuracy: {clf_report['accuracy']:.3f} on {clf_report['n']} docs")
        print("Confusion (true -> predicted):", json.dumps(clf_report["confusion"], indent=1))

    # ---- chunk + dedup + store ----
    t1 = time.time()
    to_ner = []
    for doc, sha1 in docs:
        if doc.fmt == "json":                        # structured XBRL data: type is known
            doc_type, conf = "financial_facts", 1.0
        else:
            doc_type, conf = clf.predict(doc.text)
        if doc.fmt == "json":
            # one dated chunk per fiscal year, so time filters work on structured facts too
            from investigator.ingestion.chunking import Chunk
            from investigator.ingestion.loaders import companyfacts_blocks
            chunks = []
            for i, (year, end, text) in enumerate(companyfacts_blocks(Path(doc.source_path))):
                for j, part in enumerate(chunk_document(doc.doc_id, text, cfg["chunking"]["chunk_size_tokens"],
                                                        cfg["chunking"]["overlap_tokens"])):
                    chunks.append(Chunk(f"{doc.doc_id}:{year}:{j}", doc.doc_id, part.text, len(chunks),
                                        f"XBRL facts FY{year}", {**doc.metadata, "report_date": end}))
        else:
            chunks = chunk_document(doc.doc_id, doc.text, cfg["chunking"]["chunk_size_tokens"],
                                    cfg["chunking"]["overlap_tokens"], doc.metadata)
        for c in chunks:
            dup = dedup.check_and_add(c.chunk_id, c.text)
            store.add_chunk(c, dup)
            if dup["status"] != "exact":
                to_ner.append(c)
        store.add_document(doc, sha1, doc_type, conf, len(chunks))
        true = label_of(doc.metadata) or "?"
        print(f"  {Path(doc.source_path).name[:60]:60} type={doc_type:17} (true {true}) chunks={len(chunks)}")
    store.commit()
    print(f"Chunking + dedup: {time.time() - t1:.1f}s")

    # ---- NER + relations ----
    if not args.no_ner:
        from investigator.ingestion.entities import extract
        t2 = time.time()
        for i, (cid, ents, rels) in enumerate(extract(to_ner)):
            store.add_entities(cid, ents, rels)
            if i % 500 == 0:
                print(f"  NER {i}/{len(to_ner)}"); store.commit()
        store.commit()
        print(f"NER + relations: {time.time() - t2:.1f}s")

    STATE.write_bytes(pickle.dumps({"dedup": dedup, "clf": clf, "clf_report": clf_report}))
    (PROC / "ingest_stats.json").write_text(json.dumps({**store.stats(), "classifier": clf_report}, indent=2))
    print(json.dumps(store.stats(), indent=2))


if __name__ == "__main__":
    main()
