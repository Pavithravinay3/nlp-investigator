"""
Requirements A + C: named entity recognition and relationship extraction.

NER: spaCy `en_core_web_sm` (CNN-based, fast on CPU) as the working baseline.
Kept labels: ORG, PERSON, GPE, DATE, MONEY, PERCENT, PRODUCT.
(Later: compare against a transformer NER, e.g. dslim/bert-base-NER, on a few hand-labelled
chunks — that is one of the "transformer tasks" if you choose NER for Part C.)

Relation extraction: pattern-based, sentence level.
For each sentence that contains a relation cue phrase and at least one known ORG,
emit (subject, relation, object). The subject is the filing company (filings speak in
"we"), unless the sentence names another company first.
Why patterns and not a trained model: no labelled relation data exists for this corpus;
patterns are transparent, precise, and their errors are easy to explain in the failure
analysis. Limitation: recall is low (unusual phrasings are missed).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

KEEP = {"ORG", "PERSON", "GPE", "DATE", "MONEY", "PERCENT", "PRODUCT"}

# Canonical names so "NVIDIA Corporation", "Nvidia", "NVIDIA's" all map to one node
ALIASES = {
    "nvidia": "NVIDIA", "amd": "AMD", "advanced micro devices": "AMD", "intel": "Intel",
    "microsoft": "Microsoft", "apple": "Apple", "tsmc": "TSMC",
    "taiwan semiconductor": "TSMC", "samsung": "Samsung", "qualcomm": "Qualcomm",
    "google": "Alphabet", "alphabet": "Alphabet", "amazon": "Amazon", "meta": "Meta",
    "broadcom": "Broadcom", "arm": "Arm", "openai": "OpenAI", "oracle": "Oracle",
}
TICKER_TO_NAME = {"NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel", "MSFT": "Microsoft", "AAPL": "Apple"}

RELATION_CUES = {
    "competitor": r"\bcompet(e|es|ing|itor|itors|ition)\b",
    "customer": r"\bcustomers?\b|\bsales to\b|\baccounted for \d+%",
    "supplier": r"\bsuppliers?\b|\bfoundr(y|ies)\b|\bmanufactured by\b|\bwe rely on\b|\bsource[sd]? from\b",
    "partner": r"\bpartner(s|ship|ships)?\b|\bcollaborat(e|ion)\b|\bjoint venture\b",
    "acquisition": r"\bacquir(e|ed|es|ing)\b|\bacquisition of\b|\bmerger\b",
    "investment": r"\binvest(ed|ment|ments) in\b|\bequity stake\b",
}
RELATION_RES = {k: re.compile(v, re.IGNORECASE) for k, v in RELATION_CUES.items()}


def canonical(name: str) -> str | None:
    low = re.sub(r"['’]s$", "", name.lower()).strip(" .,")
    for alias, canon in ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return canon
    return None


@dataclass
class Relation:
    subject: str
    relation: str
    object: str
    sentence: str
    chunk_id: str


_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        # parser off (slow); the light sentence splitter is enough for sentence-level relations
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        _nlp.enable_pipe("senter")
    return _nlp


def extract(chunks, filer_ticker_of=lambda c: c.metadata.get("ticker"), batch_size=64):
    """chunks: iterable of Chunk. Yields (chunk_id, entities[list of (text,label)], relations[list[Relation]])."""
    chunks = list(chunks)
    nlp = get_nlp()
    for chunk, doc in zip(chunks, nlp.pipe((c.text for c in chunks), batch_size=batch_size)):
        ents = [(e.text, e.label_) for e in doc.ents if e.label_ in KEEP]
        filer = TICKER_TO_NAME.get(filer_ticker_of(chunk) or "")
        rels = []
        for sent in doc.sents:
            orgs = [canonical(e.text) for e in sent.ents if e.label_ == "ORG"]
            orgs = [o for o in dict.fromkeys(orgs) if o]          # unique, keep order
            if not orgs:
                continue
            for rel, rx in RELATION_RES.items():
                if not rx.search(sent.text):
                    continue
                subj = filer
                objs = [o for o in orgs if o != subj]
                if subj is None and len(orgs) >= 2:
                    subj, objs = orgs[0], orgs[1:]
                for o in objs if subj else []:
                    rels.append(Relation(subj, rel, o, sent.text.strip()[:400], chunk.chunk_id))
        yield chunk.chunk_id, ents, rels
