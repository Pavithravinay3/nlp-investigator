"""
Requirement B: one retrieval algorithm implemented FROM SCRATCH (BM25 / Okapi).

    score(D, Q) = sum_{t in Q} IDF(t) * ( f(t,D) * (k1 + 1) )
                                       / ( f(t,D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(t) = ln( (N - n(t) + 0.5) / (n(t) + 0.5) + 1 )

  f(t,D) : how often term t occurs in document D        (term frequency)
  |D|    : length of D in tokens;  avgdl: average document length
  N      : number of documents;    n(t): number of documents containing t
  k1     : TF saturation (typ. 1.2-2.0). The 10th occurrence adds much less than the 1st.
  b      : length normalisation (0 = none, 1 = full). Long docs don't win just by being long.

Why "+1" inside the log: the original Robertson IDF becomes NEGATIVE for terms that occur
in more than half of the documents (e.g. "revenue" in a financial corpus). Negative weights
would make a document *worse* for containing a query word. The +1 (as in Lucene/Elasticsearch)
keeps IDF > 0 while preserving the ordering: rare terms still weigh much more.

Efficiency: an inverted index (term -> list of (doc index, tf)) means a query only touches
documents that contain at least one query term, instead of scoring the whole collection.

Incremental (requirement A): add() only updates the postings and the length statistics.
avgdl and IDF are computed at query time from the current counts, so nothing is rebuilt.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

# Small stop-word list: frequent function words carry no topical signal and would
# only add noise + work. We deliberately do NOT stem, because exact financial terms
# ("operating" vs "operations", product names like "H100") matter for lexical search.
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this "
    "to was were will with which our we".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case; keep words and numbers incl. decimals/thousands (26.97, 2,345)."""
    return [t for t in re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)  # term -> [(doc_idx, tf)]
        self.total_len = 0

    # ---------- indexing ----------
    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        idx = len(self.doc_ids)
        self.doc_ids.append(doc_id)
        self.doc_len.append(len(tokens))
        self.total_len += len(tokens)
        for term, tf in Counter(tokens).items():
            self.postings[term].append((idx, tf))

    def add_many(self, items) -> None:
        for doc_id, text in items:
            self.add(doc_id, text)

    # ---------- statistics ----------
    @property
    def N(self) -> int:
        return len(self.doc_ids)

    @property
    def avgdl(self) -> float:
        return self.total_len / self.N if self.N else 0.0

    def idf(self, term: str) -> float:
        n_t = len(self.postings.get(term, ()))
        return math.log((self.N - n_t + 0.5) / (n_t + 0.5) + 1.0)

    # ---------- querying ----------
    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if self.N == 0:
            return []
        avgdl = self.avgdl
        scores: defaultdict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):          # each query term counted once
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for idx, tf in plist:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[idx] / avgdl)
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [(self.doc_ids[i], s) for i, s in top]
