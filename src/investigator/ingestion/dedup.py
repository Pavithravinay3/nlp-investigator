"""
Requirement A: duplicate and near-duplicate detection.

Two levels:
1. Exact duplicates: SHA-1 of the normalised text (lower-case, whitespace collapsed).
   O(1) lookup in a dict.
2. Near-duplicates: MinHash + Locality-Sensitive Hashing (LSH) over word 5-shingles.

Why MinHash (explain in the exam):
* Similarity of two texts = Jaccard similarity of their shingle sets: |A ∩ B| / |A ∪ B|.
* Computing it for every pair is O(n²) — 7,000 chunks = ~25 million comparisons.
* MinHash: apply k random hash functions to every shingle and keep the minimum per function.
  P[min_hash(A) == min_hash(B)] = Jaccard(A, B), so the fraction of equal minima over k=128
  functions is an unbiased estimate of Jaccard.
* LSH splits the 128 values into bands; texts that agree on a whole band land in the same
  bucket, so only likely-similar candidates are compared -> roughly linear time.

Why this matters for SEC filings: 10-Qs repeat whole paragraphs from the previous quarter
(risk factors, legal boilerplate). Duplicates waste retrieval slots (top-k fills with copies)
and would make "contradiction" detection compare a paragraph with itself.
Policy: exact duplicates are not indexed; near-duplicates ARE indexed but linked
(`near_duplicate_of`) so retrieval can collapse them and the UI can show "also in: ...".
"""
from __future__ import annotations

import hashlib
import re

from datasketch import MinHash, MinHashLSH


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def shingles(text: str, n: int = 5) -> set[str]:
    words = normalise(text).split()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


class Deduplicator:
    def __init__(self, threshold: float = 0.85, num_perm: int = 128):
        self.threshold, self.num_perm = threshold, num_perm
        self.exact: dict[str, str] = {}                 # sha1 -> first item id
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.minhashes: dict[str, MinHash] = {}

    def _minhash(self, text: str) -> MinHash:
        m = MinHash(num_perm=self.num_perm)
        for s in shingles(text):
            m.update(s.encode("utf-8"))
        return m

    def check_and_add(self, item_id: str, text: str) -> dict:
        """Returns {'status': 'new'|'exact'|'near', 'of': other_id|None, 'similarity': float}.
        Incremental: every call adds to the index, nothing is rebuilt."""
        if item_id in self.minhashes:                      # re-ingesting the same chunk id: replace it
            self.lsh.remove(item_id)
            del self.minhashes[item_id]
            self.exact = {k: v for k, v in self.exact.items() if v != item_id}
        h = hashlib.sha1(normalise(text).encode("utf-8")).hexdigest()
        if h in self.exact:
            return {"status": "exact", "of": self.exact[h], "similarity": 1.0}
        self.exact[h] = item_id

        m = self._minhash(text)
        best, best_sim = None, 0.0
        for cand in self.lsh.query(m):
            sim = m.jaccard(self.minhashes[cand])
            if sim > best_sim:
                best, best_sim = cand, sim
        self.lsh.insert(item_id, m)
        self.minhashes[item_id] = m
        if best is not None and best_sim >= self.threshold:
            return {"status": "near", "of": best, "similarity": round(best_sim, 3)}
        return {"status": "new", "of": None, "similarity": round(best_sim, 3)}
