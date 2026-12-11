"""
Requirement B: semantic (dense) retrieval with sentence-transformers + FAISS.

* Bi-encoder: every chunk is embedded ONCE into a vector (offline); a query is embedded at
  search time and compared by cosine similarity. Vectors are L2-normalised, so the inner
  product equals cosine similarity.
* Exact vs approximate index (Part G):
    - IndexFlatIP: compares the query with ALL n vectors -> exact, O(n·d) per query.
    - IndexHNSWFlat: Hierarchical Navigable Small World graph. Vectors are nodes linked to
      near neighbours on several layers; search greedily walks from a coarse top layer down
      -> approximate, roughly O(log n) per query, may miss some true neighbours (recall < 1).
  With ~6k chunks exact search is already fast; we still measure both to justify the choice.
* Incremental: embeddings are cached per chunk_id in data/processed/emb_<model>.npz;
  new chunks are encoded and appended, old ones are never recomputed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class DenseRetriever:
    def __init__(self, model_name: str, cache_dir: str | Path, index_type: str = "flat", encoder=None):
        self.model_name, self.index_type = model_name, index_type
        self.cache = Path(cache_dir) / f"emb_{model_name.replace('/', '_')}.npz"
        self._encoder = encoder           # injectable for tests
        self.ids: list[str] = []
        self.vecs = None
        self.index = None

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.model_name, device="cpu")
            prefix = "passage: " if "e5" in self.model_name else ""
            qprefix = "query: " if "e5" in self.model_name else ""
            self._encoder = lambda texts, is_query=False: model.encode(
                [(qprefix if is_query else prefix) + t for t in texts], batch_size=64,
                normalize_embeddings=True, show_progress_bar=len(texts) > 200).astype("float32")
        return self._encoder

    def build(self, ids: list[str], texts: list[str]) -> None:
        cached = {}
        if self.cache.exists():
            z = np.load(self.cache, allow_pickle=False)
            cached = dict(zip(z["ids"].tolist(), z["vecs"]))
        missing = [(i, t) for i, t in zip(ids, texts) if i not in cached]
        if missing:
            new = self.encoder([t for _, t in missing])
            cached.update({i: v for (i, _), v in zip(missing, new)})
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.cache, ids=np.array(list(cached)), vecs=np.stack(list(cached.values())))
        self.ids = list(ids)
        self.vecs = np.stack([cached[i] for i in ids]).astype("float32")
        self._make_index()

    def _make_index(self) -> None:
        import faiss
        d = self.vecs.shape[1]
        if self.index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = 64
        else:
            self.index = faiss.IndexFlatIP(d)
        self.index.add(self.vecs)

    def search(self, query: str, k: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        q = self.encoder([query], is_query=True)
        # when filtering (e.g. by year) fetch more so k survive the filter
        fetch = min(len(self.ids), k * 20 if allowed is not None else k)
        scores, idx = self.index.search(q, fetch)
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            cid = self.ids[i]
            if allowed is None or cid in allowed:
                out.append((cid, float(s)))
            if len(out) == k:
                break
        return out
