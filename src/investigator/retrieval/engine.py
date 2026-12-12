"""
Requirement B: one entry point for all retrieval strategies.

    eng = RetrievalEngine.from_store(cfg)
    hits, plan = eng.search("Who does NVIDIA name as competitors?", strategy="auto", k=10)

Strategies: bm25 | dense | graph | temporal | hybrid | auto (router)

Fusion = weighted Reciprocal Rank Fusion (Cormack et al., 2009):
    RRF(d) = Σ_r  w_r / (k + rank_r(d))          (k = 60)
Why RRF and not adding raw scores: BM25 scores (0..30) and cosine similarities (0..1) are on
incomparable scales; RRF only uses RANKS, so no score calibration is needed.

Near-duplicate collapse: if a hit is a near-duplicate of a chunk already in the results
(e.g. the same risk paragraph in three 10-Qs) it is dropped and recorded as "also_in".
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path

from .bm25 import BM25
from .dense import DenseRetriever
from ..ingestion.entities import TICKER_TO_NAME
from .router import Plan, route

STRATEGIES = ["auto", "bm25", "dense", "hybrid", "graph", "temporal"]


def _and(a: set | None, b: set | None) -> set | None:
    if a is None:
        return b
    return a if b is None else a & b


def year_of(date: str | None) -> int | None:
    return int(date[:4]) if date and date[:4].isdigit() else None


class RetrievalEngine:
    def __init__(self, db_path: str | Path, cfg: dict, encoder=None):
        self.cfg = cfg
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        rows = self.db.execute(
            "SELECT c.chunk_id, c.text, c.section, c.ticker, c.form, c.report_date, c.dup_status, c.dup_of, "
            "d.source_path, d.url, d.doc_type FROM chunks c JOIN documents d ON c.doc_id = d.doc_id "
            "WHERE c.dup_status != 'exact' ORDER BY c.doc_id, c.position").fetchall()
        self.meta = {r["chunk_id"]: dict(r) for r in rows}
        ids = list(self.meta)
        r = cfg["retrieval"]
        self.bm25 = BM25(r["bm25_k1"], r["bm25_b"])
        self.bm25.add_many((i, self.meta[i]["text"]) for i in ids)
        self.dense = DenseRetriever(r["embedding_model"], Path(db_path).parent, r["faiss_index"], encoder)
        self.dense.build(ids, [self.meta[i]["text"] for i in ids])
        self.rrf_k = r["rrf_k"]

    # ---------- individual retrievers ----------
    def _bm25(self, q, k, allowed=None):
        hits = self.bm25.search(q, k * 20 if allowed else k)
        return [h for h in hits if allowed is None or h[0] in allowed][:k]

    def _dense(self, q, k, allowed=None):
        return self.dense.search(q, k, allowed)

    def _graph(self, plan: Plan, k, allowed=None):
        """Chunks whose extracted relations connect the query's companies (and relation type)."""
        if not plan.entities:
            return []
        marks = ",".join("?" * len(plan.entities))
        sql = f"SELECT chunk_id, relation FROM relations WHERE subject IN ({marks}) OR object IN ({marks})"
        score = defaultdict(float)
        for row in self.db.execute(sql, plan.entities * 2):
            cid = row["chunk_id"]
            if cid not in self.meta or (allowed and cid not in allowed):
                continue
            score[cid] += 2.0 if row["relation"] in plan.relations else 0.5
        return sorted(score.items(), key=lambda x: -x[1])[:k]

    def _allowed_by_time(self, plan: Plan):
        if not plan.years:
            return None
        # undated documents (XBRL facts, uploads) are kept: their text carries its own periods
        return {cid for cid, m in self.meta.items()
                if m["report_date"] is None or year_of(m["report_date"]) in plan.years}

    # ---------- fusion ----------
    def _rrf(self, ranked_lists: dict, weights: dict, k: int):
        fused = defaultdict(float)
        for name, hits in ranked_lists.items():
            w = weights.get(name, 1.0)
            for rank, (cid, _) in enumerate(hits, 1):
                fused[cid] += w / (self.rrf_k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def _recency_boost(self, hits):
        years = [year_of(self.meta[c]["report_date"]) or 0 for c, _ in hits]
        top = max(years, default=0)
        return sorted(hits, key=lambda h: -(h[1] * (1.25 if (year_of(self.meta[h[0]]["report_date"]) or 0) >= top - 1 else 1.0)))

    def _collapse(self, hits, k):
        out, seen = [], {}
        for cid, s in hits:
            m = self.meta[cid]
            root = m["dup_of"] if m["dup_status"] == "near" else cid
            if root in seen or cid in seen:
                out[seen.get(root, seen.get(cid))]["also_in"].append(cid)
                continue
            seen[root] = seen[cid] = len(out)
            out.append({**m, "chunk_id": cid, "score": round(float(s), 4), "also_in": []})
            if len(out) == k:
                break
        return out

    # ---------- public ----------
    def _allowed_by_company(self, company: str | None):
        tick = {v: t for t, v in TICKER_TO_NAME.items()}.get(company or "")
        if not tick:
            return None
        return {cid for cid, m in self.meta.items() if m["ticker"] == tick}

    def search(self, query: str, strategy: str = "auto", k: int | None = None, company: str | None = None):
        """company: restrict to one filer's documents (used by decomposed comparison sub-questions)."""
        k = k or self.cfg["retrieval"]["top_k"]
        plan = route(query)
        pool = k * 3
        only = self._allowed_by_company(company)
        if strategy == "bm25":
            hits = self._bm25(query, pool, only)
        elif strategy == "dense":
            hits = self._dense(query, pool, only)
        elif strategy == "graph":
            hits = self._graph(plan, pool, only)
        elif strategy == "temporal":
            allowed = _and(self._allowed_by_time(plan), only)
            lists = {"bm25": self._bm25(query, pool, allowed), "dense": self._dense(query, pool, allowed)}
            hits = self._rrf(lists, {}, pool)
        elif strategy == "hybrid":
            hits = self._rrf({"bm25": self._bm25(query, pool, only), "dense": self._dense(query, pool, only)}, {}, pool)
        else:  # auto
            filers = [c for c in plan.entities if c in TICKER_TO_NAME.values()]
            if only is None and len(filers) == 1 and len(plan.entities) == 1:
                # exactly one of the five filers is named -> its own filings answer the question
                only = self._allowed_by_company(filers[0])
                plan.reasons.append(f"one company named ({filers[0]}) -> only its filings are searched")
            allowed = self._allowed_by_time(plan)
            if allowed is not None and not allowed:
                plan.reasons.append(f"no documents for {sorted(plan.years)} -> time filter dropped (possible missing info)")
                allowed = None
            allowed = _and(allowed, only)
            lists = {"bm25": self._bm25(query, pool, allowed), "dense": self._dense(query, pool, allowed)}
            if plan.weights.get("graph", 0) > 0:
                lists["graph"] = self._graph(plan, pool, allowed)
            hits = self._rrf(lists, plan.weights, pool)
            if plan.prefer_recent:
                hits = self._recency_boost(hits)
        return self._collapse(hits, k), plan
