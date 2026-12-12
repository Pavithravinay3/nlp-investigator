"""
The whole system in one class. Used by the Streamlit app and the evaluation scripts.

    inv = Investigator()
    result = inv.ask("Did NVIDIA or AMD grow revenue faster in fiscal 2025?")

Flow (Requirements B, D, E, F):
  1. decompose the question into sub-questions                       (D)
  2. retrieve evidence for EACH sub-question with the chosen strategy (B, D)
  3. merge + deduplicate evidence, remember which sub-question it serves
  4. detect conflicting evidence and classify it                     (E)
  4b. numeric questions: look up each company/year figure in the structured XBRL facts and COMPUTE
      the change / comparison (reasoning/numeric.py)                    (D)
  5. generate an answer with facts / inferences / missing / uncertainty + citations (E)
  6. verify every claim (NLI + rules + coverage)                     (F)
     -> unverified / off-topic claims are removed (faithfulness = share that survived)
     -> if NO sub-question is answered by a verified claim: retrieve twice the evidence, regenerate once
     -> if still nothing is answered: ABSTAIN
Every step is timed (Part G runtime measurements).

Switches for the ablation study: use_decomposition (sub-questions AND numeric multi-step reasoning),
use_verifier, strategy.
"""
from __future__ import annotations

import time
from pathlib import Path

import yaml

from .reasoning.contradictions import find_conflicts
from .reasoning.decompose import SubQuery, decompose
from .reasoning.generate import generate
from .reasoning.numeric import numeric_reasoning
from .reasoning.verify import verify
from .retrieval.engine import RetrievalEngine

ROOT = Path(__file__).resolve().parents[2]


class Investigator:
    def __init__(self, cfg: dict | None = None, encoder=None, nli="auto", llm="auto"):
        self.cfg = cfg or yaml.safe_load((ROOT / "config.yaml").read_text())
        self.engine = RetrievalEngine(ROOT / "data/processed/store.db", self.cfg, encoder=encoder)
        if nli == "auto":
            try:
                from .nlu.nli import NLIModel
                nli = NLIModel()
            except Exception as e:                      # noqa: BLE001
                print(f"[warn] NLI model not available ({e}); lexical fallback")
                nli = None
        self.nli = nli
        if llm == "auto":
            from .reasoning.llm import LLM
            g = self.cfg["generation"]
            llm = LLM(g["model"], g["temperature"])
            if not llm.available:
                print(f"[warn] Ollama model '{g['model']}' not available -> extractive answers")
        self.llm = llm

    def _retrieve(self, subs, strategy, k):
        merged, order = {}, []
        per_sub = max(3, k // max(1, len(subs)) + 1)
        multi_company = len({s.company for s in subs if s.company}) > 1
        for sq in subs:
            hits, plan = self.engine.search(sq.text, strategy, per_sub, sq.company if multi_company else None)
            for h in hits:
                if h["chunk_id"] not in merged:
                    merged[h["chunk_id"]] = {**h, "subqueries": []}
                    order.append(h["chunk_id"])
                merged[h["chunk_id"]]["subqueries"].append(sq.text)
        return [merged[c] for c in order], plan

    def ask(self, question: str, strategy: str = "auto", k: int | None = None,
            use_decomposition: bool = True, use_verifier: bool = True) -> dict:
        k = k or self.cfg["retrieval"]["top_k"]
        t, timings = time.time(), {}
        use_llm = getattr(self.llm, "available", False) and self.cfg["generation"].get("decompose_with_llm", False)
        subs = decompose(question, self.llm if use_llm else None) if use_decomposition else [SubQuery(question)]
        timings["decompose"] = time.time() - t

        t = time.time()
        evidence, plan = self._retrieve(subs, strategy, k)
        _, plan = self.engine.search(question, strategy, 1)        # router plan for the full question
        timings["retrieval"] = time.time() - t

        t = time.time()
        conflicts = find_conflicts(evidence, self.nli, self.cfg["nli"]["entail_threshold"])
        timings["contradictions"] = time.time() - t

        # (D) numeric multi-step reasoning: structured lookup per company/year + computed comparison
        num = numeric_reasoning(question, subs, self.engine.meta) if use_decomposition else None
        if num:
            have = {e["chunk_id"] for e in evidence}
            for cid in num["chunks"]:
                if cid not in have:
                    evidence.append({**self.engine.meta[cid], "chunk_id": cid, "score": None, "also_in": [],
                                     "subqueries": ["structured lookup (XBRL facts)"]})
            pos = {e["chunk_id"]: f"E{i}" for i, e in enumerate(evidence, 1)}
            for x in num["facts"] + num["inferences"]:
                x["sources"] = [pos[c] for c in x.pop("chunk_ids")]

        t = time.time()
        g = self.cfg["generation"]
        answer = generate(question, subs, evidence, self.llm, g["max_context_tokens"])
        if num:                                   # computed claims first, LLM claims after (duplicates dropped)
            for kind in ("facts", "inferences"):
                seen = {x["claim"] for x in num[kind]}
                answer[kind] = num[kind] + [x for x in answer[kind] if x["claim"] not in seen]
            answer["mode"] = answer.get("mode", "") + " + numeric reasoning"
        timings["generation"] = time.time() - t

        verification, retried, abstained = None, False, False
        if use_verifier:
            vcfg = self.cfg["verification"]
            t = time.time()
            verification = verify(answer, evidence, subs, self.nli, self.cfg["nli"]["entail_threshold"])
            answered = lambda v: any(c["covered"] for c in v["coverage"])          # noqa: E731
            if not answered(verification) and vcfg["max_extra_retrieval_rounds"] > 0:
                retried = True                     # nothing verified answers the question: twice the evidence, once
                evidence, _ = self._retrieve(subs, strategy, k * 2)
                answer = generate(question, subs, evidence, self.llm, g["max_context_tokens"])
                verification = verify(answer, evidence, subs, self.nli, self.cfg["nli"]["entail_threshold"])
            abstained = not answered(verification)
            if verification["supported_ratio"] < vcfg["min_supported_claim_ratio"]:
                answer["uncertainty"] = (answer.get("uncertainty") or "") + (
                    f" Only {verification['supported_ratio']:.0%} of the generated claims could be verified; "
                    "unverified claims were removed.")
            # only verified claims stay in facts / inferences
            keep = {(r["kind"], r["claim"]) for r in verification["claims"] if r["status"] == "supported"}
            answer["unverified"] = [r for r in verification["claims"] if r["status"] != "supported"]
            for kind in ("facts", "inferences"):
                answer[kind] = [x for x in answer[kind] if (kind, x["claim"]) in keep]
            for c in verification["coverage"]:
                if not c["covered"]:
                    answer["missing"].append(f"Not answered by verified evidence: {c['subquery']}")
            timings["verification"] = time.time() - t

        return {"question": question, "strategy": strategy, "subqueries": [s.__dict__ for s in subs],
                "plan": plan.__dict__ | {"years": sorted(plan.years)}, "evidence": evidence,
                "conflicts": conflicts, "answer": answer, "verification": verification,
                "retried": retried, "abstained": abstained,
                "timings": {k_: round(v, 3) for k_, v in timings.items()},
                "nli_model": getattr(self.nli, "name", None),
                "llm_model": getattr(self.llm, "model", None) if getattr(self.llm, "available", False) else None}
