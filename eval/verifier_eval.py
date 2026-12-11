"""
Requirement F: evaluate the VERIFIER on its own (independent of answer quality).

Labelled claim set, built by controlled perturbation of verified facts:
  supported   : the original reference sentence (from a verified evaluation query)
  unsupported : the same sentence with ONE deliberate error
                  - number   : an amount changed (+/- 15-40%)
                  - year     : the fiscal year shifted
                  - entity   : the company replaced by another company
                  - negation : "increased" <-> "decreased"
Every claim is checked against the SAME evidence text, so the only difference is the error.
Plus optional hand-written claims in eval/verifier_claims.jsonl ({"claim","evidence","label"}).

Reported: precision / recall / F1 for flagging UNSUPPORTED claims, overall and per error type,
for three verifier variants (component ablation):
  nli_only      - entailment threshold only
  rules_only    - number + year + entity checks only (no model)
  combined      - what the system uses (NLI + rule checks)
Usage: python eval/verifier_eval.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from common import load_queries  # noqa: E402

from investigator.ingestion.entities import TICKER_TO_NAME  # noqa: E402
from investigator.reasoning.verify import _best_sentences, _entities_ok, _numbers_ok, _years_ok  # noqa: E402

COMPANIES = ["NVIDIA", "AMD", "Intel", "Microsoft", "Apple"]
random.seed(7)


def perturb(sentence: str) -> list[tuple[str, str]]:
    out = []
    m = next((x for x in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?", sentence)
              if not re.fullmatch(r"20[0-4]\d", x.group(0))), None)       # first number that is not a year
    if m:
        v = float(m.group(0).replace(",", ""))
        nv = v * random.choice([0.6, 0.75, 1.25, 1.4])
        new = f"{nv:,.1f}" if "." in m.group(0) else f"{round(nv):,}"
        out.append(("number", sentence[:m.start()] + new + sentence[m.end():]))
    y = re.search(r"\b(20[0-4]\d)\b", sentence)
    if y:
        out.append(("year", sentence[:y.start()] + str(int(y.group(1)) - 2) + sentence[y.end():]))
    for c in COMPANIES:
        if re.search(rf"\b{c}\b", sentence):
            other = random.choice([x for x in COMPANIES if x != c])
            out.append(("entity", re.sub(rf"\b{c}\b", other, sentence)))
            break
    if re.search(r"\b(increased|decreased|grew|declined|rose|fell)\b", sentence, re.I):
        flip = {"increased": "decreased", "decreased": "increased", "grew": "declined", "declined": "grew",
                "rose": "fell", "fell": "rose"}
        out.append(("negation", re.sub(r"\b(increased|decreased|grew|declined|rose|fell)\b",
                                       lambda m_: flip[m_.group(1).lower()], sentence, count=1, flags=re.I)))
    return out


def build_set():
    items = []
    for q in load_queries():
        for ev in q.get("evidence", []):
            quote = ev.get("quote", "")
            if len(quote.split()) < 6:
                continue
            filer = TICKER_TO_NAME.get(Path(ev.get("local_path") or "x").name.split("_")[0], "")
            company = filer or next((c for c in COMPANIES if c.lower() in q["query"].lower()), "")
            claim = f"{company}: {quote}" if company and company.lower() not in quote.lower() else quote
            base = {"evidence": quote, "filer": filer}
            items.append({"claim": claim, "label": "supported", "type": "original", **base})
            for kind, bad in perturb(claim):
                items.append({"claim": bad, "label": "unsupported", "type": kind, **base})
    extra = ROOT / "eval" / "verifier_claims.jsonl"
    if extra.exists():
        for line in extra.open(encoding="utf-8"):
            if line.strip():
                items.append({**json.loads(line), "type": "handwritten"})
    return items


def prf(pairs):
    tp = sum(1 for g, p in pairs if g and p)
    fp = sum(1 for g, p in pairs if not g and p)
    fn = sum(1 for g, p in pairs if g and not p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "n": len(pairs)}


def main():
    from investigator.nlu.nli import NLIModel
    import yaml
    thr = yaml.safe_load((ROOT / "config.yaml").read_text())["nli"]["entail_threshold"]
    nli = NLIModel()
    items = build_set()
    print(f"{len(items)} labelled claims ({sum(i['label'] == 'unsupported' for i in items)} unsupported), NLI: {nli.name}")
    variants = defaultdict(list)
    per_type = defaultdict(lambda: defaultdict(list))
    for it in items:
        prem = _best_sentences(it["claim"], [it["evidence"]]) or [it["evidence"]]
        probs = nli.predict([(p, it["claim"]) for p in prem])
        ent = max(p.get("entailment", 0) for p in probs)
        nli_flag = ent < thr
        ev, filers = [it["evidence"]], {it.get("filer", "")} - {""}
        rule_flag = (not _numbers_ok(it["claim"], ev) or not _years_ok(it["claim"], ev)
                     or not _entities_ok(it["claim"], ev, filers))
        gold = it["label"] == "unsupported"
        for name, flag in (("nli_only", nli_flag), ("rules_only", rule_flag), ("combined", nli_flag or rule_flag)):
            variants[name].append((gold, flag))
            if it["type"] != "original":
                per_type[name][it["type"]].append((gold, flag))
        # false-alarm rate on correct claims is in precision (originals are the negatives)
    res = {"n_claims": len(items), "nli_model": nli.name, "threshold": thr}
    originals = [(g, f) for (g, f), it in zip(variants["combined"], items) if it["type"] == "original"]
    for name, pairs in variants.items():
        res[name] = prf(pairs)
        # per error type: recall (how many of this error type were caught)
        res[name]["recall_by_error_type"] = {t: prf(p)["recall"] for t, p in per_type[name].items()}
        print(name, res[name])
    res["combined"]["false_alarm_rate_on_correct_claims"] = round(
        sum(f for _, f in originals) / len(originals), 3) if originals else None
    (ROOT / "experiments").mkdir(exist_ok=True)
    (ROOT / "experiments" / "verifier_eval.json").write_text(json.dumps(res, indent=2))
    print("Saved experiments/verifier_eval.json")


if __name__ == "__main__":
    main()
