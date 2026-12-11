"""
NLI wrapper used by contradiction detection (Part E) and verification (Part F).

Loads OUR fine-tuned model (models/nli-deberta-xsmall, from scripts/train_nli.py) if it exists,
otherwise the public reference model of the same size. Which one is used is reported in the
app and in the results, so the effect of fine-tuning can be compared (ablation).

predict(pairs) -> list of {"entailment": p, "neutral": p, "contradiction": p}
Labels are read by NAME from the model config, because label order differs between models.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FINETUNED = ROOT / "models" / "nli-finetuned"
REFERENCE = "cross-encoder/nli-deberta-v3-xsmall"


class NLIModel:
    def __init__(self, path: str | None = None, max_length: int = 256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.name = path or (str(FINETUNED) if FINETUNED.exists() else REFERENCE)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.name).eval()
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]
        self.max_length = max_length

    def predict(self, pairs: list[tuple[str, str]], batch: int = 16) -> list[dict]:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), batch):
                p, h = zip(*pairs[i:i + batch])
                enc = self.tok(list(p), list(h), truncation="only_first", max_length=self.max_length,
                               padding=True, return_tensors="pt")
                probs = self.model(**enc).logits.softmax(-1).tolist()
                out += [dict(zip(self.labels, row)) for row in probs]
        return out
