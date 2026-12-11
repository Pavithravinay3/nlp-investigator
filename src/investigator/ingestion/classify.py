"""
Requirement A: automatic document classification.

Classes: annual_report (10-K), quarterly_report (10-Q), earnings_release (8-K ex. 99),
financial_facts (XBRL JSON), other.

Labels for training come for free from the SEC metadata (form type), but the classifier
only looks at the TEXT. That matters because documents uploaded by the examiner (a PDF,
a pasted article) have no form type — the classifier must decide from content alone.

Model: TF-IDF (word 1-2 grams, sublinear tf) + Logistic Regression.
* Why not a transformer? 43 documents is far too little to fine-tune; these classes differ
  in very explicit vocabulary ("annual report", "for the quarterly period ended",
  "press release", "outlook"), which TF-IDF captures well and fast. Logistic regression
  gives calibrated probabilities -> low confidence = "other".
* Training unit = the first ~1,500 words of each document (the cover page and intro are
  the most type-specific part), so a long 10-K doesn't dominate.
* Evaluation: leave-one-document-out cross-validation (report accuracy + confusion matrix).
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline

FORM_TO_CLASS = {"10-K": "annual_report", "10-Q": "quarterly_report", "8-K": "earnings_release",
                 "XBRL-companyfacts": "financial_facts"}
HEAD_WORDS = 1500


def head(text: str) -> str:
    return " ".join(text.split()[:HEAD_WORDS])


def label_of(metadata: dict) -> str | None:
    return FORM_TO_CLASS.get(metadata.get("form"))


class DocClassifier:
    def __init__(self, min_confidence: float = 0.5):
        self.min_confidence = min_confidence
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000,
                            stop_words="english"),
            LogisticRegression(max_iter=2000, C=5.0),
        )

    def fit(self, texts: list[str], labels: list[str]) -> "DocClassifier":
        self.model.fit([head(t) for t in texts], labels)
        return self

    def predict(self, text: str) -> tuple[str, float]:
        if text.lstrip().startswith(("{", "[")):          # structured data, no need for ML
            return "financial_facts", 1.0
        probs = self.model.predict_proba([head(text)])[0]
        i = int(np.argmax(probs))
        label = self.model.classes_[i]
        return (label if probs[i] >= self.min_confidence else "other"), float(probs[i])

    def evaluate(self, texts: list[str], labels: list[str]) -> dict:
        """Leave-one-document-out: every document is predicted by a model that never saw it."""
        preds = cross_val_predict(self.model, [head(t) for t in texts], labels, cv=LeaveOneOut())
        classes = sorted(set(labels))
        cm = {t: {p: 0 for p in classes} for t in classes}
        for t, p in zip(labels, preds):
            cm[t][p] += 1
        acc = float(np.mean([t == p for t, p in zip(labels, preds)]))
        return {"accuracy": acc, "n": len(labels), "confusion": cm}
