"""
Part C: fine-tune a task-specific transformer for Natural Language Inference (NLI)
and compare it with baselines.

Why NLI is the component worth training:
  The SAME model is reused in three places, so one training run powers three requirements:
    * Part C  -> NLI / contradiction detection as a transformer task
    * Part E  -> "do these two statements contradict each other?"
    * Part F  -> "is this generated claim entailed by the evidence?" (verification)

Model: distilroberta-base (82M parameters, 6 layers distilled from RoBERTa-base).
  * Cross-encoder: premise and hypothesis are read TOGETHER ("<s> premise </s></s> hypothesis </s>"),
    so self-attention can compare words across both sentences -> much better than comparing two
    separate embeddings for entailment.
  * Distilled = half the layers of RoBERTa-base, ~2x faster, keeps ~95% of its accuracy:
    small enough for CPU inference in the app, strong enough for NLI.
  * Trained on a Colab T4 GPU (training on the laptop CPU was measured as far too slow);
    inference runs on the laptop CPU. (DeBERTa-v3-xsmall was tried first but its tokenizer
    fails with the current transformers release.)
Data: MNLI (GLUE), a subset for time. Labels: 0 entailment, 1 neutral, 2 contradiction.
Test set = MNLI validation_matched sample: never used for training or tuning.

Baselines on the same test set:
  1. majority class
  2. TF-IDF + logistic regression (no transformer)
  3. reference: the SAME architecture fully trained by others on all of SNLI + MNLI (~940k pairs)
     (cross-encoder/nli-distilroberta-base) -> shows how close our 20k-example budget training gets.

Usage:
  python scripts/train_nli.py                       # 20k examples, 1 epoch (~5 min on a Colab T4 GPU)
  python scripts/train_nli.py --n-train 6000        # quick run
Results -> experiments/nli_results.json, model -> models/nli-finetuned
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["entailment", "neutral", "contradiction"]


def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "contradiction_f1": round(float(f1_score(y_true, y_pred, labels=[2], average="macro")), 4)}


def tfidf_baseline(train, test) -> dict:
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vp = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    vh = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = hstack([vp.fit_transform(train["premise"]), vh.fit_transform(train["hypothesis"])])
    Xt = hstack([vp.transform(test["premise"]), vh.transform(test["hypothesis"])])
    clf = LogisticRegression(max_iter=2000).fit(X, train["label"])
    return metrics(test["label"], clf.predict(Xt))


def predict(model, tok, test, batch=32, max_len=128) -> list[int]:
    import torch
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(test["premise"]), batch):
            enc = tok(test["premise"][i:i + batch], test["hypothesis"][i:i + batch],
                      truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(model.device)
            preds += model(**enc).logits.argmax(-1).tolist()
    return preds


def reference_model(test, name="cross-encoder/nli-distilroberta-base") -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    if torch.cuda.is_available():
        model = model.cuda()
    # map that model's own label order to ours by NAME (orders differ between models!)
    id2label = {i: l.lower() for i, l in model.config.id2label.items()}
    raw = predict(model, tok, test)
    return metrics(test["label"], [LABELS.index(id2label[p]) for p in raw])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128, help="shorter = faster; MNLI pairs are mostly < 80 tokens")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = all cores)")
    ap.add_argument("--skip-reference", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="score the already saved model, no training")
    ap.add_argument("--train-seconds", type=float, default=None, help="with --eval-only: training time from the log")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments)
    torch.manual_seed(42)
    import os
    torch.set_num_threads(args.threads or os.cpu_count() or 4)
    print(f"torch threads: {torch.get_num_threads()}")

    ds = load_dataset("nyu-mll/glue", "mnli")
    train = ds["train"].shuffle(seed=42).select(range(args.n_train))
    test = ds["validation_matched"].shuffle(seed=42).select(range(args.n_test))
    # plain Python lists (newer `datasets` versions return lazy Column objects)
    train_d = {c: list(train[c]) for c in ("premise", "hypothesis", "label")}
    test_d = {c: list(test[c]) for c in ("premise", "hypothesis", "label")}
    results = {"config": vars(args), "test_set": f"MNLI validation_matched, {args.n_test} random examples (seed 42)"}

    # ---- baselines ----
    majority = int(np.bincount(train_d["label"]).argmax())
    results["baseline_majority"] = metrics(test_d["label"], [majority] * len(test_d["label"]))
    t = time.time()
    results["baseline_tfidf_logreg"] = tfidf_baseline(train_d, test_d)
    results["baseline_tfidf_logreg"]["train_seconds"] = round(time.time() - t, 1)
    print("Baselines:", results["baseline_majority"], results["baseline_tfidf_logreg"])

    # ---- fine-tuning ----
    out_dir = ROOT / "models" / "nli-finetuned"
    if args.eval_only:
        tok = AutoTokenizer.from_pretrained(out_dir)
        model = AutoModelForSequenceClassification.from_pretrained(out_dir)
        if torch.cuda.is_available():
            model = model.cuda()
        train_s = args.train_seconds
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
        enc = train.map(lambda b: tok(b["premise"], b["hypothesis"], truncation=True, max_length=args.max_len),
                        batched=True, remove_columns=["premise", "hypothesis", "idx"])
        targs = TrainingArguments(
            output_dir=str(ROOT / "models" / "_ckpt"), per_device_train_batch_size=args.batch,
            learning_rate=args.lr, num_train_epochs=args.epochs, weight_decay=0.01,
            warmup_steps=int(0.1 * len(enc) / args.batch * args.epochs),  # 10% warm-up
            logging_steps=50, save_strategy="no", report_to="none", seed=42,
            fp16=torch.cuda.is_available())                 # mixed precision on GPU: ~2x faster
        trainer = Trainer(model=model, args=targs, train_dataset=enc, data_collator=DataCollatorWithPadding(tok))
        t = time.time()
        trainer.train()
        train_s = time.time() - t
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)

    t = time.time()
    preds = predict(model, tok, test_d)
    results["finetuned"] = {**metrics(test_d["label"], preds), "train_seconds": round(train_s, 1) if train_s else None,
                            "device": "cuda" if torch.cuda.is_available() else "cpu",
                            "test_ms_per_example": round((time.time() - t) * 1000 / len(preds), 2),
                            "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
    print("Fine-tuned:", results["finetuned"])

    if not args.skip_reference:
        results["reference_public_nli_model"] = reference_model(test_d)
        print("Reference:", results["reference_public_nli_model"])

    out = ROOT / "experiments" / "nli_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved {out} and model to {out_dir}")


if __name__ == "__main__":
    main()
