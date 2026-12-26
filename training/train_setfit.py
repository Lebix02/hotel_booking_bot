# training/train_setfit.py
# author: paul hinrichs

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import argparse

import numpy as np
import setfit
from datasets import Dataset
from setfit import SetFitModel, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from hotel_booking_bot.config import (
    CLASSIFIER_LABELS,
    DATA_DIR,
    DECISION_THRESHOLD,
    LABELS_FILENAME,
    MODEL_DIR,
    MODELS_DIR,
)

BASE_MODEL = "BAAI/bge-small-en-v1.5" 
SEED = 42
BATCH_SIZE = 16
NUM_EPOCHS = 1
TRAIN_FILE = DATA_DIR / "train.jsonl"
EVAL_FILE = DATA_DIR / "eval.jsonl"
SWEEP_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)

LABEL_INDEX = {label: i for i, label in enumerate(CLASSIFIER_LABELS)}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="e.g. setfit_v2")
    return p.parse_args()


def to_vector(labels: list[str]) -> list[int]:
    unknown = set(labels) - LABEL_INDEX.keys()
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")
    vector = [0] * len(CLASSIFIER_LABELS)
    for label in labels:
        vector[LABEL_INDEX[label]] = 1
    return vector

def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            if not line:
                continue
            try:
                record = json.loads(line)
                text = record["text"]
                labels = record["labels"]
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"{path.name}, line {line_no}: invalid record") from exc
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path.name}, line {line_no}: empty text")
            if not isinstance(labels, list) or len(labels) != len(set(labels)):
                raise ValueError(f"{path.name}, line {line_no}: invalid or duplicate labels")
            rows.append({"text": text.strip(), "label": to_vector(labels)})
    if not rows:
        raise ValueError(f"{path.name} contains no examples")
    return rows

def check_split_overalp(train_rows: list[dict], eval_rows: list[dict]) -> None:
    overlap = {r["text"].casefold() for r in train_rows} & {
        r["text"].casefold() for r in eval_rows
    }
    if overlap:
        raise ValueError(f"{len(overlap)} identical texts occur in train and eval")

def print_label_counts(name: str, rows: list[dict]) -> None:
    counts = Counter()
    for row in rows:
        for label, flag in zip(CLASSIFIER_LABELS, row["label"]):
            counts[label] += flag
    print(f"\n{name}: {len(rows)} examples")
    for label in CLASSIFIER_LABELS:
        print(f" {label:<40}{counts[label]:>4}")

def predict_probabilities(model: SetFitModel, texts: list[str]) -> np.ndarray:
    proba = model.predict_proba(texts)
    if hasattr(proba, "cpu"):
        proba = proba.cpu().numpy()
    proba = np.asarray(proba, dtype=float)
    if proba.shape != (len(texts), len(CLASSIFIER_LABELS)):
        raise ValueError(f"Unexpected probability shape: {proba.shape}")
    return proba

def evaluate(model: SetFitModel, rows: list[dict]) -> dict:
    texts = [r["text"] for r in rows]
    y_true = np.array([r["label"] for r in rows])
    proba = predict_probabilities(model, texts)

    report: dict = {"n_examples": len(rows), "thresholds": {}}
    for threshold in SWEEP_THRESHOLDS:
        y_pred= (proba >= threshold).astype(int)
        report["thresholds"][str(threshold)] = {
            "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "exact_match": float(accuracy_score(y_true, y_pred)),
        }

    y_pred = (proba >= DECISION_THRESHOLD).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    report["per_label_at_decision_threshold"] = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(CLASSIFIER_LABELS)
    }
    return report

def main() -> None:
    args = parse_args()
    model_dir = MODELS_DIR / args.name
    if model_dir.exists() and any(model_dir.iterdir()):
        raise SystemExit(f"{model_dir} already exists! Choose a new name!")
    

    train_rows = load_jsonl(TRAIN_FILE)
    eval_rows = load_jsonl(EVAL_FILE)
    check_split_overalp(train_rows, eval_rows)
    print_label_counts("Train", train_rows)
    print_label_counts("Eval", eval_rows)

    
    train_dataset = Dataset.from_list(train_rows)

    model = SetFitModel.from_pretrained(
        BASE_MODEL,
        multi_target_strategy="one-vs-rest",
    )
    args = TrainingArguments(
        batch_size=BATCH_SIZE,
        num_epochs=NUM_EPOCHS,
        seed=SEED,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_dataset)
    trainer.train()

    report = evaluate(model, eval_rows)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MODEL_DIR))

    (model_dir / LABELS_FILENAME).write_text(
        json.dumps(
            {
                "labels": list(CLASSIFIER_LABELS),
                "base_model": BASE_MODEL,
                "setfit_version": setfit.__version__,
                "seed": SEED,
                "batch_size": BATCH_SIZE,
                "num_epochs": NUM_EPOCHS,
                "threshold": DECISION_THRESHOLD,
                "train_file": TRAIN_FILE.name,
                "eval_file": EVAL_FILE.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (model_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nThreshold sweep:")
    for threshold, metrics in report["thresholds"].items():
        print(f"  {threshold}: {metrics}")
    print(f"\nSaved model to {model_dir}")
    
    
if __name__ == "__main__":
    main()