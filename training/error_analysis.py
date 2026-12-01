# training/error_analysis.py
# author: paul hinrichs

import numpy as np
from setfit import SetFitModel
from hotel_booking_bot.config import CLASSIFIER_LABELS, DATA_DIR, MODEL_DIR, DECISION_THRESHOLD
from train_setfit import load_jsonl, predict_probabilities

model = SetFitModel.from_pretrained(str(MODEL_DIR))
rows = load_jsonl(DATA_DIR / "eval.jsonl")
texts = [r["text"] for r in rows]
y_true = np.array([r["label"] for r in rows])
proba = predict_probabilities(model, texts)
pred = (proba >= DECISION_THRESHOLD).astype(int)

for text, true, p, pr in zip(texts, y_true, pred, proba):
    """
    This block prints all eval results for inspection. Only use when needed, fills the terminal quickly.

    result = [(l, round(float(s), 2)) for l, s in zip(CLASSIFIER_LABELS, pr) if s > 0.4]
    print(f"{text!r}\n   labels: {result}\n")
    """
    
    """
    This block prints only the errors and missed labels
    """
    if not np.array_equal(true, p):
        missed = [(l, round(float(s), 2)) for l, t, q, s in zip(CLASSIFIER_LABELS, true, p, pr) if t and not q]
        extra = [(l, round(float(s), 2)) for l, t, q, s in zip(CLASSIFIER_LABELS, true, p, pr) if q and not t]
        print(f"{text!r}\n   missed: {missed}\n   extra: {extra}")