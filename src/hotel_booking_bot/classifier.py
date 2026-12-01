# src/hotel_booking_bot/classifier.py
# author: paul hinrichs

from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Protocol
from math import isfinite
from pathlib import Path
import json

from hotel_booking_bot.config import (
    CLASSIFIER_LABELS,
    DECISION_THRESHOLD,
    LABELS_FILENAME,
    MODEL_DIR,
)

_VALID_LABELS = frozenset(CLASSIFIER_LABELS)


@dataclass(frozen=True)
class ClassificationResult:
    
    labels: tuple[str, ...]
    scores: dict[str, float]

    def __post_init__(self) -> None:

        if not isinstance(self.labels, tuple):
            raise TypeError("labels must be a tuple.")

        if any(not isinstance(label, str) for label in self.labels):
            raise TypeError("Every selected label must be a string.")

        if len(self.labels) != len(set(self.labels)):
            raise ValueError("Selected labels must not contain duplicates.")

        unkown_labels = set(self.labels) - _VALID_LABELS

        if unkown_labels:
            raise ValueError(f"Unknown selected labels: {sorted(unkown_labels)}")

        if not isinstance(self.scores, dict):
            raise TypeError("scores must be a dictonary.")

        for label, score in self.scores.items():
            if not isinstance(label, str):
                raise TypeError("Every score key must be a string.")

            if label not in _VALID_LABELS:
                raise ValueError(f"Unknown score label: {label!r}")

            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError(f"Score for {label!r} must be a number.")

            if not isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"Score for {label!r} must be finite and between 0.0 and 1.0.")

        missing_scores = set(self.labels) - set(self.scores)

        if missing_scores:
            raise ValueError(f"Selected labels are missing scores: {sorted(missing_scores)}")

    def copy(self) -> ClassificationResult:

        return ClassificationResult(
            labels=self.labels,
            scores=dict(self.scores),
        )

class IntentClassifier(Protocol):

    def predict(self, text: str) -> ClassificationResult:
        ...

class UnregisteredMessageError(LookupError):
    """Raised when a message has no configured scripted prediction."""

class SetFitClassifier:
    """Multilabel intent classifier backed by a locally saved SetFit model."""

    def __init__(
            self,
            model_dir: Path = MODEL_DIR,
            threshold: float | None = None,
    ) -> None:
        model_dir = Path(model_dir)
        meta_path = model_dir / LABELS_FILENAME

        if not meta_path.is_file():
            raise FileNotFoundError(f"Label file not found: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if tuple(meta.get("labels", ())) != CLASSIFIER_LABELS:
            raise ValueError(
                "The saved model was trained with a different label order than" \
                "CLASSIFIER_LABELS."
            )

        self._threshold = float(
            meta.get("threshold", DECISION_THRESHOLD) if threshold is None else threshold
        )
        if not 0.0 < self._threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        from setfit import SetFitModel

        self._model = SetFitModel.from_pretrained(str(model_dir))

    @property
    def threshold(self) -> float:
        return self._threshold

    def predict(self, text: str) -> ClassificationResult:
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")
        if not text.strip():
            raise ValueError("Input must not be empty.")

        probabilities = self._model.predict_proba([text])
        if hasattr(probabilities, "cpu"):
            probabilities = probabilities.cpu().numpy()

        row = [float(p) for p in probabilities[0]]
        if len(row) != len(CLASSIFIER_LABELS):
            raise ValueError(f"Unexpected number of scores: {len(row)}")

        scores = {
            label: min(1.0, max(0.0, p))
            for label, p in zip(CLASSIFIER_LABELS, row)
        }
        selected = tuple(
            label for label in CLASSIFIER_LABELS if scores[label] >= self._threshold
        )
        return ClassificationResult(labels=selected, scores=scores)

class ScriptedClassifier:

    def __init__(
            self,
            predictions: Mapping[str, ClassificationResult]
    ) -> None:
        
        self._predictions: dict[str, ClassificationResult] = {}

        for text, result in predictions.items():
            if not isinstance(text, str):
                raise TypeError("Every scripted message must be a string.")
            if not isinstance(result, ClassificationResult):
                raise TypeError("Every scripted prediction must be a ClassficationResult.")

            self._predictions[text] = result.copy()

    def predict(self, text: str) -> ClassificationResult:

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        try:
            result = self._predictions[text]
        except KeyError:
            raise UnregisteredMessageError(
                "No scripted prediction is configures for this message"
            ) from None

        return result.copy()    

    def known_messages(self) -> tuple[str, ...]:
        return tuple(self._predictions)