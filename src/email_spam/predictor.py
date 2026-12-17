"""Spam prediction component loading serialized TF-IDF and LinearSVC artifacts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib

from email_spam.preprocessing import preprocess_email

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.pkl"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "spam_classifier.pkl"


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output from the spam classifier."""

    label: Literal["ham", "spam"]
    is_spam: bool
    decision_score: float


def _load_artifact(path: Path, name: str) -> Any:
    """Load a serialized joblib artifact after verifying its file path exists."""
    if not path.is_file():
        raise FileNotFoundError(f"{name} artifact not found at: {path}")
    return joblib.load(path)


class SpamPredictor:
    """Loads saved TF-IDF vectorizer and LinearSVC model to classify emails."""

    def __init__(
        self,
        vectorizer_path: Path | str = DEFAULT_VECTORIZER_PATH,
        model_path: Path | str = DEFAULT_MODEL_PATH,
    ) -> None:
        self.vectorizer_path = Path(vectorizer_path)
        self.model_path = Path(model_path)

        self.vectorizer = _load_artifact(self.vectorizer_path, "Vectorizer")
        if not callable(getattr(self.vectorizer, "transform", None)):
            raise TypeError(
                f"Loaded vectorizer at {self.vectorizer_path} does not implement transform()."
            )

        self.model = _load_artifact(self.model_path, "Classifier model")
        if not callable(getattr(self.model, "predict", None)) or not callable(
            getattr(self.model, "decision_function", None)
        ):
            raise TypeError(
                f"Loaded model at {self.model_path} must implement predict() and decision_function()."
            )

    def predict(self, subject: str | None = "", body: str | None = "") -> PredictionResult:
        """Preprocess an email and return its predicted label and SVM decision score."""
        cleaned_text = preprocess_email(subject=subject, body=body)
        if not cleaned_text:
            raise ValueError(
                "Email content is empty after preprocessing; provide non-empty text."
            )

        features = self.vectorizer.transform([cleaned_text])
        raw_prediction = int(self.model.predict(features)[0])
        decision_score = float(self.model.decision_function(features)[0])

        is_spam = raw_prediction == 1
        label: Literal["ham", "spam"] = "spam" if is_spam else "ham"
        return PredictionResult(
            label=label,
            is_spam=is_spam,
            decision_score=decision_score,
        )
