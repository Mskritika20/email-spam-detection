"""Focused tests for SpamPredictor artifact loading and prediction."""

import joblib
import pytest

from email_spam.predictor import (
    DEFAULT_MODEL_PATH,
    DEFAULT_VECTORIZER_PATH,
    PredictionResult,
    SpamPredictor,
)
from email_spam.preprocessing import preprocess_email


def test_predictor_loads_saved_artifacts_successfully():
    predictor = SpamPredictor()
    assert predictor.vectorizer_path == DEFAULT_VECTORIZER_PATH
    assert predictor.model_path == DEFAULT_MODEL_PATH
    assert hasattr(predictor.vectorizer, "transform")
    assert hasattr(predictor.model, "predict")
    assert hasattr(predictor.model, "decision_function")


def test_predictor_raises_file_not_found_for_missing_artifacts(tmp_path):
    missing_vec = tmp_path / "missing_vectorizer.pkl"
    with pytest.raises(FileNotFoundError, match="Vectorizer"):
        SpamPredictor(vectorizer_path=missing_vec, model_path=DEFAULT_MODEL_PATH)

    missing_model = tmp_path / "missing_model.pkl"
    with pytest.raises(FileNotFoundError, match="Classifier model"):
        SpamPredictor(vectorizer_path=DEFAULT_VECTORIZER_PATH, model_path=missing_model)


def test_predictor_raises_type_error_for_invalid_artifacts(tmp_path):
    invalid_artifact = tmp_path / "invalid.pkl"
    joblib.dump({"not": "an estimator"}, invalid_artifact)

    with pytest.raises(TypeError, match="transform"):
        SpamPredictor(vectorizer_path=invalid_artifact, model_path=DEFAULT_MODEL_PATH)

    with pytest.raises(TypeError, match="predict"):
        SpamPredictor(vectorizer_path=DEFAULT_VECTORIZER_PATH, model_path=invalid_artifact)


def test_predictor_classifies_notebook_spam_sample_with_decision_score():
    predictor = SpamPredictor()
    subject = ""
    body = (
        "Congratulations! You have won a free iPhone. "
        "Click here to claim your exclusive prize now!"
    )

    result = predictor.predict(subject=subject, body=body)
    assert isinstance(result, PredictionResult)
    assert result.label == "spam"
    assert result.is_spam is True
    assert isinstance(result.decision_score, float)
    assert result.decision_score > 0

    cleaned = preprocess_email(subject=subject, body=body)
    expected_score = float(
        predictor.model.decision_function(predictor.vectorizer.transform([cleaned]))[0]
    )
    assert result.decision_score == pytest.approx(expected_score)


def test_predictor_classifies_notebook_ham_sample_with_decision_score():
    predictor = SpamPredictor()
    subject = ""
    body = (
        "Hi Kritika,\n\n"
        "The meeting has been scheduled for tomorrow at 10 AM.\n"
        "Please review the project report before attending.\n\n"
        "Regards,\nTeam"
    )

    result = predictor.predict(subject=subject, body=body)
    assert result.label == "ham"
    assert result.is_spam is False
    assert isinstance(result.decision_score, float)
    assert result.decision_score < 0

    cleaned = preprocess_email(subject=subject, body=body)
    expected_score = float(
        predictor.model.decision_function(predictor.vectorizer.transform([cleaned]))[0]
    )
    assert result.decision_score == pytest.approx(expected_score)


@pytest.mark.parametrize(
    ("subject", "body"),
    [
        ("", ""),
        ("   ", "\n\t  "),
        (None, None),
        ("<p><br></p>", "https://example.com www.test.org"),
    ],
)
def test_predictor_rejects_empty_post_cleaning_inputs(subject, body):
    predictor = SpamPredictor()
    with pytest.raises(ValueError, match="empty after preprocessing"):
        predictor.predict(subject=subject, body=body)
