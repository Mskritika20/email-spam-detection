"""Focused API tests for GET /health and POST /predict."""

from fastapi.testclient import TestClient
import pytest

from email_spam.api.main import app


def test_health_endpoint_returns_ok():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "email-spam-detection-api"}


def test_predict_endpoint_classifies_spam_email():
    payload = {
        "subject": "Prize Winner",
        "body": "Congratulations! You have won a free iPhone. Click here to claim your exclusive prize now!",
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "spam"
    assert data["is_spam"] is True
    assert isinstance(data["decision_score"], float)
    assert data["decision_score"] > 0


def test_predict_endpoint_classifies_ham_email():
    payload = {
        "subject": "Meeting Tomorrow",
        "body": (
            "Hi Kritika, The meeting has been scheduled for tomorrow at 10 AM. "
            "Please review the project report before attending. Regards, Team"
        ),
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "ham"
    assert data["is_spam"] is False
    assert isinstance(data["decision_score"], float)
    assert data["decision_score"] < 0


@pytest.mark.parametrize(
    ("payload", "expected_label", "expected_is_spam"),
    [
        (
            {
                "body": "Congratulations! You have won a free iPhone. Click here to claim your exclusive prize now!"
            },
            "spam",
            True,
        ),
        (
            {"subject": "URGENT: Claim your FREE cash prize now!"},
            "spam",
            True,
        ),
        (
            {"subject": "Quarterly project sync tomorrow at 10 AM"},
            "ham",
            False,
        ),
    ],
)
def test_predict_endpoint_supports_subject_only_or_body_only(
    payload, expected_label, expected_is_spam
):
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["label"] == expected_label
    assert data["is_spam"] is expected_is_spam
    assert isinstance(data["decision_score"], float)


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {},
        {"subject": "", "body": ""},
        {"subject": "   ", "body": "\n\t"},
        {"subject": None, "body": None},
        {"subject": 123, "body": "Valid body"},
        {"subject": "Valid subject", "body": ["invalid", "list"]},
        {"subject": "<div></div>", "body": "https://example.com www.example.org"},
    ],
)
def test_predict_endpoint_rejects_missing_or_invalid_inputs(invalid_payload):
    with TestClient(app) as client:
        response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_openapi_predict_response_example_is_consistent():
    with TestClient(app) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    spec = response.json()
    predict_schema = spec["components"]["schemas"]["PredictResponse"]

    model_example = predict_schema["examples"][0]
    assert (model_example["label"] == "spam") is model_example["is_spam"]
    if model_example["is_spam"]:
        assert model_example["decision_score"] > 0
    else:
        assert model_example["decision_score"] < 0

    props = predict_schema["properties"]
    prop_label = props["label"]["examples"][0]
    prop_is_spam = props["is_spam"]["examples"][0]
    prop_score = props["decision_score"]["examples"][0]
    assert (prop_label == "spam") is prop_is_spam
    if prop_is_spam:
        assert prop_score > 0
    else:
        assert prop_score < 0
