"""Pydantic request and response schemas for the Email Spam Detection API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HealthResponse(BaseModel):
    """Schema returned by the health check endpoint."""

    status: str
    service: str


class PredictRequest(BaseModel):
    """Validated email payload submitted for spam classification."""

    subject: str | None = Field(default="", description="Email subject line.")
    body: str | None = Field(default="", description="Email body content.")

    @model_validator(mode="after")
    def validate_non_empty_input(self) -> "PredictRequest":
        """Ensure at least one of subject or body contains non-whitespace text."""
        has_subject = bool(self.subject and self.subject.strip())
        has_body = bool(self.body and self.body.strip())
        if not has_subject and not has_body:
            raise ValueError(
                "At least one of 'subject' or 'body' must contain non-whitespace text."
            )
        return self


class PredictResponse(BaseModel):
    """Prediction response containing label, boolean flag, and SVM decision score."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "label": "spam",
                    "is_spam": True,
                    "decision_score": 1.3924,
                }
            ]
        }
    )

    label: Literal["ham", "spam"] = Field(examples=["spam"])
    is_spam: bool = Field(examples=[True])
    decision_score: float = Field(examples=[1.3924])
