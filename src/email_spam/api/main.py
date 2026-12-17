"""Minimal FastAPI application entry point for Email Spam Detection."""

from contextlib import asynccontextmanager
import os

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from email_spam.api.schemas import HealthResponse, PredictRequest, PredictResponse
from email_spam.predictor import SpamPredictor

DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def _get_cors_origins() -> list[str]:
    raw_origins = os.getenv("CORS_ORIGINS", "").strip()
    if not raw_origins:
        return DEFAULT_CORS_ORIGINS
    return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared SpamPredictor artifacts during application startup."""
    if getattr(app.state, "predictor", None) is None:
        app.state.predictor = SpamPredictor()
    yield


app = FastAPI(
    title="Email Spam Detection API",
    version="0.1.0",
    description="Minimal FastAPI backend for the Email Spam Detection ML project.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_predictor(request: Request) -> SpamPredictor:
    """Return the shared SpamPredictor instance, initializing lazily if needed."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        try:
            predictor = SpamPredictor()
        except (FileNotFoundError, TypeError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        request.app.state.predictor = predictor
    return predictor


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    """Return basic service health status."""
    return HealthResponse(status="ok", service="email-spam-detection-api")


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict_email(
    payload: PredictRequest,
    predictor: SpamPredictor = Depends(get_predictor),
) -> PredictResponse:
    """Classify an email into ham or spam using the loaded TF-IDF and SVM artifacts."""
    try:
        result = predictor.predict(subject=payload.subject, body=payload.body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return PredictResponse(
        label=result.label,
        is_spam=result.is_spam,
        decision_score=result.decision_score,
    )
