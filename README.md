# Email Spam Detection System

A Machine Learning-based email classification system using Natural Language Processing (NLP), TF-IDF feature extraction, supervised learning algorithms (`LinearSVC`), and a FastAPI inference backend.

The project explores how machine learning can identify unwanted emails by analysing textual patterns in email subjects and bodies. It includes data preprocessing, feature engineering, model development, comparative evaluation, model serialization, and a REST API for real-time predictions.

> **Project status:** Baseline machine learning system and FastAPI inference backend implemented. Frontend and deployment integration are planned.

---

## 1. Project Overview

Email communication remains vulnerable to unwanted and deceptive messages. Manually identifying spam can be inefficient, making automated text classification a useful approach.

This project develops a binary email classification system that categorises incoming emails into:

- **Ham:** Legitimate emails.
- **Spam:** Unwanted or suspicious emails.

The system uses email subject and body text as input and applies NLP techniques to convert textual information into numerical features that machine learning algorithms can process.

The current implementation establishes a baseline for email classification. It does not yet provide dedicated phishing detection or a three-class classification system.

To serve predictions without retraining, the serialized TF-IDF vectorizer (`models/tfidf_vectorizer.pkl`) and Linear SVM classifier (`models/spam_classifier.pkl`) are exposed through a FastAPI backend (`email_spam.api.main`) backed by `SpamPredictor` and training-identical text preprocessing.

## 2. Objectives

- Develop an end-to-end machine learning workflow for email classification.
- Apply NLP techniques to process unstructured email text.
- Extract meaningful textual features using TF-IDF.
- Implement and compare multiple supervised learning algorithms.
- Evaluate model performance using classification metrics.
- Serialize the trained model and vectorizer for reuse.
- Establish a foundation for future API and application development.
- Serve real-time email spam classifications through a validated FastAPI REST API.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and evaluation |
| TF-IDF | Text feature extraction |
| Regular Expressions | Text cleaning |
| Matplotlib | Data visualization |
| Joblib | Model serialization |
| Google Colab | Development environment |
| Git & GitHub | Version control and project hosting |
| FastAPI | REST API framework and OpenAPI/Swagger UI generation |
| Uvicorn | ASGI server for running the FastAPI application |
| Pydantic | Request and response schema validation |
| Pytest & HTTPX | Automated unit and API endpoint testing |

## 4. System Architecture

The project follows two primary workflows.

### Model Development Workflow

1. **Data Exploration & Cleaning:** Inspect email records, handle missing values, and remove conflicting or duplicate cleaned email entries.
2. **Text Combination & Cleaning:** Combine email `subject` and `body` with a single space, convert to lowercase, strip HTML tags and URLs, and normalize whitespace.
3. **Feature Extraction:** Fit a `TfidfVectorizer` (`max_features=10000`, `ngram_range=(1, 2)`) on the training split.
4. **Model Training & Serialization:** Train and compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM (`LinearSVC`), then serialize the TF-IDF vectorizer and `LinearSVC` model using `joblib` into `models/`.

### Prediction & FastAPI Workflow

1. **API Request (`POST /predict`):** Receive JSON containing `subject` and/or `body`, validated by Pydantic (`PredictRequest`).
2. **Artifact Reuse (`SpamPredictor`):** Load `models/tfidf_vectorizer.pkl` and `models/spam_classifier.pkl` once at FastAPI startup via application `lifespan`.
3. **Training-Identical Preprocessing:** Apply `combine_subject_body` and `clean_text` (`src/email_spam/preprocessing.py`) so inference inputs match the training notebook pipeline.
4. **Feature Transformation & Classification:** Transform cleaned text with the fitted TF-IDF vectorizer and generate `label` (`"ham"` or `"spam"`), `is_spam`, and raw SVM `decision_score` via `LinearSVC.predict()` and `LinearSVC.decision_function()`.
5. **API Response:** Return structured JSON (`PredictResponse`).

## 5. FastAPI Backend Key Features

- **Startup Artifact Loading:** Loads `models/tfidf_vectorizer.pkl` and `models/spam_classifier.pkl` once during FastAPI `lifespan` via `SpamPredictor` (with lazy fallback in `get_predictor`), without retraining or modifying model files.
- **Training-Exact Preprocessing:** Reproduces the notebook's `subject` + `body` concatenation and regex cleaning rules in `src/email_spam/preprocessing.py`.
- **Schema Validation:** Uses Pydantic v2 models (`HealthResponse`, `PredictRequest`, `PredictResponse`) to enforce valid input types and ensure at least one of `subject` or `body` contains non-whitespace text.
- **Decision Score Output:** Returns `label` (`"ham"` or `"spam"`), `is_spam` (`bool`), and `decision_score` (`float`, the signed distance from the LinearSVC separating hyperplane rather than a calibrated probability).
- **Graceful Input Error Handling:** Returns HTTP `422 Unprocessable Entity` for missing, empty, whitespace-only, invalid-type payloads, or inputs that become empty after stripping HTML tags and URLs.
- **Configurable CORS:** Supports comma-separated origins via the `CORS_ORIGINS` environment variable (defaults to local ports `3000` and `5173`).
- **Interactive API Docs:** Automatically exposes Swagger UI at `/docs` and OpenAPI 3.1 schema at `/openapi.json`.

## 6. Installation and Local Setup

### Prerequisites
- Python 3.11 (or compatible Python 3.10+ environment)
- Git

### Setup Steps

1. Clone the repository and navigate into the project directory:
   ```bash
   git clone <repository-url>
   cd email-spam-detection
   ```

2. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 7. Running the FastAPI Server

Set `PYTHONPATH=src` so the `email_spam` package resolves, then start Uvicorn from the repository root:

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn email_spam.api.main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux:**
```bash
PYTHONPATH=src .venv/bin/python -m uvicorn email_spam.api.main:app --host 127.0.0.1 --port 8000
```

Once running, the interactive documentation is available at:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

## 8. Available API Endpoints

### `GET /health`

Returns basic service health status.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "service": "email-spam-detection-api"
}
```

### `POST /predict`

Classifies an email into `ham` or `spam` using the loaded TF-IDF vectorizer and `LinearSVC` model. At least one of `subject` or `body` must contain non-whitespace text (and remain non-empty after HTML/URL removal).

**Request Body (`PredictRequest`):**
- `subject` (`string | null`, optional, default `""`): Email subject line.
- `body` (`string | null`, optional, default `""`): Email body content.

**Example Request (Spam):**
```json
{
  "subject": "Prize Winner",
  "body": "Congratulations! You have won a free iPhone. Click here to claim your exclusive prize now!"
}
```

**Example Response (`200 OK` — Spam):**
```json
{
  "label": "spam",
  "is_spam": true,
  "decision_score": 1.3924184146395313
}
```

**Example Request (Ham):**
```json
{
  "subject": "Meeting Tomorrow",
  "body": "Hi Kritika, The meeting has been scheduled for tomorrow at 10 AM. Please review the project report before attending. Regards, Team"
}
```

**Example Response (`200 OK` — Ham):**
```json
{
  "label": "ham",
  "is_spam": false,
  "decision_score": -3.1183128939762144
}
```

**Validation Errors (`422 Unprocessable Entity`):**
Returned when both `subject` and `body` are missing, empty, whitespace-only, have invalid field types, or contain only HTML tags/URLs that leave empty text after cleaning.

## 9. Documentation

Detailed technical documentation is stored in the `docs/` directory:

- [Documentation Index](docs/README.md)
- [Overall System Architecture](docs/Overall%20System%20Architecture..docx) — Complete ML workflow, prediction pipeline, and planned/implemented FastAPI integration overview
- [NLP Architecture](docs/NLP%20Architecture.docx) — Text cleaning, tokenization, n-grams, and TF-IDF feature extraction
- [Algorithm Implementation and Selection](docs/Algorithm%20Implementation%20and%20Selection.docx) — Model comparison and evaluation
- [Mathematical Foundations](docs/Mathematical%20Foundations.docx) — Mathematical formulation of TF-IDF, Naive Bayes, Logistic Regression, and Linear SVM
- [Model Retraining and Reproducibility](docs/Model%20Retraining%20and%20Reproducibility.docx) — Steps to retrain, evaluate, and serialize the artifacts
