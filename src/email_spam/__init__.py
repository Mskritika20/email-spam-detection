"""
Email Spam Detection Package.

Provides reusable components for email text
preprocessing and machine learning prediction.
"""

from email_spam.predictor import PredictionResult, SpamPredictor
from email_spam.preprocessing import clean_text, combine_subject_body, preprocess_email

__all__ = [
    "PredictionResult",
    "SpamPredictor",
    "clean_text",
    "combine_subject_body",
    "preprocess_email",
]
