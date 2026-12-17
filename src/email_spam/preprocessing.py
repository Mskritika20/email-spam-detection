"""Text preprocessing matching the training notebook pipeline."""

import re


def combine_subject_body(subject: str | None = "", body: str | None = "") -> str:
    """Combine email subject and body with a single space, matching training."""
    if subject is not None and not isinstance(subject, str):
        raise TypeError("subject must be a string or None.")
    if body is not None and not isinstance(body, str):
        raise TypeError("body must be a string or None.")

    safe_subject = "" if subject is None else subject
    safe_body = "" if body is None else body
    return f"{safe_subject} {safe_body}"


def clean_text(text: str | None) -> str:
    """Clean email text using the exact rules from the training notebook."""
    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError("text must be a string or None.")

    cleaned = text.lower()
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"http\S+|www\S+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def preprocess_email(subject: str | None = "", body: str | None = "") -> str:
    """Combine subject and body, then apply training-identical text cleaning."""
    return clean_text(combine_subject_body(subject=subject, body=body))
