"""Focused tests for preprocessing parity with the training notebook."""

import pytest

from email_spam.preprocessing import clean_text, combine_subject_body, preprocess_email


def test_clean_text_matches_notebook_rules():
    raw = "  <p>HELLO</p> Check https://example.com/offer and www.promo.org   NOW!  "
    assert clean_text(raw) == "hello check and now!"


def test_clean_text_preserves_punctuation_numbers_and_stopwords():
    raw = "The meeting is at 10:30 AM, don't forget the 2 reports!"
    assert clean_text(raw) == "the meeting is at 10:30 am, don't forget the 2 reports!"


def test_combine_subject_body_and_preprocess_handle_missing_or_empty():
    assert combine_subject_body("Hello", "World") == "Hello World"
    assert combine_subject_body(None, "Body text") == " Body text"
    assert combine_subject_body("Subject only", None) == "Subject only "
    assert combine_subject_body(None, None) == " "

    assert preprocess_email(None, "  <b>FREE</b>   Offer!  ") == "free offer!"
    assert preprocess_email("  URGENT ", None) == "urgent"
    assert preprocess_email(None, None) == ""


@pytest.mark.parametrize("invalid_value", [123, ["text"], {"text": "abc"}])
def test_preprocessing_rejects_non_string_inputs(invalid_value):
    with pytest.raises(TypeError):
        clean_text(invalid_value)

    with pytest.raises(TypeError):
        combine_subject_body(subject=invalid_value, body="valid")

    with pytest.raises(TypeError):
        combine_subject_body(subject="valid", body=invalid_value)
