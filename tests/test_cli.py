"""CLI: print only the question text; never print "None"."""

from src.scout.main import _question_text


def test_question_text_only_never_none():
    assert _question_text({"field": "location", "question": "Where are you hiring?"}) == "Where are you hiring?"
    assert _question_text({"field": "role", "question": None}) == ""
    assert _question_text({"question": ""}) == ""
    assert _question_text(None) == ""
    assert _question_text("just a question string") == "just a question string"
