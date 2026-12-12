"""Relevance filtering (close titles kept) and answer->country mapping."""

from src.scout import nodes


def _posting(title, company="Acme", loc="Bangalore"):
    return {
        "redirect_url": f"https://x.com/{title}",
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": loc},
    }


def test_filter_keeps_close_titles():
    posts = [
        _posting("Senior Data Analyst"),     # variant inside title
        _posting("ANALYST"),                  # title inside variant
        _posting("Data Analyst"),             # exact match
        _posting("Data Analyst III"),         # variant inside title
        _posting("Barista"),                  # no match -> dropped
    ]
    state = {
        "search_plan": {"title_variants": ["data analyst"], "country": "us"},
        "postings": posts,
    }
    out = nodes.filter_relevant(state)
    titles = [p["title"] for p in out["relevant_postings"]]
    assert titles == ["Senior Data Analyst", "ANALYST", "Data Analyst", "Data Analyst III"]


def test_filter_drops_when_no_match():
    state = {
        "search_plan": {"title_variants": ["data analyst"]},
        "postings": [_posting("Barista"), _posting("Cashier")],
    }
    assert nodes.filter_relevant(state)["relevant_postings"] == []


def test_filter_keeps_all_when_no_variants():
    state = {
        "search_plan": {"title_variants": []},
        "postings": [_posting("Barista"), _posting("Cashier")],
    }
    assert len(nodes.filter_relevant(state)["relevant_postings"]) == 2


def test_austin_texas_stays_one_answer_and_maps_to_us():
    """'Austin, Texas' is a single answer (never split on commas) and maps to country 'us'."""
    # Answers map to fields by position: Q1 -> role, Q2 -> location.
    state = {
        "request": {},
        "questions": ["What role?", "What location?"],
        "answers": ["data engineer", "Austin, Texas"],
        "qa_pairs": [],
        "run_notes": [],
    }
    out = nodes.apply_answers(state)
    assert out["questions"] == []
    assert out["request"]["role"] == "data engineer"
    assert out["request"]["location"] == "Austin, Texas"  # one answer, never split on commas
    assert len(out["qa_pairs"]) == 2
    assert out["qa_pairs"][1]["answer"] == "Austin, Texas"

    plan = nodes.plan_search({"request": out["request"]})
    assert plan["search_plan"]["country"] == "us"


def test_vague_or_skipped_answer_becomes_assumption_note():
    state = {
        "request": {},
        "questions": ["What role?", "What location?", "What seniority?"],
        "answers": ["", "whatever", "unsure"],
        "qa_pairs": [],
        "run_notes": [],
    }
    out = nodes.apply_answers(state)
    notes = " ".join(out["run_notes"])
    assert "Assumption" in notes
    # Vague/skipped role and location: a default substitutes, never blank.
    assert out["request"]["role"] == "unspecified"
    assert out["request"]["location"] == "unspecified"
    # Vague seniority is left unset and noted as an assumption.
    assert out["request"].get("seniority", "") == ""
    assert "seniority" in notes
    assert len(out["qa_pairs"]) == 3
