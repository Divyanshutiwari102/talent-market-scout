"""Relevance filtering (close titles kept) and field-based clarifying answers."""

from src.scout import nodes


def _posting(title, company="Acme", loc="Bangalore"):
    return {
        "redirect_url": f"https://x.com/{title}",
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": loc},
    }


# --- filter_relevant ---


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


def test_broadening_retains_every_title_searched_so_far():
    """broaden_query must never drop the original title from title_variants:
    every title searched at any stage stays matchable by filter_relevant."""
    state = {
        "request": {"role": "Senior Data Analyst"},
        "search_plan": {
            "country": "us",
            "query": "senior data analyst",
            "location": "Austin",
            "title_variants": ["senior data analyst"],
            "broaden_stage": 0,
        },
    }
    plan = nodes.broaden_query(state)["search_plan"]
    assert plan["title_variants"] == ["senior data analyst", "data analyst"], plan["title_variants"]


def test_filter_relevant_keeps_postings_from_every_title_searched():
    # Variants after broadening include the original title plus every
    # broadened title — postings from any of them stay relevant.
    state = {
        "search_plan": {"title_variants": ["senior data analyst", "data analyst", "business analyst"]},
        "postings": [
            _posting("Senior Data Analyst"),     # the original title searched
            _posting("Data Analyst"),            # broadened title
            _posting("Business Analyst"),        # broadened title
            _posting("Barista"),                 # never searched -> dropped
        ],
    }
    out = nodes.filter_relevant(state)
    assert [p["title"] for p in out["relevant_postings"]] == [
        "Senior Data Analyst", "Data Analyst", "Business Analyst",
    ]


# --- apply_answers: mapped by FIELD, never by position, never split on commas ---


def test_answers_mapped_by_field_not_position():
    """Q1 asks location, Q2 asks role; answers must land in the right fields."""
    state = {
        "request": {},
        "questions": [
            {"field": "location", "question": "Where are you hiring?"},
            {"field": "role", "question": "What role?"},
        ],
        "answers": ["Austin, Texas", "data engineer"],   # location answer has a comma
        "qa_pairs": [],
        "run_notes": [],
    }
    out = nodes.apply_answers(state)
    assert out["questions"] == []
    # Field-based mapping: location answer is "Austin, Texas" (one answer, not split).
    assert out["request"]["location"] == "Austin, Texas"
    assert out["request"]["role"] == "data engineer"
    assert out["qa_pairs"][0]["field"] == "location"
    assert out["qa_pairs"][0]["answer"] == "Austin, Texas"
    assert out["qa_pairs"][1]["field"] == "role"
    assert out["qa_pairs"][1]["answer"] == "data engineer"


def test_location_asked_first_leads_to_location_field():
    """When location is missing but role present, the location question carries field=location."""
    state = {
        "request": {"role": "data engineer"},
        "questions": [
            {"field": "location", "question": "What location?"},
            {"field": "seniority", "question": "What seniority?"},
        ],
        "answers": ["Bangalore"],
        "qa_pairs": [],
        "run_notes": [],
    }
    out = nodes.apply_answers(state)
    assert out["request"]["location"] == "Bangalore"
    # role already present and not re-asked; untouched.
    assert out["request"]["role"] == "data engineer"


def test_vague_or_skipped_answer_becomes_assumption_note():
    state = {
        "request": {},
        "questions": [
            {"field": "role", "question": "What role?"},
            {"field": "location", "question": "What location?"},
            {"field": "seniority", "question": "What seniority?"},
        ],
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
    assert out["request"].get("seniority", "") == ""
    assert "seniority" in notes
    assert len(out["qa_pairs"]) == 3
