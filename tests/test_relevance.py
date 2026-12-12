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


# --- plan_search: seniority goes into the Adzuna search query ---


def test_plan_search_uses_seniority_in_adzuna_query():
    state = {
        "request": {"role": "data analyst", "location": "Austin", "seniority": "senior"},
        "run_notes": [],
    }
    out = nodes.plan_search(state)
    plan = out["search_plan"]
    assert plan["query"] == "senior data analyst"
    assert plan["title_variants"] == ["senior data analyst"]


def test_plan_search_without_seniority_uses_role_only():
    state = {"request": {"role": "data analyst", "location": "Austin"}, "run_notes": []}
    plan = nodes.plan_search(state)["search_plan"]
    assert plan["query"] == "data analyst"
    assert plan["title_variants"] == ["data analyst"]


# --- broaden_query: dropping seniority is recorded in run notes ---


def test_broaden_query_drops_seniority_and_records_it():
    state = {
        "request": {"role": "data analyst", "seniority": "senior", "location": "Austin"},
        "search_plan": {
            "country": "us",
            "query": "senior data analyst",
            "location": "austin",
            "title_variants": ["senior data analyst"],
            "broaden_stage": 0,
        },
        "run_notes": [],
    }
    out = nodes.broaden_query(state)
    assert out["search_plan"]["query"] == "data analyst"
    assert out["retry_count"] == 1
    notes = " ".join(out["run_notes"])
    assert "dropped seniority" in notes
    assert "senior data analyst" in notes and "data analyst" in notes


# --- apply_answers: every clarifying Q&A pair is listed in run notes ---


def test_merge_role_keeps_original_noun_for_nounless_answer():
    # Spec example: "Engineer" + "Software" -> "Software Engineer".
    assert nodes._merge_role("Software", "Engineer") == "Software Engineer"
    # Nounless answer keeps the noun from the original request.
    assert nodes._merge_role("Software", "Data Analyst") == "Software Analyst"


def test_merge_role_full_title_used_as_is():
    assert nodes._merge_role("Data Scientist", "Engineer") == "Data Scientist"
    assert nodes._merge_role("Devops Engineer", "Data Analyst") == "Devops Engineer"


def test_merge_role_answer_with_job_noun_used_as_is():
    assert nodes._merge_role("Engineer", "Data Analyst") == "Engineer"


def test_merge_role_empty_answer_keeps_original():
    assert nodes._merge_role("", "Data Analyst") == "Data Analyst"


def test_merge_role_none_answer_keeps_original():
    assert nodes._merge_role(None, "Data Analyst") == "Data Analyst"


def test_apply_answers_records_each_q_and_a_in_run_notes():
    state = {
        "request": {},
        "questions": [
            {"field": "location", "question": "Where are you hiring?"},
            {"field": "role", "question": "What role?"},
        ],
        "answers": ["Austin, Texas", "data engineer"],
        "qa_pairs": [],
        "run_notes": [],
    }
    out = nodes.apply_answers(state)
    notes = " ".join(out["run_notes"])
    assert "Q: Where are you hiring? — A: Austin, Texas" in notes
    assert "Q: What role? — A: data engineer" in notes
    assert len(out["qa_pairs"]) == 2
