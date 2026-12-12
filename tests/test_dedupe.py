"""Tests for Adzuna result deduplication and salary prediction handling."""

from src.scout.tools import _dedupe, _has_actual_salary, _is_predicted


def _posting(url, title, company, location, salary_is_predicted=False):
    return {
        "redirect_url": url,
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": location},
        "salary_is_predicted": salary_is_predicted,
    }


# --- dedupe ---

def test_dedupe_by_redirect_url():
    # Same URL -> duplicate (url match), even if other fields differ.
    # Third posting differs in URL AND triple -> kept.
    posts = [
        _posting("https://x.com/1", "Data Analyst", "Acme", "Bangalore"),
        _posting("https://x.com/1", "Different Title", "Different Co", "Different Loc"),  # dup URL
        _posting("https://x.com/2", "Senior Dev", "Other Co", "Other Loc"),
    ]
    assert len(_dedupe(posts)) == 2


def test_dedupe_fallback_when_no_url():
    posts = [
        _posting("", "Data Analyst", "Acme", "Bangalore"),
        _posting("", "Data Analyst", "Acme", "Bangalore"),  # dup via fallback key
        _posting("", "Data Analyst", "Other", "Bangalore"),
    ]
    assert len(_dedupe(posts)) == 2


def test_dedupe_empty_list():
    assert _dedupe([]) == []


def test_dedupe_keeps_order():
    posts = [
        _posting("https://x.com/b", "B", "Co", "Lo"),
        _posting("https://x.com/a", "A", "Co", "Lo"),
    ]
    out = _dedupe(posts)
    assert [p["redirect_url"] for p in out] == ["https://x.com/b", "https://x.com/a"]


def test_dedupe_duplicate_by_url_only():
    # Same URL, different title -> duplicate (url match)
    posts = [
        _posting("https://x.com/1", "Data Analyst", "Acme", "Bangalore"),
        _posting("https://x.com/1", "Senior Data Analyst", "Acme", "Bangalore"),
    ]
    assert len(_dedupe(posts)) == 1


def test_dedupe_duplicate_by_triple_only():
    # Same title+company+location, different URL -> duplicate (triple match)
    posts = [
        _posting("https://x.com/1", "Data Analyst", "Acme", "Bangalore"),
        _posting("https://x.com/2", "Data Analyst", "Acme", "Bangalore"),
    ]
    assert len(_dedupe(posts)) == 1


def test_dedupe_not_duplicate_when_both_differ():
    posts = [
        _posting("https://x.com/1", "Data Analyst", "Acme", "Bangalore"),
        _posting("https://x.com/2", "Senior Data Analyst", "Acme", "Bangalore"),
    ]
    assert len(_dedupe(posts)) == 2


def test_dedupe_same_company_title_description_across_locations_counts_once():
    # Same employer + title + description in several locations -> counts once;
    # location is deliberately not part of the dedupe key.
    base = {"title": "Data Analyst", "company": {"display_name": "Acme"},
            "description": "Looking for sql and python expertise."}
    posts = [
        {**base, "redirect_url": "https://x.com/1", "location": {"display_name": "Bangalore"}},
        {**base, "redirect_url": "https://x.com/2", "location": {"display_name": "Dallas"}},
        {**base, "redirect_url": "https://x.com/3", "location": {"display_name": "Austin"},
         "description": "Python and aws required."},
    ]
    deduped = _dedupe(posts)
    assert len(deduped) == 2
    assert {p["location"]["display_name"] for p in deduped} == {"Bangalore", "Austin"}


# --- salary_is_predicted string handling ---

def test_predicted_false_for_string_zero():
    # "0" must NOT count as predicted
    p = _posting("https://x.com/1", "A", "Co", "Lo", salary_is_predicted="0")
    assert _is_predicted(p) is False


def test_predicted_true_for_string_one():
    p = _posting("https://x.com/1", "A", "Co", "Lo", salary_is_predicted="1")
    assert _is_predicted(p) is True


def test_predicted_true_for_bool_true():
    p = _posting("https://x.com/1", "A", "Co", "Lo", salary_is_predicted=True)
    assert _is_predicted(p) is True


def test_predicted_false_for_bool_false():
    p = _posting("https://x.com/1", "A", "Co", "Lo", salary_is_predicted=False)
    assert _is_predicted(p) is False


def test_predicted_false_when_missing():
    p = _posting("https://x.com/1", "A", "Co", "Lo")
    del p["salary_is_predicted"]
    assert _is_predicted(p) is False


# --- has_actual_salary (excludes predicted) ---

def test_actual_salary_excludes_predicted():
    p = _posting("https://x.com/1", "A", "Co", "Lo", salary_is_predicted="1")
    p["salary_min"] = 50000
    p["salary_max"] = 100000
    assert _has_actual_salary(p) is False  # predicted → not actual


def test_actual_salary_true_for_non_predicted_with_min():
    p = _posting("https://x.com/1", "A", "Co", "Lo", salary_is_predicted="0")
    p["salary_min"] = 50000
    assert _has_actual_salary(p) is True


def test_actual_salary_true_for_non_predicted_with_max():
    p = _posting("https://x.com/1", "A", "Co", "Lo", salary_is_predicted=False)
    p["salary_max"] = 100000
    assert _has_actual_salary(p) is True


def test_actual_salary_false_when_no_salary():
    p = _posting("https://x.com/1", "A", "Co", "Lo", salary_is_predicted="0")
    assert _has_actual_salary(p) is False
