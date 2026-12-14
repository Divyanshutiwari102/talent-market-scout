"""Checks for problems found in review."""
from src.scout import nodes, tools


def test_errors_never_show_keys():
    msg = "429 for url: https://x/1?app_id=ABC&app_key=SECRET&what=a"
    out = tools.redact(msg)
    assert "SECRET" not in out and "ABC" not in out


def test_indian_cities_search_india():
    for city in ("Pune", "Hyderabad", "Chennai", "Gurgaon", "Noida"):
        plan = nodes.plan_search({"request": {"role": "data analyst", "location": city}})
        assert plan["search_plan"]["country"] == "in", city
    assert nodes._country_for("Indiana") is None
    assert nodes._country_for("Australia") == "au"


def test_remote_location_is_not_sent_as_a_place():
    plan = nodes.plan_search({"request": {"role": "data analyst", "location": "Remote"}})
    assert plan["search_plan"]["location"] == ""


def test_title_matching():
    match = nodes._title_matches
    assert match("senior software engineer", "Sr. Software Engineer")
    assert match("senior software engineer", "Staff Software Engineer")
    assert not match("senior software engineer", "Software Engineer")
    assert match("frontend developer", "Front End Developer")
    assert match("data scientist", "Senior Scientist, Data")
    assert not match("data analyst", "Data")
