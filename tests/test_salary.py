"""Fix #2: salaries treated as annual; per-country implausibility floors.

Adzuna salaries are treated as ANNUAL — no currency-blind hourly/monthly
guessing. Values below the per-country floor are excluded from pay statistics
and counted (excluded_low_count); thresholds live per country in analysis and
are stated as assumptions.
"""

from src.scout import analysis


def test_salary_annual_raw_no_hourly_monthly_guessing():
    # $30-$60 treated as annual, NOT annualized at 40 h/week x 52 weeks.
    assert analysis.salary_midpoint(30, 60) == 45
    # $3k-$8k/month treated as annual, NOT x 12.
    assert analysis.salary_midpoint(3000, 8000) == 5500
    assert analysis.salary_midpoint(60000, 100000) == 80000


def test_salary_zero_and_missing_treated_as_none():
    assert analysis.salary_midpoint(0, 0) is None
    assert analysis.salary_midpoint(None, 80000) == 80000
    assert analysis.salary_midpoint(70000, None) == 70000


def test_pay_stats_excludes_below_country_floor():
    posts = [
        {"salary_min": 600000, "salary_max": 800000, "salary_is_predicted": "0"},  # INR, included
        {"salary_min": 120000, "salary_max": 180000, "salary_is_predicted": "0"},  # INR, below 240000 floor
        {"salary_min": 50000, "salary_max": 70000, "salary_is_predicted": "0"},     # USD, included
        {"salary_min": 15000, "salary_max": 16000, "salary_is_predicted": "0"},     # USD, below 20000 floor
    ]

    stats_in = analysis.pay_stats(posts[:2], country="in")
    assert stats_in["excluded_low_count"] == 1
    assert stats_in["disclosing"] == 1
    assert stats_in["median"] == 700000
    assert stats_in["disclosing_pct"] == 50.0  # 1 of 2 relevant postings

    stats_us = analysis.pay_stats(posts[2:], country="us")
    assert stats_us["excluded_low_count"] == 1
    assert stats_us["disclosing"] == 1
    assert stats_us["median"] == 60000


def test_pay_stats_floor_per_country_stated_as_assumption():
    stats = analysis.pay_stats([], country="in")
    joined = " ".join(stats["assumptions"])
    assert "annual" in joined
    assert "240,000" in joined or "240000" in joined
    assert "INR" in joined

    stats = analysis.pay_stats([], country="us")
    joined = " ".join(stats["assumptions"])
    assert "20,000" in joined or "20000" in joined
    assert "USD" in joined

    # unknown country falls back to the default floor
    stats = analysis.pay_stats([], country="xx")
    assert stats["floor"] == analysis.DEFAULT_FLOOR


def test_pay_predicted_still_excluded():
    posts = [
        {"salary_min": 500000, "salary_max": 700000, "salary_is_predicted": "1"},  # predicted -> excluded
        {"salary_min": 600000, "salary_max": 800000, "salary_is_predicted": "0"},   # actual
    ]
    stats = analysis.pay_stats(posts, country="in")
    assert stats["disclosing"] == 1
    assert stats["median"] == 700000


def test_format_money_no_decimals_no_code_words():
    assert analysis.format_money(700000, "INR") == "INR 700,000"
    assert analysis.format_money(1000000.9, "USD") == "USD 1,000,001"
    assert analysis.format_money(80000, "GBP") == "GBP 80,000"
    assert ".0" not in analysis.format_money(700000, "INR")


def test_format_money_none_is_plain_phrase():
    assert analysis.format_money(None, "INR") == "no pay data"
