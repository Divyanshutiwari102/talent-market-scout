"""Salary handling: 0 is missing, hourly/monthly annualized with a stated assumption."""

from src.scout import analysis


def test_salary_zero_treated_as_missing():
    mn, mx, assumption = analysis.normalize_salary(0, 0)
    assert mn is None and mx is None
    assert assumption is None

    mn, mx, assumption = analysis.normalize_salary(0, 70000)
    assert mn is None and mx == 70000

    assert analysis.salary_midpoint(0, 0) is None
    assert analysis.salary_midpoint(0, 80000) == 80000


def test_hourly_salary_annualized_with_assumption():
    mn, mx, assumption = analysis.normalize_salary(30, 60)  # $30-$60/hour
    assert assumption is not None and "hourly" in assumption
    assert mn == 30 * 2080   # 62400
    assert mx == 60 * 2080   # 124800
    assert analysis.salary_midpoint(30, 60) == (62400 + 124800) / 2


def test_monthly_salary_annualized_with_assumption():
    mn, mx, assumption = analysis.normalize_salary(3000, 8000)  # $3k-$8k/month
    assert assumption is not None and "monthly" in assumption
    assert mn == 36000
    assert mx == 96000


def test_annual_salary_unchanged_no_assumption():
    mn, mx, assumption = analysis.normalize_salary(60000, 100000)
    assert assumption is None
    assert mn == 60000 and mx == 100000
    assert analysis.salary_midpoint(60000, 100000) == 80000


def test_single_bound_used_as_is():
    assert analysis.salary_midpoint(70000, None) == 70000
    assert analysis.salary_midpoint(None, 90000) == 90000


def test_pay_stats_excludes_zero_and_predicted():
    postings = [
        {"salary_min": 0, "salary_max": 0, "salary_is_predicted": "0"},
        {"salary_min": None, "salary_max": None, "salary_is_predicted": "0"},
        {"salary_min": 50000, "salary_max": 70000, "salary_is_predicted": "1"},  # predicted -> excluded
        {"salary_min": 60000, "salary_max": 80000, "salary_is_predicted": "0"},  # actual
        {"salary_min": 40000, "salary_max": 60000, "salary_is_predicted": False},  # actual
    ]
    stats = analysis.pay_stats(postings)
    # only the last two are actual (non-predicted, non-zero)
    assert stats["median"] == 60000  # (50000+70000)/2=60000, (40000+60000)/2=50000 -> median 55000? let's compute
    assert stats["disclosing_pct"] == 40.0  # 2 of 5
    assert stats["assumptions"] == []
