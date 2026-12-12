"""analyze_postings builds a complete Pydantic brief; write_brief writes JSON+Markdown."""

from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage

from src.scout import model, tools, nodes
from src.scout.state import BatchSkills, NarrativeInsight, NarrativeOut


class FakeSkillsLLM:
    """Structured-output fake: returns two skills per posting."""

    def invoke(self, input):
        return BatchSkills(postings=[["python", "sql"], ["python", "sql"]])


def _posting(title="Data Analyst", company="Acme", loc="Bangalore", sn=60000, sx=80000, pred="0"):
    return {
        "redirect_url": f"https://x.com/{title}",
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": loc},
        "salary_min": sn,
        "salary_max": sx,
        "salary_is_predicted": pred,
        "created": "2026-12-05T00:00:00Z",
    }


def test_analyze_postings_builds_complete_brief(monkeypatch):
    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: FakeSkillsLLM())
    model.reset_counters()

    postings = [_posting(), _posting(company="Globex")]
    state = {
        "request": {"role": "data analyst", "location": "Bangalore", "seniority": None},
        "search_plan": {
            "country": "in", "query": "data analyst", "location": "bangalore",
            "title_variants": ["data analyst"], "adzuna_total_count": 5,
        },
        "relevant_postings": postings,
        "postings": postings,
        "retry_count": 0,
        "run_notes": [],
    }
    out = nodes.analyze_postings(state)
    brief = out["brief"]

    # Every section required by CLAUDE.md is present.
    assert brief["summary"]
    assert len(brief["insights"]) >= 1
    for ins in brief["insights"]:
        assert ins["confidence"] in {"High", "Medium", "Low"}
        assert isinstance(ins["posting_count"], int)
    d = brief["demand"]
    assert d["relevant_postings"] == 2
    assert d["fetched_total"] == 2
    assert isinstance(d["recency_pct"], (int, float))
    assert isinstance(d["top_employers"], list)
    p = brief["pay"]
    assert p["currency"] == "INR"
    assert p["period"] == "annual"
    assert isinstance(p["disclosing_pct"], (int, float))
    r = brief["recommendations"]
    assert r["job_title"]
    assert r["salary_band"]
    assert isinstance(r["top_skills"], list)
    ho = brief["hiring_outlook"]
    assert ho["label"] in {"Favourable", "Competitive", "Hard to fill"}
    assert ho["reason"]
    assert isinstance(brief["skills"], dict)
    assert isinstance(brief["run_notes"], list)
    # Fewer than 10 relevant -> coverage note.
    assert out["coverage_note"]


class _BoomNarrativeLLM:
    """Narrative LLM that always raises, forcing the Python template."""

    def invoke(self, input):
        raise RuntimeError("gemini is down")


def _brief_state(postings):
    return {
        "request": {"role": "data analyst", "location": "Bangalore", "seniority": None},
        "search_plan": {
            "country": "in", "query": "data analyst", "location": "bangalore",
            "title_variants": ["data analyst"], "from_original_title": len(postings),
            "from_broadened": 0, "adzuna_total_count": 5,
        },
        "relevant_postings": postings,
        "postings": postings,
        "retry_count": 0,
        "run_notes": [],
        "from_original_title": len(postings),
        "from_broadened": 0,
    }


def test_summary_states_analysed_x_of_y_matching_postings(monkeypatch):
    """Template AND LLM paths both include 'Analysed X of Y matching postings.'
    Y is the Adzuna total count of the ORIGINAL search, not the fetched count."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SucceedingLLM()
    )
    model.reset_counters()

    postings = [
        dict(_posting(sn=600000, sx=800000), redirect_url=f"https://x.com/da-{i}")
        for i in range(5)
    ]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    summary = out["brief"]["summary"]

    assert f"Analysed {len(postings)} of {len(postings)} matching postings." in summary


class _SucceedingLLM:
    """Narrative LLM that succeeds with its own (different) summary text."""

    def invoke(self, input):
        return NarrativeOut(
            summary="Completely different AI-written summary text.",
            insights=[
                NarrativeInsight(title="Demand volume", text="LLM demand text."),
                NarrativeInsight(title="Pay disclosure", text="LLM pay text."),
                NarrativeInsight(title="Skills signal", text="LLM skills text."),
                NarrativeInsight(title="Recency", text="LLM recency text."),
            ],
        )


def test_summary_analysed_sentence_when_total_count_missing_or_smaller(monkeypatch):
    """If adzuna_total_count is missing or smaller than X, write
    'Analysed X postings.' instead."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SucceedingLLM()
    )
    model.reset_counters()

    # adzuna_total_count missing entirely.
    state = _brief_state([_posting(sn=600000, sx=800000)])
    state["search_plan"] = {
        "country": "in", "query": "data analyst", "location": "bangalore",
        "title_variants": ["data analyst"], "from_original_title": 1,
        "from_broadened": 0,
    }
    out = nodes.analyze_postings(state)
    assert "Analysed 1 postings." in out["brief"]["summary"]

    # adzuna_total_count smaller than X.
    state = _brief_state([
        dict(_posting(sn=600000, sx=800000), redirect_url="https://x.com/da-a"),
        dict(_posting(sn=600000, sx=800000), redirect_url="https://x.com/da-b"),
    ])
    state["search_plan"]["adzuna_total_count"] = 1
    out = nodes.analyze_postings(state)
    assert "Analysed 2 postings." in out["brief"]["summary"]


def test_skills_confidence_lower_when_top_skill_under_30_percent():
    assert nodes._confidence_skills(25, 0.40) == "High"     # volume + dominant top skill
    assert nodes._confidence_skills(25, 0.25) == "Medium"   # top skill under 30% lowers it
    assert nodes._confidence_skills(3, 0.90) == "Low"       # thin volume regardless of share


def test_recommend_only_skills_found_in_at_least_3_postings(monkeypatch):
    """java/aws/sql each appear in 2 postings (< 3) -> not recommended; python in 3."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None:
        _SkillPickerLLM([
            ["python", "sql"], ["python", "sql"], ["python"],
            ["java", "aws"], ["java", "aws"],
        ])
    )
    model.reset_counters()

    postings = [dict(_posting(), redirect_url=f"https://x.com/da-{i}") for i in range(5)]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    assert out["brief"]["recommendations"]["top_skills"] == ["python"]


def test_skills_present_but_none_in_three_postings_says_so(monkeypatch):
    """Skills exist but none appears in 3+ postings -> brief says so, not
    'no skills extracted'."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None:
        _SkillPickerLLM([
            ["python", "sql"], ["java", "aws"], ["docker", "git"],
            ["tableau", "excel"], ["power bi", "aws"],
        ])
    )
    model.reset_counters()

    postings = [dict(_posting(), redirect_url=f"https://x.com/da-{i}") for i in range(5)]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    skills_text = out["brief"]["insights"][2]["text"]
    assert "no single skill appears in at least 3 postings" in skills_text
    assert "no skills extracted" not in skills_text


def test_distinct_employer_count_excludes_top_N_cap(monkeypatch):
    """top_employers() returns only top 5, but n_employers counts every
    distinct employer separately."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: FakeSkillsLLM()
    )
    model.reset_counters()

    # 7 postings, 7 distinct employers; top_employers caps at 5.
    postings = [
        dict(_posting(), redirect_url=f"https://x.com/da-{i}",
             company={"display_name": f"Employer {i}"})
        for i in range(7)
    ]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    demand_text = out["brief"]["insights"][0]["text"]
    assert "across 7 distinct employer(s)" in demand_text


class _SkillPickerLLM:
    def __init__(self, per_posting_skills):
        self.per_posting_skills = per_posting_skills

    def invoke(self, input):
        return BatchSkills(postings=self.per_posting_skills)


def test_demand_mentions_employer_spread_when_no_employer_has_10_percent(monkeypatch):
    """12 postings, 12 distinct employers -> top share ~8% < 10% -> spread note."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: FakeSkillsLLM()
    )
    model.reset_counters()

    postings = [
        dict(_posting(), redirect_url=f"https://x.com/da-{i}",
             company={"display_name": f"Employer {i}"})
        for i in range(12)
    ]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    demand_text = out["brief"]["insights"][0]["text"]
    assert "Hiring is spread across many employers" in demand_text


def test_low_recency_stated_as_most_listings_older_than_14_days(monkeypatch):
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: FakeSkillsLLM()
    )
    model.reset_counters()

    postings = [dict(_posting(), created="2026-11-01T00:00:00Z")]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    recency_text = out["brief"]["insights"][3]["text"]
    assert "most listings are older than 14 days" in recency_text


def test_write_brief_skills_show_count_of_total_percentage(tmp_path, monkeypatch):
    """Markdown brief shows each skill as '11 of 46 (24%)'."""
    import os
    orig_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        brief = {
            "summary": "A market summary.",
            "demand": {"relevant_postings": 46},
            "skills": {"python": 11, "sql": 3},
            "run_notes": [],
        }
        state = {"brief": brief, "run_id": "t-skills"}
        nodes.write_brief(state)
        md_path = tmp_path / "outputs" / "brief_t-skills.md"
        markdown = md_path.read_text()
        assert "- python: 11 of 46 (24%)" in markdown
        assert "- sql: 3 of 46 (7%)" in markdown
        # JSON keeps raw counts.
        import json as _json
        data = _json.loads((tmp_path / "outputs" / "brief_t-skills.json").read_text())
        assert data["skills"] == {"python": 11, "sql": 3}
    finally:
        os.chdir(orig_cwd)


class _SkewNarrativeLLM:
    """Succeeding fake narrative LLM with its own (different) text."""

    def invoke(self, input):
        return NarrativeOut(
            summary="AI-written summary text.",
            insights=[
                NarrativeInsight(title="Demand volume", text="LLM demand text."),
                NarrativeInsight(title="Pay disclosure", text="LLM pay text."),
                NarrativeInsight(title="Skills signal", text="LLM skills text."),
                NarrativeInsight(title="Recency", text="LLM recency text."),
            ],
        )


def test_employer_over_quarter_marks_skewed_in_summary_and_skills(monkeypatch):
    """One employer with more than 25% of postings -> Python says so in the
    summary and in the skills insight, even on the LLM path."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SkewNarrativeLLM()
    )
    model.reset_counters()

    postings = [
        dict(_posting(), redirect_url=f"https://x.com/da-{i}", company={"display_name": "Acme"})
        for i in range(8)
    ] + [
        dict(_posting(), redirect_url=f"https://x.com/oth-{i}", company={"display_name": f"Employer {i}"})
        for i in range(2)
    ]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    brief = out["brief"]

    assert "Results are skewed by Acme (80% of postings)." in brief["summary"]
    assert brief["insights"][2]["text"] == (
        "LLM skills text. Results are skewed by Acme (80% of postings), "
        "so skill counts reflect that employer's stack."
    )


def test_analysed_sentence_includes_broader_searches(monkeypatch):
    """If any broadened postings are included: 'Analysed X postings,
    including broader searches.' — not the 'X of Y' form."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SkewNarrativeLLM()
    )
    model.reset_counters()

    postings = [
        dict(_posting(), redirect_url=f"https://x.com/da-{i}", _broadened=(i >= 2))
        for i in range(4)
    ]
    state = {
        "request": {"role": "data analyst", "location": "Bangalore", "seniority": None},
        "search_plan": {
            "country": "in", "query": "data analyst", "location": "bangalore",
            "title_variants": ["data analyst"], "from_original_title": 2,
            "from_broadened": 2, "adzuna_total_count": 10,
        },
        "relevant_postings": postings,
        "postings": postings,
        "retry_count": 1,
        "run_notes": [],
        "from_original_title": 2,
        "from_broadened": 2,
    }
    out = nodes.analyze_postings(state)
    summary = out["brief"]["summary"]
    assert "Analysed 4 postings, including broader searches." in summary
    assert "Analysed 4 of 10 matching postings." not in summary


def test_narrative_prompt_tells_model_not_to_state_posting_counts(monkeypatch):
    """The single Gemini call is instructed never to state posting counts."""
    captured = {}

    class CapturingNarrativeLLM:
        def invoke(self, input):
            captured["prompt"] = str(input)
            return NarrativeOut(
                summary="S.",
                insights=[
                    NarrativeInsight(title="Demand volume", text="d."),
                    NarrativeInsight(title="Pay disclosure", text="p."),
                    NarrativeInsight(title="Skills signal", text="s."),
                    NarrativeInsight(title="Recency", text="r."),
                ],
            )

    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: CapturingNarrativeLLM())
    model.reset_counters()

    state = _brief_state([_posting(sn=600000, sx=800000)])
    nodes.analyze_postings(state)
    assert "Never state posting counts" in captured["prompt"]


def test_brief_markdown_shows_top_10_skills_json_keeps_all():
    skills = {f"skill {i}": 15 - i for i in range(15)}
    brief = {"skills": skills, "demand": {"relevant_postings": 46}}
    md = nodes._brief_markdown(brief)
    skill_lines = [l for l in md.splitlines() if l.startswith("- skill ")]
    assert len(skill_lines) == 10
    assert "- skill 0: 15 of 46 (33%)" in md
    assert "- skill 9: 6 of 46 (13%)" in md
    assert "- skill 14" not in md
    assert "and 5 more skills (full list in the JSON brief)." in md


def test_from_original_plus_broadened_equals_relevant(monkeypatch):
    """from_original_title + from_broadened must equal relevant_postings."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SkewNarrativeLLM()
    )
    model.reset_counters()

    # Half flagged broadened, half not.
    postings = [
        dict(_posting(), redirect_url=f"https://x.com/da-{i}", _broadened=(i < 5))
        for i in range(10)
    ]
    state = _brief_state(postings)
    state["from_original_title"] = 5
    state["from_broadened"] = 5
    out = nodes.analyze_postings(state)
    d = out["brief"]["demand"]
    assert d["from_original_title"] + d["from_broadened"] == d["relevant_postings"]


def test_salary_band_mentions_posting_count(monkeypatch):
    """Salary band says how many postings it is based on."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SkewNarrativeLLM()
    )
    model.reset_counters()

    postings = [
        dict(_posting(sn=600000, sx=800000), redirect_url=f"https://x.com/da-{i}")
        for i in range(5)
    ]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    band = out["brief"]["recommendations"]["salary_band"]
    assert "based on 5 disclosing posting(s)" in band


def test_recency_under_25_percent_does_not_urge_speed(monkeypatch):
    """Under 25% recent listings: summary/insight must not call active or speed."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SkewNarrativeLLM()
    )
    model.reset_counters()

    postings = [
        dict(_posting(), redirect_url=f"https://x.com/da-{i}",
             created="2026-01-01T00:00:00Z")  # old -> 0% recent
        for i in range(30)
    ]
    state = _brief_state(postings)
    out = nodes.analyze_postings(state)
    demand_text = out["brief"]["insights"][0]["text"]
    assert "slow-moving market" in demand_text
    assert "active market" not in demand_text
    assert "move quickly" not in demand_text
    summary = out["brief"]["summary"]
    assert "active" not in summary.lower()
    assert "speed" not in summary.lower()


def test_run_notes_use_country_names_not_codes(monkeypatch):
    """Run notes say 'United States', not the code 'us' (e.g. 'the us floor')."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SkewNarrativeLLM()
    )
    model.reset_counters()

    # Below the US floor (20,000) so the floor assumption is emitted.
    postings = [
        dict(_posting(sn=10000, sx=12000), redirect_url=f"https://x.com/da-{i}",
             company={"display_name": f"Co {i}"})
        for i in range(3)
    ]
    state = {
        "request": {"role": "data analyst", "location": "Texas", "seniority": None},
        "search_plan": {
            "country": "us", "query": "data analyst", "location": "texas",
            "title_variants": ["data analyst"], "from_original_title": 3,
            "from_broadened": 0, "adzuna_total_count": 10,
        },
        "relevant_postings": postings,
        "postings": postings,
        "retry_count": 0,
        "run_notes": [],
        "from_original_title": 3,
        "from_broadened": 0,
    }
    out = nodes.analyze_postings(state)
    notes = " ".join(out["brief"]["run_notes"])
    assert "United States" in notes
    assert "the us floor" not in notes
    assert "for United States" in notes


def test_write_brief_writes_json_and_markdown(tmp_path, monkeypatch):
    # Point outputs dir at tmp_path by chdir.
    import os
    orig_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        brief = {
            "summary": "A market summary.",
            "run_notes": ["Assumption: test."],
        }
        state = {"brief": brief, "run_id": "t1"}
        out = nodes.write_brief(state)
        json_path = tmp_path / "outputs" / "brief_t1.json"
        md_path = tmp_path / "outputs" / "brief_t1.md"
        assert json_path.exists(), f"expected {json_path}"
        assert md_path.exists(), f"expected {md_path}"
        assert out["output_paths"]["json"] == str(json_path)
        assert out["output_paths"]["md"] == str(md_path)
        import json as _json
        data = _json.loads(json_path.read_text())
        assert data["summary"] == "A market summary."
        markdown = md_path.read_text()
        assert "A market summary." in markdown
        assert "Assumption: test." in markdown
    finally:
        os.chdir(orig_cwd)


class _BoomLLM:
    """LLM that always raises, forcing the Python template path."""

    def invoke(self, input):
        raise RuntimeError("gemini is down")


class _SkillListLLM:
    """Returns a fixed per-posting skill list."""

    def __init__(self, per_posting):
        self.per_posting = per_posting

    def invoke(self, input):
        return BatchSkills(postings=self.per_posting)


def _state_with_recency(postings, recency_shaping):
    """Build a brief state with postings shaped so recency_pct lands as intended.

    recency_shaping: fraction (0.0-1.0) of postings made recent (within 14 days).
    """
    now = datetime.now(timezone.utc)
    recent = (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    old = (now - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = len(postings)
    n_recent = max(0, min(n, int(round(recency_shaping * n))))
    dated = []
    for i, p in enumerate(postings):
        created = recent if i < n_recent else old
        dated.append(dict(p, created=created, redirect_url=f"https://x.com/r-{i}"))
    state = _brief_state(dated)
    state["search_plan"] = {
        **state["search_plan"],
        "adzuna_total_count": n,
    }
    return state


def test_demand_text_respects_thin_market_and_active_market_rules(monkeypatch):
    """Thin market (< 10 relevant) always says 'thin pool' regardless of recency.
    'Active market' needs relevant >= 30 AND recency >= 50%.
    """
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _BoomLLM()
    )
    model.reset_counters()

    # relevant < 10 -> thin pool even at 100% recency.
    thin = [_posting() for _ in range(4)]
    out = nodes.analyze_postings(_state_with_recency(thin, 1.0))
    demand_text = out["brief"]["insights"][0]["text"]
    assert "a thin pool: broaden the title or location." in demand_text
    assert "move quickly: this is an active market." not in demand_text

    # relevant >= 30 and recency >= 50 -> active market.
    active = [_posting() for _ in range(40)]
    out = nodes.analyze_postings(_state_with_recency(active, 0.5))
    demand_text = out["brief"]["insights"][0]["text"]
    assert "move quickly: this is an active market." in demand_text
    assert "slow-moving market" not in demand_text

    # relevant >= 30 but recency < 25 -> slow-moving (not active).
    out = nodes.analyze_postings(_state_with_recency(active, 0.2))
    demand_text = out["brief"]["insights"][0]["text"]
    assert "slow-moving market: do not expect fast movement." in demand_text
    assert "move quickly: this is an active market." not in demand_text

    # 10 <= relevant < 30 with high recency -> steady flow, not active market.
    steady = [_posting() for _ in range(20)]
    out = nodes.analyze_postings(_state_with_recency(steady, 1.0))
    demand_text = out["brief"]["insights"][0]["text"]
    assert "move quickly: this is an active market." not in demand_text
    assert "a steady flow: not especially fast, not stalled." in demand_text


def test_top_skill_under_10_percent_means_low_confidence_and_weak_signal(monkeypatch):
    """Top skill in under 10% of postings -> Low confidence, weak-signal wording."""
    per_posting = [["python"]] + [[f"sole-skill-{i}"] for i in range(19)]
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SkillListLLM(per_posting)
    )
    model.reset_counters()

    postings = [dict(_posting(), redirect_url=f"https://x.com/{i}") for i in range(20)]
    state = _brief_state(postings)
    state["search_plan"] = {
        **state["search_plan"],
        "adzuna_total_count": 20,
        "from_original_title": 20,
        "from_broadened": 0,
    }
    out = nodes.analyze_postings(state)
    skills_text = out["brief"]["insights"][2]["text"]
    assert "the top skill (python) appears in under 10% of postings" in skills_text
    assert "signal is too weak to rank skills" in skills_text
    assert out["brief"]["insights"][2]["confidence"] == "Low"
