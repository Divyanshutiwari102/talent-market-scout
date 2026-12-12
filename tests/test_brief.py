"""analyze_postings builds a complete Pydantic brief; write_brief writes JSON+Markdown."""

from langchain_core.messages import AIMessage

from src.scout import model, tools, nodes
from src.scout.state import BatchSkills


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
