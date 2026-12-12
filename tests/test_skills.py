"""Skills: spelling variants merged, counted once per posting."""

from src.scout import analysis, nodes
from src.scout.state import BatchSkills


def test_merge_skills_counts_once_per_posting_and_merges_variants():
    per_posting = [
        ["python", "python3", "sql"],      # posting 0: python (x2 variants), sql
        ["Python", "aws"],                  # posting 1: python, aws
        ["javascript", "js"],              # posting 2: javascript (js->javascript)
        [],                                 # posting 3: none
        ["java", "java"],                   # posting 4: java once
    ]
    counts = analysis.merge_skills(per_posting)
    assert counts == {
        "python": 2,   # postings 0 and 1
        "sql": 1,
        "aws": 1,
        "javascript": 1,  # posting 2 (js merged)
        "java": 1,     # posting 4 (dupe within posting counted once)
    }


def test_generic_skills_are_excluded():
    """Generic words like 'software engineering' are not actionable skills."""
    per_posting = [
        ["python", "sql", "software engineering"],   # generic dropped
        ["search", "aws", "software development"],   # generic dropped
        ["python", "communication"],                 # generic dropped
    ]
    counts = analysis.merge_skills(per_posting)
    assert counts == {
        "python": 2,
        "sql": 1,
        "aws": 1,
    }
    assert "software engineering" not in counts
    assert "search" not in counts
    assert "communication" not in counts


def test_canonize_skill():
    assert analysis.canonize_skill("JS") == "javascript"
    assert analysis.canonize_skill("Python3") == "python"
    assert analysis.canonize_skill("c#") == "c#"
    assert analysis.canonize_skill("Go") == "go"  # unknown -> lowercased as-is


def _skills_posting():
    return {
        "redirect_url": "https://x.com/da",
        "title": "Data Analyst",
        "location": {"display_name": "Bangalore"},
        "description": "We need python, SQL and AWS.",
    }


class _GoodSkillsLLM:
    """Fake structured LLM that returns real skills for one posting."""

    def invoke(self, input):
        return BatchSkills(postings=[["python", "sql", "aws"]])


class _BoomSkillsLLM:
    """Fake structured LLM that always raises."""

    def invoke(self, input):
        raise RuntimeError("gemini is down")


def test_extract_skills_returns_extracted_skills_never_empty():
    """A working LLM yields non-empty per-posting skills.

    Fails on the current code: _extract_skills references the undefined
    ``structured_llm`` (NameError) instead of the ``llm`` argument.
    """
    per = nodes._extract_skills([_skills_posting()], _GoodSkillsLLM(), [])
    assert per == [["python", "sql", "aws"]]


def test_extract_skills_failure_is_noted_in_run_notes_never_silent():
    """Extraction failure degrades to empty lists and says so in run notes."""
    run_notes: list[str] = []
    per = nodes._extract_skills([_skills_posting()], _BoomSkillsLLM(), run_notes)
    assert per == [[]]   # one empty list per posting; no crash
    joined = " ".join(run_notes)
    assert "skills extraction failed" in joined.lower()
