"""Skills: spelling variants merged, counted once per posting."""

from src.scout import analysis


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


def test_canonize_skill():
    assert analysis.canonize_skill("JS") == "javascript"
    assert analysis.canonize_skill("Python3") == "python"
    assert analysis.canonize_skill("c#") == "c#"
    assert analysis.canonize_skill("Go") == "go"  # unknown -> lowercased as-is
