from src.scout import nodes


def test_thin_evidence_is_low():
    assert nodes._confidence_pay(0, 50, None) == "Low"
    assert nodes._confidence_pay(4, 4, 1.2) == "Low"
    assert nodes._confidence_demand(9, 5) == "Low"
    assert nodes._confidence_skills(3, 0.2) == "Low"


def test_model_wordings_are_guarded(monkeypatch):
    class Reply:
        tool_calls = [{"name": "adzuna_search", "args": {"query": q}}
                      for q in ("software developer", "chef")]

    class LLM:
        def invoke(self, *a, **k):
            return Reply()

    class Adzuna:
        seen = []

        def invoke(self, args):
            self.seen.append(args["query"])
            return {"results": [], "count": 1, "pages_fetched": 1}

    adzuna = Adzuna()
    monkeypatch.setattr(nodes.model, "get_llm", lambda **k: LLM())
    monkeypatch.setattr(nodes.tools, "adzuna_search", adzuna)
    nodes.fetch_postings({"search_plan": {"query": "software engineer", "location": "texas",
                                          "country": "us"}})
    assert adzuna.seen == ["software engineer", "software developer"]
