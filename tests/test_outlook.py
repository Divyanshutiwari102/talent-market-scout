"""Fix #3: hiring outlook uses the ORIGINAL Adzuna total count,
not the count of the last broadened search (PLAN.md section 7)."""

from langchain_core.messages import AIMessage

from src.scout import model, tools, nodes
from src.scout.graph import build_graph
from src.scout.state import NarrativeInsight, NarrativeOut


class _SuccessLLM:
    """Succeeding fake narrative LLM with its own text."""

    def invoke(self, input):
        return NarrativeOut(
            summary="AI-written summary.",
            insights=[
                NarrativeInsight(title="Demand volume", text="d."),
                NarrativeInsight(title="Pay disclosure", text="p."),
                NarrativeInsight(title="Skills signal", text="s."),
                NarrativeInsight(title="Recency", text="r."),
            ],
        )


_POSTING = {
    "redirect_url": "https://x.com/da-1",
    "title": "Data Analyst",
    "company": {"display_name": "Acme"},
    "location": {"display_name": "Bangalore"},
    "salary_min": 600000,
    "salary_max": 800000,
    "salary_is_predicted": "0",
    "created": "2026-12-05T00:00:00Z",
}


class RecordingAdzuna:
    """Fake adzuna_search: the ORIGINAL search counts high, retries count low."""

    def __init__(self):
        self.calls = []

    def invoke(self, args):
        self.calls.append(dict(args))
        count = 500 if len(self.calls) == 1 else 1
        return {
            "count": count,
            "pages_fetched": 1,
            "after_dedupe": 1,
            "results": [
                {
                    "redirect_url": f"https://x.com/{self.calls}",
                    "title": "Data Analyst",
                    "company": {"display_name": "Acme"},
                    "location": {"display_name": "Bangalore"},
                }
            ],
        }


class FakeLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, input):
        self.calls.append(input)
        if isinstance(input, list):  # fetch_postings: [HumanMessage]
            return AIMessage(
                content="",
                tool_calls=[{
                    "name": "adzuna_search",
                    "args": {"query": "data analyst", "location": "bangalore", "country": "in"},
                    "id": "tc1",
                }],
            )
        # parse_request: plain string prompt
        from src.scout.state import ParseRequestOut
        return ParseRequestOut(
            ambiguous=False,
            questions=[],
            normalized={"role": "data analyst", "location": "bangalore"},
        )


from src.scout import nodes  # noqa: E402


def test_junior_is_not_treated_as_senior_level(monkeypatch):
    """Only senior/lead/staff/principal count; junior must not mark senior."""
    monkeypatch.setattr(
        model, "get_llm", lambda tools=None, structured=None: _SuccessLLM()
    )
    model.reset_counters()

    # At or above 10 relevant postings so the thin-data override does not fire;
    # this isolates the "junior is not senior-level" rule.
    postings = [dict(_POSTING, redirect_url=f"https://x.com/da-{i}") for i in range(12)]
    state = {
        "request": {"role": "junior data analyst", "location": "bangalore",
                    "seniority": "junior"},
        "search_plan": {
            "country": "in", "query": "junior data analyst", "location": "bangalore",
            "title_variants": ["junior data analyst"], "from_original_title": 12,
            "from_broadened": 0, "adzuna_total_count": 500,
        },
        "relevant_postings": postings,
        "postings": postings,
        "retry_count": 0,
        "run_notes": [],
        "from_original_title": 5,
        "from_broadened": 0,
    }
    out = nodes.analyze_postings(state)
    ho = out["brief"]["hiring_outlook"]
    assert ho["label"] != "Hard to fill"   # junior not senior -> not hard to fill
    assert "not senior-level" in ho["reason"]


def test_hiring_outlook_uses_original_adzuna_total_count(monkeypatch):
    """The outlook label/reason must reflect the FIRST search's Adzuna count
    (500 -> high demand -> Competitive), not the last retry's count (1)."""
    shared = FakeLLM()
    recorder = RecordingAdzuna()
    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: shared)
    monkeypatch.setattr(tools, "adzuna_search", recorder)
    monkeypatch.setattr(tools, "API_CALL_COUNT", 0)
    model.reset_counters()

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-outlook"}}
    state = {"request": {"raw": "Data Analyst, Bangalore"}, "run_notes": []}
    graph.invoke(state, config)
    snap = graph.get_state(config)
    assert snap.next == ()
    assert len(recorder.calls) == 3  # initial + 2 broaden retries

    # The search plan keeps the ORIGINAL count; broadened retries do not overwrite it.
    assert snap.values["search_plan"]["adzuna_total_count"] == 500

    ho = snap.values["brief"]["hiring_outlook"]
    # 3 relevant postings < 10 -> thin data forces "Hard to fill" (new rule),
    # but the reason must still cite the ORIGINAL Adzuna count (500), not the
    # last retry's count (1).
    assert ho["label"] == "Hard to fill"
    assert "Too few relevant postings" in ho["reason"]
    assert "Adzuna total count 500" in ho["reason"]
