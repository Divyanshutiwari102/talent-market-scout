"""Fix #3: hiring outlook uses the ORIGINAL Adzuna total count,
not the count of the last broadened search (PLAN.md section 7)."""

from langchain_core.messages import AIMessage

from src.scout import model, tools
from src.scout.graph import build_graph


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
    assert ho["label"] == "Competitive"             # 500 >= 200 -> high demand
    assert ho["reason"] == (
        "Adzuna total count 500 (high demand) and role "
        "is not specialised (senior/lead tokens)."
    )
