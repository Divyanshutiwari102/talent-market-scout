"""Graph-level tests with a fake LLM and fake Adzuna fetch (no real API, no real cache)."""

from langchain_core.messages import AIMessage
from langgraph.types import Command

from src.scout import model, tools
from src.scout.graph import build_graph
from src.scout.state import ParseRequestOut, ClarifyingQuestion


class FakeLLM:
    def __init__(self, mode="clear"):
        self.mode = mode
        self.calls = []

    def invoke(self, input):
        self.calls.append(input)
        if isinstance(input, list):  # fetch_postings: list of HumanMessage
            return AIMessage(
                content="",
                tool_calls=[{
                    "name": "adzuna_search",
                    "args": {
                        "query": "data analyst",
                        "location": "bangalore",
                        "country": "in",
                    },
                    "id": "tc1",
                }],
            )
        # parse_request: plain string prompt
        if self.mode == "clear":
            return ParseRequestOut(
                ambiguous=False,
                questions=[],
                normalized={"role": "data analyst", "location": "bangalore"},
            )
        if self.mode == "ambiguous_no_role":
            # LLM leaves the role for the clarifying question (parsed role is
            # empty): normalized has location only.
            return ParseRequestOut(
                ambiguous=True,
                questions=[ClarifyingQuestion(field="role", question="What kind of engineer?")],
                normalized={"location": "texas"},
            )
        return ParseRequestOut(
            ambiguous=True,
            questions=[ClarifyingQuestion(field="role", question="What kind of engineer?")],
            normalized={"role": "engineer", "location": "texas"},
        )


def fake_fetch_page(country, page, query, location, retries=3):
    return {
        "count": 2,
        "results": [{
            "redirect_url": "https://x.com/1",
            "title": "Data Analyst",
            "company": {"display_name": "Acme"},
            "location": {"display_name": "Bangalore"},
            "salary_min": 800000,
            "salary_max": 1000000,
            "salary_is_predicted": "0",
        }],
    }


def _patch(monkeypatch, mode="clear"):
    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: FakeLLM(mode=mode))
    monkeypatch.setattr(tools, "_fetch_page", fake_fetch_page)
    monkeypatch.setattr(tools, "API_CALL_COUNT", 0)  # reset per test


def _interrupt_questions(snap):
    for task in snap.tasks:
        if task.interrupts:
            return (task.interrupts[0].value or {}).get("questions", [])
    return []


def test_clear_request_skips_pause(monkeypatch):
    """Clear request: parse_request -> plan_search -> fetch_postings, no interrupt."""
    _patch(monkeypatch, mode="clear")
    graph = build_graph()
    config = {"configurable": {"thread_id": "t-clear"}}
    state = {"request": {"raw": "Data Analyst, Bangalore"}, "run_notes": []}
    graph.invoke(state, config)
    snap = graph.get_state(config)
    assert snap.next == (), "clear request must run to END without pausing"
    assert _interrupt_questions(snap) == []
    postings = snap.values.get("postings", [])
    assert len(postings) == 1
    assert postings[0]["title"] == "Data Analyst"


def test_ambiguous_pauses_and_resumes_without_reasking(monkeypatch):
    """Ambiguous request: pauses at ask_user, resume does not ask again."""
    _patch(monkeypatch, mode="ambiguous")
    graph = build_graph()
    config = {"configurable": {"thread_id": "t-ambig"}}
    state = {"request": {"raw": "Engineer, Texas"}, "run_notes": []}

    # First invoke -> interrupted at ask_user.
    graph.invoke(state, config)
    snap = graph.get_state(config)
    questions = _interrupt_questions(snap)
    assert questions, "ambiguous request must pause with questions"
    assert len(questions) == 1

    # Resume with an answer: ask_user must NOT re-ask (questions cleared).
    graph.invoke(Command(resume=["Software Engineer"]), config)
    snap2 = graph.get_state(config)
    assert snap2.next == (), "resume must run to END, not pause again"
    assert snap2.values.get("questions") == [], "questions must be cleared after resume"
    assert snap2.values.get("request", {}).get("role") == "Software Engineer"
    # fetch_postings ran after resume -> postings present
    postings = snap2.values.get("postings", [])
    assert len(postings) == 1


def test_fewer_than_10_relevant_broadens_twice_then_continues(monkeypatch):
    """<10 relevant -> broaden -> fetch -> broaden -> fetch -> analyze.

    Exactly 3 searches at most, then a coverage note; the original request is
    left untouched by broadening (only the search plan changes).
    """
    _patch(monkeypatch, mode="clear")
    graph = build_graph()
    config = {"configurable": {"thread_id": "t-coverage"}}
    state = {"request": {"raw": "Data Analyst, Bangalore"}, "run_notes": []}
    model.reset_counters()
    graph.invoke(state, config)
    snap = graph.get_state(config)
    assert snap.next == ()
    # Exactly 3 searches: initial + 2 broaden retries.
    assert model.ADZUNA_TOOL_CALLS == 3
    assert snap.values.get("retry_count") == 2
    assert snap.values.get("search_broadened") is True
    # Broadening changed the search plan, not the original request.
    assert snap.values.get("request", {}).get("role") == "data analyst"
    # A coverage note is visible in run notes / state.
    notes = " ".join(snap.values.get("run_notes", []))
    assert "Coverage note" in notes or bool(snap.values.get("coverage_note"))


def test_nounless_role_answer_keeps_noun_from_raw_request(monkeypatch):
    """Issue 1: parsed role is empty, so the noun must come from the raw request.

    Real request "Engineer, Texas", role answer "Software" -> role "Software
    Engineer", not "Software".
    """
    _patch(monkeypatch, mode="ambiguous_no_role")
    graph = build_graph()
    config = {"configurable": {"thread_id": "t-role-merge"}}
    state = {"request": {"raw": "Engineer, Texas"}, "run_notes": []}

    # First invoke -> interrupted at ask_user with the role question.
    graph.invoke(state, config)
    snap = graph.get_state(config)
    questions = _interrupt_questions(snap)
    assert questions and questions[0]["field"] == "role"

    # Resume with a noun-less answer: _merge_role must keep the noun from the
    # raw request ("Engineer").
    graph.invoke(Command(resume=["Software"]), config)
    snap2 = graph.get_state(config)
    assert snap2.next == (), "resume must run to END"
    assert snap2.values.get("request", {}).get("role") == "Software Engineer", (
        snap2.values.get("request")
    )


class _RecorderAdzuna:
    """Fake adzuna_search that records the args it is invoked with."""

    def __init__(self, results):
        self.calls = []
        self.results = results

    def invoke(self, args):
        self.calls.append(dict(args))
        return {
            "count": len(self.results),
            "pages_fetched": 1,
            "after_dedupe": len(self.results),
            "results": self.results,
        }


class _RoleQuestionLLM:
    """LLM that asks one role question and otherwise triggers adzuna_search."""

    def __init__(self):
        self.calls = []

    def invoke(self, input):
        self.calls.append(input)
        if isinstance(input, list):  # fetch_postings: [HumanMessage]
            return AIMessage(
                content="",
                tool_calls=[{
                    "name": "adzuna_search",
                    "args": {"query": "ignored", "location": "ignored", "country": "us"},
                    "id": "tc1",
                }],
            )
        return ParseRequestOut(
            ambiguous=True,
            questions=[ClarifyingQuestion(field="role", question="What kind of engineer?")],
            normalized={"location": "texas"},
        )


def test_role_empty_skipped_uses_raw_first_segment_not_unspecified(monkeypatch):
    """Fix #1: role question skipped (empty answer) -> use text before first
    comma of the raw request ("Engineer"); never send "unspecified" to Adzuna.

    Runs through the full graph with interrupt/resume.
    """
    recorder = _RecorderAdzuna(results=[])
    shared = _RoleQuestionLLM()
    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: shared)
    monkeypatch.setattr(tools, "adzuna_search", recorder)
    monkeypatch.setattr(tools, "API_CALL_COUNT", 0)
    model.reset_counters()

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-role-empty"}}
    state = {"request": {"raw": "Engineer, Texas"}, "run_notes": []}

    # First invoke -> interrupted at ask_user with the role question.
    graph.invoke(state, config)
    snap = graph.get_state(config)
    questions = _interrupt_questions(snap)
    assert questions and questions[0]["field"] == "role"

    # Resume with an empty role answer (role question skipped).
    graph.invoke(Command(resume=[""]), config)
    snap2 = graph.get_state(config)
    assert snap2.next == (), "resume must run to END"

    # Role recovered from the raw request ("Engineer"), never "unspecified".
    assert snap2.values.get("request", {}).get("role") == "Engineer"
    assert snap2.values.get("request", {}).get("location") == "texas"

    # Adzuna searched "Engineer" in Texas — not "unspecified" or empty.
    assert len(recorder.calls) >= 1
    assert recorder.calls[0].get("query") == "engineer"
    assert recorder.calls[0].get("location") == "texas"
    assert recorder.calls[0].get("query") != "unspecified"

    notes = " ".join(snap2.values.get("run_notes", []))
    assert "role was never specified" in notes


def test_retry_no_new_combo_ends_without_another_adzuna_call(monkeypatch):
    """Fix #2: a retry with no new title+location -> do not call Adzuna again,
    end the retries, and state the real number of broadened searches.

    Runs through the full graph.
    """
    recorder = _RecorderAdzuna(results=[])

    class ClearLLM:
        def __init__(self):
            self.calls = []
        def invoke(self, input):
            self.calls.append(input)
            if isinstance(input, list):
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "adzuna_search",
                        "args": {"query": "ignored", "location": "ignored", "country": "in"},
                        "id": "tc1",
                    }],
                )
            return ParseRequestOut(
                ambiguous=False, questions=[],
                normalized={"role": "widget", "location": "bangalore"},
            )

    shared = ClearLLM()
    monkeypatch.setattr(model, "get_llm", lambda tools=None, structured=None: shared)
    monkeypatch.setattr(tools, "adzuna_search", recorder)
    monkeypatch.setattr(tools, "API_CALL_COUNT", 0)
    model.reset_counters()

    graph = build_graph()
    config = {"configurable": {"thread_id": "t-no-new-combo"}}
    state = {"request": {"raw": "Widget, Bangalore"}, "run_notes": []}
    graph.invoke(state, config)
    snap = graph.get_state(config)
    assert snap.next == ()

    # "widget" is single-word and not in _RELATED_TITLES: retry 1 widens to the
    # whole country; retry 2 has no new combo -> Adzuna must not be called again.
    assert model.ADZUNA_TOOL_CALLS == 2, (
        f"expected 2 Adzuna calls (no third call), got "
        f"{model.ADZUNA_TOOL_CALLS}: {recorder.calls}"
    )
    assert snap.values.get("retry_count") == 1

    pairs = [(c.get("query"), c.get("location")) for c in recorder.calls]
    assert len(pairs) == 2
    assert pairs[0] == ("widget", "bangalore")   # initial search
    assert pairs[1] == ("widget", "")             # retry 1: whole country

    notes = " ".join(snap.values.get("run_notes", []))
    assert "1 broadened search(es) performed" in notes

    brief = snap.values.get("brief")
    assert brief is not None
    assert brief["demand"]["relevant_postings"] == 0
    assert brief["hiring_outlook"]["label"] == "Hard to fill"
