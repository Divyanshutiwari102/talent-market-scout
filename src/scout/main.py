"""CLI entry for the Talent Market Scout Agent.

Run:  python -m src.scout.main "Data Analyst, Bangalore"

Handles the LangGraph interrupt/resume loop interactively: when the graph
pauses at ask_user, it prints the clarifying questions and reads your answers
from the terminal, then resumes with Command(resume=...).
"""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command

from . import model, tools
from .graph import build_graph


def _require_keys() -> None:
    missing = [k for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY",
                           "GEMINI_MODEL") if not os.getenv(k)]
    if missing:
        sys.stderr.write(
            "Error: set these in .env before running: " + ", ".join(missing) + "\n"
            "Copy .env.example to .env and fill in your keys (never commit .env).\n"
        )
        sys.exit(2)


def _question_text(q: Any) -> str:
    """Return only the question text for display — never the literal ``None``
    and never the whole question dict."""
    if isinstance(q, dict):
        return q.get("question") or ""
    if q is None:
        return ""
    return str(q)


def make_run_id() -> str:
    """Unique id for this run: UTC timestamp + short random hex.

    Output files are named with the run_id so runs never overwrite each other.
    """
    return (
        f"scout-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        f"-{uuid.uuid4().hex[:6]}"
    )


def main() -> None:
    load_dotenv()
    _require_keys()
    model.reset_counters()
    tools.API_CALL_COUNT = 0

    if len(sys.argv) > 1:
        request_text = " ".join(sys.argv[1:]).strip()
    else:
        request_text = input("Hiring request (role, location, ...): ").strip()
    if not request_text:
        sys.stderr.write("Error: empty request.\n")
        sys.exit(2)

    graph = build_graph()
    run_id = make_run_id()
    thread_id = run_id
    config = {"configurable": {"thread_id": thread_id}}
    state = {
        "request": {"raw": request_text},
        "run_notes": [],
        "run_id": run_id,
    }

    def _interrupt_questions(snap):
        for task in snap.tasks:
            if task.interrupts:
                return (task.interrupts[0].value or {}).get("questions", [])
        return []

    while True:
        result = graph.invoke(state, config)
        snap = graph.get_state(config)
        if not snap.next:
            # Finished (reached END).
            break
        questions = _interrupt_questions(snap)
        if not questions:
            sys.stderr.write("Graph paused but no clarifying questions found.\n")
            sys.exit(1)
        # Paused at ask_user — print questions and read answers.
        # Each question gets its own line; answers are never split on commas.
        print("\n--- Clarification needed ---")
        for i, q in enumerate(questions, 1):
            print(f"  {i}. {_question_text(q)}")
        answers = []
        for i in range(1, len(questions) + 1):
            answers.append(input(f"  Your answer to Q{i}: ").strip())
        print("--- Resuming with your answers ---\n")
        state = Command(resume=answers)
        continue

    final = graph.get_state(config).values or {}
    postings = final.get("postings", [])
    run_notes = final.get("run_notes", [])
    request = final.get("request", {})
    output_paths = final.get("output_paths") or {}

    print("\n=== Scout run complete ===")
    print(f"Request: {request.get('role')} | {request.get('location')} | {request.get('seniority') or 'any level'}")
    print(f"Postings fetched: {len(postings)}")
    if final.get("fetch_error"):
        print(f"Fetch error: {final['fetch_error']}")
    if output_paths.get("json"):
        print(f"Brief JSON: {output_paths['json']}")
    if output_paths.get("md"):
        print(f"Brief Markdown: {output_paths['md']}")
    print("\nRun notes:")
    for note in run_notes:
        print(f"  - {note}")
    print(f"\nReal Gemini calls: {model.GEMINI_CALLS}")
    print(f"Real Adzuna tool calls: {model.ADZUNA_TOOL_CALLS}")
    print(f"Real Adzuna HTTP attempts (incl. retries): {tools.API_CALL_COUNT}")


if __name__ == "__main__":
    main()
