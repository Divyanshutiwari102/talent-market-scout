"""Minimal web UI: streamlit run app.py"""
import json
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from src.scout.graph import build_graph
from src.scout.main import make_run_id

st.title("Talent Market Scout")


def run(payload):
    with st.spinner("Scouting the market..."):
        try:
            st.session_state.graph.invoke(payload, st.session_state.config)
        except Exception as exc:
            st.error(f"The run failed: {exc}. Check your .env keys and try again.")


left, right = st.columns(2)
role = left.text_input("Job title", placeholder="Data Analyst")
location = right.text_input("Location", placeholder="Bangalore")
if st.button("Create brief"):
    if not (role.strip() or location.strip()):
        st.warning("Enter a job title or a location.")
        st.stop()
    # A blank box is left out, so the agent asks for it.
    request = ", ".join(x.strip() for x in (role, location) if x.strip())
    run_id = make_run_id()
    st.session_state.graph = build_graph()  # holds the checkpointer for this run
    st.session_state.config = {"configurable": {"thread_id": run_id}}
    run({"request": {"raw": request}, "run_notes": [], "run_id": run_id})

if "graph" in st.session_state:
    snap = st.session_state.graph.get_state(st.session_state.config)
    pauses = [i for t in snap.tasks for i in t.interrupts]
    if pauses:
        with st.form("clarify"):
            answers = [st.text_input(q["question"]) for q in pauses[0].value["questions"]]
            if st.form_submit_button("Continue"):
                run(Command(resume=answers))
                st.rerun()
    elif snap.values.get("output_paths", {}).get("md"):
        markdown = Path(snap.values["output_paths"]["md"]).read_text(encoding="utf-8")
        st.markdown(markdown)
        st.download_button("Download Markdown", markdown, "brief.md")
        st.download_button(
            "Download JSON", json.dumps(snap.values["brief"], indent=2), "brief.json"
        )
