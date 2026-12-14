"""Gemini model factory.

Reads the model name from ``.env`` (``GEMINI_MODEL``, falls back to
``GOOGLE_API_KEY`` / ``GEMINI_API_KEY`` via ``python-dotenv`` in tools.py).
Exposes call counters so main.py can report real LLM and tool usage.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Module-level counters (reset per run in main.py)
GEMINI_CALLS = 0
ADZUNA_TOOL_CALLS = 0


def reset_counters() -> None:
    global GEMINI_CALLS, ADZUNA_TOOL_CALLS
    GEMINI_CALLS = 0
    ADZUNA_TOOL_CALLS = 0


class _CountingLLM:
    """Wraps a LangChain runnable and counts every real ``invoke`` call."""

    def __init__(self, real: Any):
        self._real = real

    def invoke(self, *args, **kwargs):
        global GEMINI_CALLS
        GEMINI_CALLS += 1
        return self._real.invoke(*args, **kwargs)


def get_llm(
    tools: Optional[list[Any]] = None,
    structured: Optional[Any] = None,
) -> _CountingLLM:
    """Build a Gemini chat model.

    Model name is read from ``.env`` (``GEMINI_MODEL``). Optionally binds
    LangChain tools and/or requests Pydantic structured output (json_schema).
    Returns a counting wrapper around the runnable.
    """
    model_name = os.getenv("GEMINI_MODEL")
    if not model_name:
        raise RuntimeError(
            "GEMINI_MODEL is not set in .env — set it (e.g. GEMINI_MODEL=gemini-2.5-flash) "
            "and retry. No fallback model is used."
        )
    llm = ChatGoogleGenerativeAI(model=model_name)
    if tools:
        llm = llm.bind_tools(tools)
    if structured is not None:
        llm = llm.with_structured_output(schema=structured, method="json_schema")
    # Retry transient errors and malformed structured output.
    return _CountingLLM(llm.with_retry(stop_after_attempt=3))


def count_adzuna_tool_call() -> None:
    """Called by nodes.py each time the Adzuna tool is really invoked."""
    global ADZUNA_TOOL_CALLS
    ADZUNA_TOOL_CALLS += 1
