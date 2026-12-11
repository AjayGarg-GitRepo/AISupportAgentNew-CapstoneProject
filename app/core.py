"""LangSmith tracing integration helpers for AI Support Resolution Agent.

IMPORTANT: This is NOT a replacement for the application's original core.py.
The original core.py was not provided. Merge these helpers into that file,
retaining all existing RAG, Gemini, LangGraph, ticket and review logic.

Environment variables (set in Render before process starts):
  LANGSMITH_API_KEY, LANGSMITH_TRACING=true, LANGSMITH_PROJECT
Optional: LANGSMITH_ENDPOINT
Dependency: langsmith
"""

from __future__ import annotations

import logging
import os
from functools import wraps
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., Any])


def tracing_diagnostics() -> dict[str, Any]:
    """Report configuration safely, without exposing API key contents."""
    value = os.getenv("LANGSMITH_TRACING", "").strip().lower()
    return {
        "tracing_enabled": value in {"true", "1", "yes", "on"},
        "api_key_configured": bool(os.getenv("LANGSMITH_API_KEY")),
        "project": os.getenv("LANGSMITH_PROJECT", "default"),
        "endpoint": os.getenv("LANGSMITH_ENDPOINT", "default"),
    }


def trace_workflow(name: str = "AI-Support-LangGraph-Workflow") -> Callable[[F], F]:
    """Decorate an existing synchronous or async workflow without changing its logic.

    Apply to the *actual function called by FastAPI*, not to a dead wrapper.
    LangSmith SDK instrumentation must be installed in the deployed environment.
    """
    from langsmith import traceable

    def decorate(fn: F) -> F:
        return traceable(name=name, run_type="chain")(fn)  # type: ignore[return-value]

    return decorate


def invoke_traced_graph(graph: Any, state: Any, *, config: dict | None = None) -> Any:
    """Invoke an existing compiled LangGraph graph under a named parent trace.

    The graph and state are supplied by the existing application. Pass through
    its existing config to preserve callbacks, thread IDs and checkpointer data.
    """
    from langsmith import traceable

    @traceable(name="AI-Support-LangGraph-Workflow", run_type="chain")
    def _run(input_state: Any) -> Any:
        if config is None:
            return graph.invoke(input_state)
        return graph.invoke(input_state, config=config)

    return _run(state)


async def ainvoke_traced_graph(
    graph: Any, state: Any, *, config: dict | None = None
) -> Any:
    """Async counterpart for FastAPI routes using graph.ainvoke()."""
    from langsmith import traceable

    @traceable(name="AI-Support-LangGraph-Workflow", run_type="chain")
    async def _run(input_state: Any) -> Any:
        if config is None:
            return await graph.ainvoke(input_state)
        return await graph.ainvoke(input_state, config=config)

    return await _run(state)


def flush_langsmith_traces() -> None:
    """Best-effort flush, useful for short-lived evaluation scripts.

    Long-running Render web services generally do not need per-request flushes.
    """
    try:
        from langsmith import Client

        client = Client()
        flush = getattr(client, "flush", None)
        if callable(flush):
            flush()
    except Exception:
        logger.exception("LangSmith trace flush failed")


# Integration examples (DO NOT execute this module as the application):
#
#   from core import invoke_traced_graph, tracing_diagnostics
#   result = invoke_traced_graph(existing_compiled_graph, existing_state,
#                                config=existing_graph_config)
#
# OR in the original core.py, decorate the real workflow entrypoint:
#
#   @trace_workflow("AI-Support-LangGraph-Workflow")
#   def run_agent(state):
#       return existing_graph.invoke(state)
#
# To trace individual Gemini or Pinecone functions, decorate their existing
# entrypoints with @trace_workflow("Gemini-Answer") or
# @trace_workflow("Pinecone-Retrieval") respectively.
# Do not log raw secrets, authentication tokens or sensitive customer data.
