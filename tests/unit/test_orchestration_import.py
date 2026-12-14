"""Smoke test: LangGraph dependency allows importing the orchestrator."""

from __future__ import annotations


def test_orchestration_run_pipeline_importable():
    from orchestration import build_pipeline_graph, run_pipeline

    assert callable(run_pipeline)
    assert callable(build_pipeline_graph)


def test_langgraph_state_graph_importable():
    from langgraph.graph import END, START, StateGraph

    assert END is not None
    assert START is not None
    assert StateGraph is not None
