"""Typed state schema for the LangGraph multi-agent RAG workflow."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class AgentState(TypedDict, total=False):
    # Input
    session_id: str
    question: str
    history: list[dict[str, str]]
    retrieval_mode: Literal["naive", "hybrid"]
    use_reranker: bool
    refusal_threshold: float

    # Intermediate multi-agent state
    history_summary: str
    intent: Literal["legal_qa", "chitchat", "out_of_scope"]
    rewritten_queries: list[str]
    retrieved_chunks: list[dict[str, Any]]
    top_score: float
    draft_answer: str
    refused: bool
    guard_reason: str

    # Output & observability
    final_answer: str
    citations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
