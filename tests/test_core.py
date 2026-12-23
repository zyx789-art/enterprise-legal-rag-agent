"""Unit tests for chunking, hybrid RRF fusion, citation/refusal guard, SQLite memory, and FastAPI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from enterprise_rag.agents.graph import EnterpriseRAGAgentGraph, extract_cited_indices
from enterprise_rag.agents.memory import SQLiteSessionStore
from enterprise_rag.api.server import create_app
from enterprise_rag.config import Settings
from enterprise_rag.data.dataset_builder import STARTER_ENTERPRISE_DOCS, build_dataset_files
from enterprise_rag.rag.chunker import chunk_document
from enterprise_rag.rag.retriever import RetrievedChunk, reciprocal_rank_fusion


class FakeLLM:
    def __init__(self, reply: str = "依据劳动合同法规定，三年期合同试用期最长6个月 [1]。") -> None:
        self.reply = reply

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        return self.reply


class FakeRetriever:
    def __init__(self, hits: list[RetrievedChunk]) -> None:
        self._hits = hits
        self._docs = [
            {"doc_id": "corp_labor_001", "title": "劳动合同法摘编", "category": "劳动用工合规", "chunk_count": 2}
        ]

    def retrieve(self, queries: list[str], **kwargs: Any) -> list[RetrievedChunk]:
        return self._hits

    def list_documents(self) -> list[dict[str, Any]]:
        return self._docs

    def add_chunks(self, chunks: list[Any]) -> int:
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        return 1 if doc_id == "corp_labor_001" else 0


def test_legal_article_chunking() -> None:
    doc = STARTER_ENTERPRISE_DOCS[0]
    chunks = chunk_document(
        doc_id=doc["doc_id"],
        title=doc["title"],
        content=doc["content"],
        category=doc["category"],
        chunk_size=180,
        chunk_overlap=30,
    )
    assert len(chunks) >= 2
    assert all(c.doc_id == "corp_labor_001" for c in chunks)
    assert any("第" in c.section for c in chunks)


def test_reciprocal_rank_fusion() -> None:
    c1 = RetrievedChunk("c1", "d1", "T1", "C1", "第一条", "内容1", vector_score=0.9)
    c2 = RetrievedChunk("c2", "d2", "T2", "C2", "第二条", "内容2", vector_score=0.7)
    c2_bm25 = RetrievedChunk("c2", "d2", "T2", "C2", "第二条", "内容2", bm25_score=8.5)
    c3_bm25 = RetrievedChunk("c3", "d3", "T3", "C3", "第三条", "内容3", bm25_score=5.0)

    fused = reciprocal_rank_fusion([c1, c2], [c2_bm25, c3_bm25], rrf_k=60)
    # c2 appears in both rankings, so it should rank first
    assert fused[0].chunk_id == "c2"
    assert fused[0].bm25_score == 8.5


def test_extract_cited_indices() -> None:
    assert extract_cited_indices("根据[1]和[2]，不可超过[1]以及[99]。", max_idx=3) == [1, 2]


def test_dataset_builder_starter(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    stats = build_dataset_files(corpus_path, eval_path, source="starter")
    assert stats["corpus_docs"] == len(STARTER_ENTERPRISE_DOCS)
    assert stats["ood_samples"] >= 5
    assert corpus_path.exists() and eval_path.exists()


def test_multi_agent_approve_and_refuse(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma",
        bm25_index_path=tmp_path / "bm25.pkl",
        session_db_path=tmp_path / "sessions.db",
    )
    store = SQLiteSessionStore(settings.session_db_path)

    high_hit = RetrievedChunk(
        "corp_labor_001#c001",
        "corp_labor_001",
        "劳动合同法摘编",
        "劳动用工合规",
        "第十九条",
        "三年以上固定期限劳动合同试用期不得超过六个月。",
        rerank_score=0.92,
    )
    graph_ok = EnterpriseRAGAgentGraph(
        retriever=FakeRetriever([high_hit]),  # type: ignore[arg-type]
        llm=FakeLLM(),  # type: ignore[arg-type]
        session_store=store,
        settings=settings,
    )
    res_ok = graph_ok.run("三年期合同试用期最长多久？", session_id="s1")
    assert res_ok["refused"] is False
    assert len(res_ok["citations"]) == 1
    assert res_ok["citations"][0]["doc_id"] == "corp_labor_001"
    assert len(store.get_history("s1")) == 2

    # Low-score hit should trigger refusal guard
    low_hit = RetrievedChunk(
        "corp_labor_001#c001",
        "corp_labor_001",
        "劳动合同法摘编",
        "劳动用工合规",
        "第十九条",
        "无关内容",
        rerank_score=0.05,
    )
    graph_refuse = EnterpriseRAGAgentGraph(
        retriever=FakeRetriever([low_hit]),  # type: ignore[arg-type]
        llm=FakeLLM(),  # type: ignore[arg-type]
        session_store=store,
        settings=settings,
    )
    res_ref = graph_refuse.run("2026年NBA总决赛FMVP是谁？", session_id="s2", refusal_threshold=0.25)
    assert res_ref["refused"] is True
    assert res_ref["citations"] == []


def test_fastapi_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma",
        bm25_index_path=tmp_path / "bm25.pkl",
        session_db_path=tmp_path / "sessions.db",
    )
    store = SQLiteSessionStore(settings.session_db_path)
    hit = RetrievedChunk(
        "corp_labor_001#c001",
        "corp_labor_001",
        "劳动合同法摘编",
        "劳动用工合规",
        "第十九条",
        "三年以上固定期限劳动合同试用期不得超过六个月。",
        rerank_score=0.88,
    )
    graph = EnterpriseRAGAgentGraph(
        retriever=FakeRetriever([hit]),  # type: ignore[arg-type]
        llm=FakeLLM(),  # type: ignore[arg-type]
        session_store=store,
        settings=settings,
    )
    app = create_app(agent_graph=graph, settings=settings)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_chat = client.post("/api/chat", json={"session_id": "api_s1", "question": "试用期最长多久？"})
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert body["refused"] is False
    assert len(body["citations"]) == 1
    assert len(body["trace"]) >= 3
