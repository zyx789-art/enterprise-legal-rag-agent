"""FastAPI REST API for the Enterprise Legal & Compliance Multi-Agent RAG System."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from enterprise_rag.agents.graph import EnterpriseRAGAgentGraph
from enterprise_rag.config import Settings, get_settings
from enterprise_rag.rag.chunker import chunk_document, parse_uploaded_file


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)
    question: str = Field(..., min_length=1, max_length=4000)
    retrieval_mode: Literal["naive", "hybrid"] | None = None
    use_reranker: bool | None = None
    refusal_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    refused: bool
    guard_reason: str
    citations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    top_score: float


def create_app(
    agent_graph: EnterpriseRAGAgentGraph | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    cfg.ensure_dirs()

    app = FastAPI(
        title="Enterprise Legal & Compliance Multi-Agent RAG API",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state_holder: dict[str, Any] = {"graph": agent_graph}

    def get_graph() -> EnterpriseRAGAgentGraph:
        if state_holder["graph"] is None:
            state_holder["graph"] = EnterpriseRAGAgentGraph(settings=cfg)
        return state_holder["graph"]

    @app.get("/")
    def root() -> dict[str, str]:
        return {"service": "Enterprise Legal & Compliance Multi-Agent RAG API", "docs": "/docs", "health": "/api/health"}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        g = get_graph()
        docs = g.retriever.list_documents()
        return {
            "status": "ok",
            "llm_model": cfg.llm_model,
            "embedding_model": cfg.embedding_model,
            "reranker_model": cfg.reranker_model,
            "indexed_documents": len(docs),
        }

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        g = get_graph()
        try:
            res = g.run(
                question=req.question,
                session_id=req.session_id,
                retrieval_mode=req.retrieval_mode,
                use_reranker=req.use_reranker,
                refusal_threshold=req.refusal_threshold,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"推理服务异常: {exc}") from exc

        return ChatResponse(
            session_id=req.session_id,
            answer=res.get("final_answer", ""),
            refused=bool(res.get("refused", False)),
            guard_reason=str(res.get("guard_reason", "")),
            citations=res.get("citations", []),
            trace=res.get("trace", []),
            top_score=float(res.get("top_score", 0.0)),
        )

    @app.get("/api/docs/list")
    def list_docs() -> dict[str, Any]:
        g = get_graph()
        docs = g.retriever.list_documents()
        return {"count": len(docs), "documents": docs}

    @app.post("/api/docs/upload")
    async def upload_doc(
        file: UploadFile = File(...),
        category: str = Form("企业制度"),
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="文件名不能为空")
        suffix = Path(file.filename).suffix.lower()
        if suffix not in {".pdf", ".md", ".txt"}:
            raise HTTPException(status_code=400, detail="仅支持上传 .pdf / .md / .txt 文件")

        doc_id = f"upload_{uuid.uuid4().hex[:8]}"
        save_path = cfg.data_dir / "uploads" / f"{doc_id}{suffix}"
        content_bytes = await file.read()
        save_path.write_bytes(content_bytes)

        text = parse_uploaded_file(save_path)
        if not text:
            raise HTTPException(status_code=400, detail="文件内容为空或无法解析")

        chunks = chunk_document(
            doc_id=doc_id,
            title=Path(file.filename).stem,
            content=text,
            category=category,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        g = get_graph()
        indexed = g.retriever.add_chunks(chunks)
        return {
            "doc_id": doc_id,
            "title": Path(file.filename).stem,
            "category": category,
            "chunks_indexed": indexed,
        }

    @app.delete("/api/docs/{doc_id}")
    def delete_doc(doc_id: str) -> dict[str, Any]:
        g = get_graph()
        removed = g.retriever.delete_document(doc_id)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"未找到文档 {doc_id}")
        return {"doc_id": doc_id, "chunks_removed": removed}

    @app.get("/api/sessions/{session_id}/history")
    def get_history(session_id: str) -> dict[str, Any]:
        g = get_graph()
        return {"session_id": session_id, "messages": g.session_store.get_history(session_id)}

    @app.delete("/api/sessions/{session_id}")
    def clear_session(session_id: str) -> dict[str, Any]:
        g = get_graph()
        g.session_store.clear_session(session_id)
        return {"session_id": session_id, "cleared": True}

    return app


app = create_app()


def main() -> None:
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "enterprise_rag.api.server:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
