"""Hybrid RAG Retriever: ChromaDB Vector + jieba BM25 + RRF Fusion + Cross-Encoder Reranker."""

from __future__ import annotations

import math
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chromadb
import jieba
from rank_bm25 import BM25Okapi

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.rag.chunker import TextChunk


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    section: str
    content: str
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None

    @property
    def final_score(self) -> float:
        if self.rerank_score is not None:
            return self.rerank_score
        if self.rrf_score > 0:
            return self.rrf_score
        return self.vector_score

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["final_score"] = self.final_score
        return d


def tokenize_zh(text: str) -> list[str]:
    """Chinese-friendly tokenizer for BM25."""
    return [tok.strip().lower() for tok in jieba.cut(text) if tok.strip()]


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Combine dense vector and sparse BM25 rankings using Reciprocal Rank Fusion."""
    merged: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(vector_results, start=1):
        merged[item.chunk_id] = item
        merged[item.chunk_id].rrf_score += 1.0 / (rrf_k + rank)

    for rank, item in enumerate(bm25_results, start=1):
        if item.chunk_id not in merged:
            merged[item.chunk_id] = item
        else:
            merged[item.chunk_id].bm25_score = item.bm25_score
        merged[item.chunk_id].rrf_score += 1.0 / (rrf_k + rank)

    ranked = sorted(merged.values(), key=lambda x: x.rrf_score, reverse=True)
    return ranked


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class HybridRetriever:
    """Manages ChromaDB dense index, BM25 sparse index, and optional Cross-Encoder reranker."""

    COLLECTION_NAME = "enterprise_legal_kb"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self._embedder = None
        self._reranker = None

        self._chroma_client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        # In-memory BM25 cache persisted to disk via pickle
        self._bm25_chunks: list[dict[str, Any]] = []
        self._bm25_tokens: list[list[str]] = []
        self._bm25_model: BM25Okapi | None = None
        self._load_bm25()

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(
                self.settings.embedding_model,
                device=self.settings.embedding_device,
            )
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(
                self.settings.reranker_model,
                device=self.settings.reranker_device,
            )
        return self._reranker

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def _save_bm25(self) -> None:
        payload = {
            "chunks": self._bm25_chunks,
            "tokens": self._bm25_tokens,
        }
        with self.settings.bm25_index_path.open("wb") as f:
            pickle.dump(payload, f)

    def _load_bm25(self) -> None:
        path: Path = self.settings.bm25_index_path
        if not path.exists():
            return
        with path.open("rb") as f:
            payload = pickle.load(f)
        self._bm25_chunks = payload.get("chunks", [])
        self._bm25_tokens = payload.get("tokens", [])
        if self._bm25_tokens:
            self._bm25_model = BM25Okapi(self._bm25_tokens)

    def add_chunks(self, chunks: list[TextChunk], batch_size: int = 64) -> int:
        """Index chunks into both ChromaDB and BM25."""
        if not chunks:
            return 0

        existing_ids = {c["chunk_id"] for c in self._bm25_chunks}
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.content for c in batch]
            embeddings = self._embed_texts(texts)
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=texts,
                metadatas=[c.to_metadata() for c in batch],
                embeddings=embeddings,
            )

        for chunk in chunks:
            if chunk.chunk_id in existing_ids:
                continue
            self._bm25_chunks.append(chunk.to_dict())
            self._bm25_tokens.append(tokenize_zh(f"{chunk.title} {chunk.section} {chunk.content}"))
            existing_ids.add(chunk.chunk_id)

        if self._bm25_tokens:
            self._bm25_model = BM25Okapi(self._bm25_tokens)
            self._save_bm25()
        return len(chunks)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return unique indexed documents and their chunk counts."""
        docs: dict[str, dict[str, Any]] = {}
        for c in self._bm25_chunks:
            doc_id = c["doc_id"]
            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "title": c.get("title", doc_id),
                    "category": c.get("category", "未分类"),
                    "chunk_count": 0,
                }
            docs[doc_id]["chunk_count"] += 1
        return list(docs.values())

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id from both ChromaDB and BM25."""
        to_remove = [c["chunk_id"] for c in self._bm25_chunks if c["doc_id"] == doc_id]
        if to_remove:
            self._collection.delete(ids=to_remove)
        kept = [(c, t) for c, t in zip(self._bm25_chunks, self._bm25_tokens) if c["doc_id"] != doc_id]
        self._bm25_chunks = [x[0] for x in kept]
        self._bm25_tokens = [x[1] for x in kept]
        self._bm25_model = BM25Okapi(self._bm25_tokens) if self._bm25_tokens else None
        self._save_bm25()
        return len(to_remove)

    def reset(self) -> None:
        """Clear all indexed documents."""
        self._chroma_client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25_chunks = []
        self._bm25_tokens = []
        self._bm25_model = None
        if self.settings.bm25_index_path.exists():
            self.settings.bm25_index_path.unlink()

    def _vector_search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if self._collection.count() == 0:
            return []
        q_emb = self._embed_texts([query])
        res = self._collection.query(
            query_embeddings=q_emb,
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        items: list[RetrievedChunk] = []
        for doc, meta, dist in zip(docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity
            sim = max(0.0, 1.0 - float(dist))
            items.append(
                RetrievedChunk(
                    chunk_id=meta["chunk_id"],
                    doc_id=meta["doc_id"],
                    title=meta.get("title", ""),
                    category=meta.get("category", ""),
                    section=meta.get("section", "正文"),
                    content=doc,
                    vector_score=round(sim, 4),
                )
            )
        return items

    def _bm25_search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not self._bm25_model or not self._bm25_chunks:
            return []
        tokens = tokenize_zh(query)
        if not tokens:
            return []
        scores = self._bm25_model.get_scores(tokens)
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        items: list[RetrievedChunk] = []
        for idx in ranked_idx:
            score = float(scores[idx])
            if score <= 0:
                continue
            c = self._bm25_chunks[idx]
            items.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    title=c.get("title", ""),
                    category=c.get("category", ""),
                    section=c.get("section", "正文"),
                    content=c["content"],
                    bm25_score=round(score, 4),
                )
            )
        return items

    def retrieve(
        self,
        queries: list[str],
        mode: str | None = None,
        use_reranker: bool | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks for one or multiple rewritten queries."""
        active_mode = mode or self.settings.retrieval_mode
        active_rerank = self.settings.use_reranker if use_reranker is None else use_reranker
        final_k = top_k or self.settings.rerank_top_k

        pool: dict[str, RetrievedChunk] = {}
        for q in queries:
            vec_hits = self._vector_search(q, self.settings.vector_top_k)
            if active_mode == "naive":
                candidates = vec_hits
            else:
                bm25_hits = self._bm25_search(q, self.settings.bm25_top_k)
                candidates = reciprocal_rank_fusion(vec_hits, bm25_hits, rrf_k=self.settings.rrf_k)

            for item in candidates:
                if item.chunk_id not in pool or item.final_score > pool[item.chunk_id].final_score:
                    pool[item.chunk_id] = item

        ranked = sorted(pool.values(), key=lambda x: x.final_score, reverse=True)
        if not ranked:
            return []

        if active_rerank:
            primary_query = queries[0]
            top_candidates = ranked[: max(final_k * 2, 10)]
            pairs = [
                (primary_query, f"《{item.title}》{item.section}\n{item.content}")
                for item in top_candidates
            ]
            raw_scores = self.reranker.predict(pairs)
            for item, raw_s in zip(top_candidates, raw_scores):
                val = float(raw_s)
                # sentence-transformers >=3 applies Sigmoid internally for 1-logit CrossEncoders;
                # only apply sigmoid if raw logits fall outside [0, 1].
                prob = val if 0.0 <= val <= 1.0 else _sigmoid(val)
                item.rerank_score = round(prob, 4)
            ranked = sorted(top_candidates, key=lambda x: x.rerank_score or 0.0, reverse=True)

        return ranked[:final_k]
