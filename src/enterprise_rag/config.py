"""Centralized application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (OpenAI-compatible; defaults to local Ollama)
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1536
    llm_context_window: int = 32768
    llm_num_gpu: int | None = None

    # Embedding & Reranker (CPU by default on 6GB GPU laptops to avoid VRAM OOM with Ollama)
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "cpu"
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"
    use_reranker: bool = True

    # Retrieval & Guardrails
    retrieval_mode: Literal["naive", "hybrid"] = "hybrid"
    chunk_size: int = 500
    chunk_overlap: int = 80
    vector_top_k: int = 8
    bm25_top_k: int = 8
    rerank_top_k: int = 5
    rrf_k: int = 60
    refusal_score_threshold: float = 0.25

    # Paths & Server
    data_dir: Path = Path("data")
    chroma_dir: Path = Path("data/index/chroma_db")
    bm25_index_path: Path = Path("data/index/bm25_index.pkl")
    session_db_path: Path = Path("data/sessions/chat_history.db")
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    def ensure_dirs(self) -> None:
        for path in [
            self.data_dir / "raw",
            self.data_dir / "processed",
            self.data_dir / "eval",
            self.data_dir / "uploads",
            self.chroma_dir,
            self.bm25_index_path.parent,
            self.session_db_path.parent,
        ]:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
