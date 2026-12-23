"""CLI: Chunk corpus.jsonl and build ChromaDB + BM25 hybrid index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from enterprise_rag.config import get_settings
from enterprise_rag.rag.chunker import chunk_document
from enterprise_rag.rag.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 ChromaDB 向量索引 + BM25 稀疏索引")
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--reset", action="store_true", help="构建前清空旧索引")
    parser.add_argument("--limit", type=int, default=0, help="仅索引前 N 条（0 表示全部）")
    args = parser.parse_args()

    if not args.corpus.exists():
        raise FileNotFoundError(f"找不到语料文件 {args.corpus}，请先运行 scripts/prepare_data.py")

    settings = get_settings()
    retriever = HybridRetriever(settings)
    if args.reset:
        retriever.reset()
        print("[重置] 已清空旧索引。")

    all_chunks = []
    with args.corpus.open("r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    if args.limit > 0:
        lines = lines[: args.limit]

    for line in tqdm(lines, desc="法条感知分块"):
        rec = json.loads(line)
        chunks = chunk_document(
            doc_id=rec["doc_id"],
            title=rec.get("title", rec["doc_id"]),
            content=rec["content"],
            category=rec.get("category", "法律合规"),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        all_chunks.extend(chunks)

    print(f"[索引] 共生成 {len(all_chunks)} 个文本块，开始写入 ChromaDB 与 BM25...")
    retriever.add_chunks(all_chunks)
    print(f"[完成] 索引构建完成，当前知识库文档数: {len(retriever.list_documents())}")


if __name__ == "__main__":
    main()
