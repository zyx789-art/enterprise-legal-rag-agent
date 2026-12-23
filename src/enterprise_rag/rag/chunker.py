"""Legal & policy-aware hierarchical text chunker with citation metadata."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ARTICLE_PATTERN = re.compile(r"(?=(?:^|\n)\s*(?:第[零一二三四五六七八九十百千万\d]+条|#{1,3}\s+))")


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    section: str
    content: str

    def to_metadata(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "category": self.category,
            "section": self.section,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_section_header(block: str) -> str:
    first_line = block.strip().splitlines()[0] if block.strip() else ""
    m = re.match(r"^(第[零一二三四五六七八九十百千万\d]+条|#{1,3}\s+[^\n]{1,40})", first_line.strip())
    if m:
        return m.group(1).strip("# ").strip()
    return "正文"


def _sliding_window_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    step = max(1, chunk_size - chunk_overlap)
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start += step
    return chunks


def chunk_document(
    doc_id: str,
    title: str,
    content: str,
    category: str = "企业制度",
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[TextChunk]:
    """Split a legal/policy document along article/heading boundaries first, then window-split."""
    raw_blocks = [b.strip() for b in ARTICLE_PATTERN.split(content.strip()) if b.strip()]
    if not raw_blocks:
        return []

    # Merge short consecutive blocks up to chunk_size to preserve legal context
    merged_blocks: list[tuple[str, str]] = []
    buf_section = _extract_section_header(raw_blocks[0])
    buf_text = ""

    for block in raw_blocks:
        section = _extract_section_header(block)
        if not buf_text:
            buf_section = section
            buf_text = block
        elif len(buf_text) + len(block) + 1 <= chunk_size:
            buf_text = f"{buf_text}\n{block}"
        else:
            merged_blocks.append((buf_section, buf_text))
            buf_section = section
            buf_text = block
    if buf_text:
        merged_blocks.append((buf_section, buf_text))

    results: list[TextChunk] = []
    idx = 0
    for section, block_text in merged_blocks:
        for piece in _sliding_window_split(block_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            idx += 1
            results.append(
                TextChunk(
                    chunk_id=f"{doc_id}#c{idx:03d}",
                    doc_id=doc_id,
                    title=title,
                    category=category,
                    section=section,
                    content=piece,
                )
            )
    return results


def parse_uploaded_file(file_path: Path) -> str:
    """Extract text from PDF, Markdown, or TXT files."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        import fitz  # PyMuPDF

        doc = fitz.open(file_path)
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n".join(pages).strip()
    return file_path.read_text(encoding="utf-8", errors="ignore").strip()
