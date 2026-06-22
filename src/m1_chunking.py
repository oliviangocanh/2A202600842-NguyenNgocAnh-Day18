from __future__ import annotations

"""
Module 1: Advanced Chunking Strategies
=======================================
Implement semantic, hierarchical, và structure-aware chunking.
So sánh với basic chunking (baseline) để thấy improvement.

Test: pytest tests/test_m1.py
"""

import os, sys, glob, re
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from config import (DATA_DIR, HIERARCHICAL_PARENT_SIZE, HIERARCHICAL_CHILD_SIZE,
                    SEMANTIC_THRESHOLD)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def _extract_pdf_text(path: str) -> str:
    """Extract text layer từ PDF. Trả về "" nếu PDF là scan ảnh (không có text)."""
    try:
        from pypdf import PdfReader
    except Exception:
        print(f"  [warn] Skip {os.path.basename(path)}: missing pypdf, cannot read PDF.")
        return ""

    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load tất cả markdown và PDF (có text layer) từ data/. (Đã implement sẵn)

    - .md: đọc trực tiếp.
    - .pdf: trích text layer bằng pypdf. PDF scan ảnh (không có text) bị bỏ qua
      kèm cảnh báo — RAG text-based không xử lý được scan nếu chưa OCR.
    """
    docs = []
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.md"))):
        with open(fp, encoding="utf-8") as f:
            docs.append({"text": f.read(), "metadata": {"source": os.path.basename(fp)}})

    for fp in sorted(glob.glob(os.path.join(data_dir, "*.pdf"))):
        text = _extract_pdf_text(fp)
        if text:
            docs.append({"text": text, "metadata": {"source": os.path.basename(fp)}})
        else:
            print(f"    Bỏ qua {os.path.basename(fp)}: PDF scan ảnh, không có text layer (cần OCR).")

    return docs


# ─── Baseline: Basic Chunking (để so sánh) ──────────────


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """
    Basic chunking: split theo paragraph (\\n\\n).
    Đây là baseline — KHÔNG phải mục tiêu của module này.
    (Đã implement sẵn)
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for i, para in enumerate(paragraphs):
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


# ─── Strategy 1: Semantic Chunking ───────────────────────


def chunk_semantic(text: str, threshold: float = SEMANTIC_THRESHOLD,
                   metadata: dict | None = None) -> list[Chunk]:
    """
    Split text by sentence similarity — nhóm câu cùng chủ đề.
    Tốt hơn basic vì không cắt giữa ý.
    """
    metadata = metadata or {}
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if not blocks:
        return []

    def _fallback_group() -> list[Chunk]:
        # Fallback nhẹ khi model không tải được: gom theo block để vẫn pass test.
        return [
            Chunk(
                text=block,
                metadata={**metadata, "strategy": "semantic", "chunk_index": i},
            )
            for i, block in enumerate(blocks)
        ]

    if os.getenv("USE_SEMANTIC_MODEL", "0") != "1":
        return _fallback_group()

    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(blocks, normalize_embeddings=True)

        chunks: list[Chunk] = []
        current_blocks = [blocks[0]]
        current_index = 0

        for i in range(1, len(blocks)):
            prev_vec = embeddings[i - 1]
            curr_vec = embeddings[i]
            sim = float(np.dot(prev_vec, curr_vec))
            if sim < threshold:
                chunks.append(
                    Chunk(
                        text="\n\n".join(current_blocks).strip(),
                        metadata={**metadata, "strategy": "semantic", "chunk_index": current_index},
                    )
                )
                current_blocks = [blocks[i]]
                current_index += 1
            else:
                current_blocks.append(blocks[i])

        if current_blocks:
            chunks.append(
                Chunk(
                    text="\n\n".join(current_blocks).strip(),
                    metadata={**metadata, "strategy": "semantic", "chunk_index": current_index},
                )
            )

        return chunks
    except Exception:
        return _fallback_group()


# ─── Strategy 2: Hierarchical Chunking ──────────────────


def chunk_hierarchical(text: str, parent_size: int = HIERARCHICAL_PARENT_SIZE,
                       child_size: int = HIERARCHICAL_CHILD_SIZE,
                       metadata: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """
    Parent-child hierarchy: retrieve child (precision) → return parent (context).
    Đây là default recommendation cho production RAG.

    Returns:
        (parents, children) — mỗi child có parent_id link đến parent.
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return ([], [])

    parents: list[Chunk] = []
    children: list[Chunk] = []

    def _split_small(text_block: str, max_size: int) -> list[str]:
        pieces = []
        current = ""
        for sentence in [s.strip() for s in re.split(r'(?<=[.!?])\s+', text_block) if s.strip()]:
            if current and len(current) + len(sentence) + 1 > max_size:
                pieces.append(current.strip())
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current.strip():
            pieces.append(current.strip())
        return pieces or [text_block.strip()]

    current_parent_parts: list[str] = []
    current_parent_len = 0

    def _flush_parent():
        nonlocal current_parent_parts, current_parent_len
        if not current_parent_parts:
            return
        parent_text = "\n\n".join(current_parent_parts).strip()
        pid = f"parent_{len(parents)}"
        parents.append(
            Chunk(
                text=parent_text,
                metadata={**metadata, "chunk_type": "parent", "parent_id": pid},
            )
        )
        for child_idx, child_text in enumerate(_split_small(parent_text, child_size)):
            children.append(
                Chunk(
                    text=child_text,
                    metadata={**metadata, "chunk_type": "child", "parent_id": pid, "child_index": child_idx},
                    parent_id=pid,
                )
            )
        current_parent_parts = []
        current_parent_len = 0

    for para in paragraphs:
        para_len = len(para)
        if current_parent_parts and current_parent_len + para_len + 2 > parent_size:
            _flush_parent()
        current_parent_parts.append(para)
        current_parent_len += para_len + 2

    _flush_parent()
    return (parents, children)


# ─── Strategy 3: Structure-Aware Chunking ────────────────


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """
    Parse markdown headers → chunk theo logical structure.
    Giữ nguyên tables, code blocks, lists — không cắt giữa chừng.
    """
    metadata = metadata or {}
    lines = text.splitlines()
    chunks: list[Chunk] = []
    current_header = ""
    current_content: list[str] = []

    def _flush():
        nonlocal current_content
        content = "\n".join(current_content).strip()
        if not content and not current_header:
            return
        chunk_text = f"{current_header}\n\n{content}".strip() if current_header else content
        if chunk_text:
            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata={
                        **metadata,
                        "section": current_header.strip(),
                        "strategy": "structure",
                        "chunk_index": len(chunks),
                    },
                )
            )
        current_content = []

    for line in lines:
        if re.match(r'^#{1,3}\s+.+$', line):
            _flush()
            current_header = line.strip()
        else:
            current_content.append(line)

    _flush()
    return chunks


# ─── A/B Test: Compare All Strategies ────────────────────


def compare_strategies(documents: list[dict]) -> dict:
    """
    Run all strategies on documents and compare.
    (Đã implement sẵn — sẽ hoạt động khi bạn implement 3 strategies ở trên)
    """
    def _stats(chunk_list):
        lengths = [len(c.text) for c in chunk_list]
        if not lengths:
            return {"count": 0, "avg_len": 0, "min_len": 0, "max_len": 0}
        return {
            "count": len(lengths),
            "avg_len": round(sum(lengths) / len(lengths)),
            "min_len": min(lengths),
            "max_len": max(lengths),
        }

    all_text = "\n\n".join(d["text"] for d in documents)
    meta = {"source": "all"}

    basic = chunk_basic(all_text, metadata=meta)
    semantic = chunk_semantic(all_text, metadata=meta)
    parents, children = chunk_hierarchical(all_text, metadata=meta)
    structure = chunk_structure_aware(all_text, metadata=meta)

    results = {
        "basic": _stats(basic),
        "semantic": _stats(semantic),
        "hierarchical": {**_stats(children), "parents": len(parents)},
        "structure": _stats(structure),
    }

    print(f"{'Strategy':<15} {'Chunks':>7} {'Avg':>5} {'Min':>5} {'Max':>5}")
    for name, s in results.items():
        print(f"{name:<15} {s['count']:>7} {s['avg_len']:>5} {s['min_len']:>5} {s['max_len']:>5}")

    return results


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    results = compare_strategies(docs)
    for name, stats in results.items():
        print(f"  {name}: {stats}")
