from __future__ import annotations

"""Module 2: Hybrid Search — BM25 (Vietnamese) + Dense + RRF."""

import os, sys
import re
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from config import (QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME, EMBEDDING_MODEL,
                    EMBEDDING_DIM, BM25_TOP_K, DENSE_TOP_K, HYBRID_TOP_K)


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    method: str  # "bm25", "dense", "hybrid"


def segment_vietnamese(text: str) -> str:
    """Segment Vietnamese text into words."""
    # Lightweight default keeps tests fast and avoids heavy model init.
    # Set USE_UNDERTHESEA=1 if you want to try the library-backed tokenizer.
    if os.getenv("USE_UNDERTHESEA", "0") == "1":
        try:
            from underthesea import word_tokenize

            segmented = word_tokenize(text, format="text")
            text = segmented.replace("_", " ")
        except Exception:
            pass

    text = text.lower()
    text = re.sub(r"[_]", " ", text)
    text = re.sub(r"[^\w\sÀ-ỹ]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class BM25Search:
    def __init__(self):
        self.corpus_tokens = []
        self.documents = []
        self.bm25 = None

    def index(self, chunks: list[dict]) -> None:
        """Build BM25 index from chunks."""
        self.documents = chunks or []
        self.corpus_tokens = [
            segment_vietnamese(chunk.get("text", "")).split()
            for chunk in self.documents
        ]

        try:
            from rank_bm25 import BM25Okapi

            self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None
        except Exception:
            self.bm25 = None

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[SearchResult]:
        """Search using BM25."""
        if not self.documents:
            return []

        tokenized_query = segment_vietnamese(query).split()

        if self.bm25 is not None:
            scores = self.bm25.get_scores(tokenized_query)
        else:
            # Fallback đơn giản nếu rank_bm25 không sẵn sàng.
            query_terms = set(tokenized_query)
            scores = []
            for tokens in self.corpus_tokens:
                token_set = set(tokens)
                scores.append(float(len(query_terms & token_set)))

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for i in top_indices:
            if scores[i] <= 0:
                continue
            doc = self.documents[i]
            results.append(
                SearchResult(
                    text=doc.get("text", ""),
                    score=float(scores[i]),
                    metadata=doc.get("metadata", {}),
                    method="bm25",
                )
            )
        return results


class DenseSearch:
    def __init__(self):
        try:
            from qdrant_client import QdrantClient
            self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        except Exception:
            self.client = None
        self._encoder = None
        self._memory_chunks: list[dict] = []
        self._memory_vectors = []

    def _get_encoder(self):
        if self._encoder is None:
            if os.getenv("USE_BGE_M3", "0") == "1":
                from sentence_transformers import SentenceTransformer
                self._encoder = SentenceTransformer(EMBEDDING_MODEL)
            else:
                import numpy as np
                import hashlib

                class _FallbackEncoder:
                    dim = EMBEDDING_DIM

                    def encode(self_inner, texts, show_progress_bar: bool = False):
                        if isinstance(texts, str):
                            texts_list = [texts]
                        else:
                            texts_list = list(texts)
                        vectors = []
                        for text in texts_list:
                            vec = np.zeros(EMBEDDING_DIM, dtype=float)
                            for token in re.findall(r"\w+", text.lower(), flags=re.UNICODE):
                                digest = hashlib.md5(token.encode("utf-8")).hexdigest()
                                idx = int(digest[:8], 16) % EMBEDDING_DIM
                                vec[idx] += 1.0
                            norm = np.linalg.norm(vec) or 1.0
                            vectors.append(vec / norm)
                        return np.array(vectors)

                self._encoder = _FallbackEncoder()
        return self._encoder

    def index(self, chunks: list[dict], collection: str = COLLECTION_NAME) -> None:
        """Index chunks into Qdrant."""
        try:
            texts = [c.get("text", "") for c in chunks]
            if not texts:
                return
            vectors = self._get_encoder().encode(texts, show_progress_bar=False)
            self._memory_chunks = list(chunks)
            self._memory_vectors = [v for v in vectors]

            if self.client is not None and os.getenv("USE_QDRANT", "0") == "1":
                from qdrant_client.models import Distance, VectorParams, PointStruct
                self.client.recreate_collection(
                    collection_name=collection,
                    vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
                )
                points = []
                for i, (vec, chunk) in enumerate(zip(vectors, chunks)):
                    payload = {**chunk.get("metadata", {}), "text": chunk.get("text", "")}
                    points.append(PointStruct(id=i, vector=vec.tolist(), payload=payload))
                self.client.upsert(collection_name=collection, points=points)
        except Exception as e:
            print(f"    Dense indexing skipped: {e}")

    def search(self, query: str, top_k: int = DENSE_TOP_K, collection: str = COLLECTION_NAME) -> list[SearchResult]:
        """Search using dense vectors."""
        try:
            query_vector = self._get_encoder().encode(query).tolist()
            results = []

            if self._memory_vectors:
                import numpy as np

                q = np.array(query_vector, dtype=float)
                scored = []
                for chunk, vec in zip(self._memory_chunks, self._memory_vectors):
                    v = np.array(vec, dtype=float)
                    score = float(np.dot(q, v) / ((np.linalg.norm(q) * np.linalg.norm(v)) + 1e-9))
                    scored.append((score, chunk))
                for score, chunk in sorted(scored, key=lambda x: x[0], reverse=True)[:top_k]:
                    if score <= 0:
                        continue
                    results.append(
                        SearchResult(
                            text=chunk.get("text", ""),
                            score=score,
                            metadata=chunk.get("metadata", {}),
                            method="dense",
                        )
                    )
                if results:
                    return results

            if self.client is not None and os.getenv("USE_QDRANT", "0") == "1":
                response = self.client.query_points(collection_name=collection, query=query_vector, limit=top_k)
                points = getattr(response, "points", response)
                for pt in points or []:
                    payload = getattr(pt, "payload", {}) or {}
                    results.append(
                        SearchResult(
                            text=payload.get("text", ""),
                            score=float(getattr(pt, "score", 0.0)),
                            metadata=payload,
                            method="dense",
                        )
                    )
            return results
        except Exception as e:
            print(f"    Dense search skipped: {e}")
            return []


def reciprocal_rank_fusion(results_list: list[list[SearchResult]], k: int = 60,
                           top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
    """Merge ranked lists using RRF: score(d) = Σ 1/(k + rank)."""
    rrf_scores: dict[str, dict[str, object]] = {}
    for result_list in results_list:
        for rank, result in enumerate(result_list):
            if result.text not in rrf_scores:
                rrf_scores[result.text] = {"score": 0.0, "result": result}
            rrf_scores[result.text]["score"] = float(rrf_scores[result.text]["score"]) + 1.0 / (k + rank + 1)

    merged = sorted(rrf_scores.values(), key=lambda item: float(item["score"]), reverse=True)[:top_k]
    output: list[SearchResult] = []
    for item in merged:
        result = item["result"]
        output.append(
            SearchResult(
                text=result.text,
                score=float(item["score"]),
                metadata=result.metadata,
                method="hybrid",
            )
        )
    return output


class HybridSearch:
    """Combines BM25 + Dense + RRF. (Đã implement sẵn — dùng classes ở trên)"""
    def __init__(self):
        self.bm25 = BM25Search()
        self.dense = DenseSearch()

    def index(self, chunks: list[dict]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def search(self, query: str, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
        bm25_results = self.bm25.search(query, top_k=BM25_TOP_K)
        dense_results = self.dense.search(query, top_k=DENSE_TOP_K)
        return reciprocal_rank_fusion([bm25_results, dense_results], top_k=top_k)


if __name__ == "__main__":
    print(f"Original:  Nhân viên được nghỉ phép năm")
    print(f"Segmented: {segment_vietnamese('Nhân viên được nghỉ phép năm')}")
