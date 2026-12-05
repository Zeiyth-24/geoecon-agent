from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from src.config import AppSettings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievedCitation:
    """Grounded citation record retrieved from Qdrant hybrid search."""

    citation_key: str
    chunk_id: str
    source: str
    doc_id: str
    title: str
    section: str
    policy_category: str
    parties: str
    year: int | None
    score: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_key": self.citation_key,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "policy_category": self.policy_category,
            "parties": self.parties,
            "year": self.year,
            "score": round(self.score, 4),
            "text": self.text,
        }


class HybridQdrantRetriever:
    """Hybrid dense + BM25 sparse retriever backed by Qdrant Cloud."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_lock = threading.Lock()
        self._qdrant_client: QdrantClient | None = None
        self._dense_model: TextEmbedding | None = None
        self._sparse_model: SparseTextEmbedding | None = None

    def _ensure_initialized(self) -> None:
        if (
            self._qdrant_client is not None
            and self._dense_model is not None
            and self._sparse_model is not None
        ):
            return
        with self._model_lock:
            if self._qdrant_client is None:
                if not self._settings.qdrant_url or not self._settings.qdrant_api_key:
                    raise RuntimeError("QDRANT_URL and QDRANT_API_KEY must be configured")
                self._qdrant_client = QdrantClient(
                    url=self._settings.qdrant_url,
                    api_key=self._settings.qdrant_api_key,
                    timeout=30,
                )
            if self._dense_model is None:
                logger.info("Loading fastembed dense model BAAI/bge-small-en-v1.5")
                self._dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
            if self._sparse_model is None:
                logger.info("Loading fastembed sparse model Qdrant/bm25")
                self._sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

    def search(
        self,
        query: str,
        limit: int = 6,
        source: str | None = None,
        policy_category: str | None = None,
        min_year: int | None = None,
    ) -> list[RetrievedCitation]:
        """Run RRF-fused dense + BM25 search with optional metadata filters."""
        self._ensure_initialized()
        assert self._qdrant_client is not None
        assert self._dense_model is not None
        assert self._sparse_model is not None

        dense_vector = next(iter(self._dense_model.embed([query]))).tolist()
        sparse_raw = next(iter(self._sparse_model.embed([query])))
        sparse_vector = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )

        filter_conditions: list[models.Condition] = []
        if source:
            filter_conditions.append(
                models.FieldCondition(key="source", match=models.MatchValue(value=source))
            )
        if policy_category:
            filter_conditions.append(
                models.FieldCondition(
                    key="policy_category",
                    match=models.MatchValue(value=policy_category),
                )
            )
        if min_year is not None:
            filter_conditions.append(
                models.FieldCondition(
                    key="year",
                    range=models.Range(gte=int(min_year)),
                )
            )

        query_filter = models.Filter(must=filter_conditions) if filter_conditions else None
        prefetch_limit = max(25, limit * 4)

        response = self._qdrant_client.query_points(
            collection_name=self._settings.qdrant_collection,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    filter=query_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_vector,
                    using="bm25",
                    filter=query_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        citations: list[RetrievedCitation] = []
        for idx, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            raw_year = payload.get("year")
            year_val = int(raw_year) if raw_year is not None else None
            citations.append(
                RetrievedCitation(
                    citation_key=f"CIT-{idx}",
                    chunk_id=str(payload.get("chunk_id") or point.id),
                    source=str(payload.get("source") or ""),
                    doc_id=str(payload.get("doc_id") or ""),
                    title=str(payload.get("title") or ""),
                    section=str(payload.get("section") or ""),
                    policy_category=str(payload.get("policy_category") or ""),
                    parties=str(payload.get("parties") or ""),
                    year=year_val,
                    score=float(point.score or 0.0),
                    text=str(payload.get("text") or ""),
                )
            )
        return citations
