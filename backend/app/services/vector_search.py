"""Vector search with MongoDB Atlas Vector Search and cosine similarity fallback."""

from dataclasses import dataclass
import heapq
import logging
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np
from pymongo.errors import OperationFailure

from app.config import Settings, get_settings
from app.database import DatabaseManager, get_db_manager

logger = logging.getLogger(__name__)

SearchMode = Literal["atlas_vector_search", "cosine_similarity_fallback"]

FALLBACK_NOTICE = (
    "Using local cosine similarity fallback because the MongoDB Atlas Vector Search "
    "index is unavailable or still building. Fallback scans filtered chunk embeddings "
    "in Python and is slower than Atlas Vector Search on large document collections."
)


@dataclass
class RetrievedChunk:
    """Chunk retrieved by similarity search with provenance metadata."""

    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float


class VectorSearchService:
    """Retrieves the most relevant PDF chunks using Atlas Vector Search or fallback."""

    def __init__(self, db_manager: DatabaseManager, settings: Settings) -> None:
        self.db = db_manager
        self.settings = settings

    def search(
        self,
        query_embedding: Sequence[float],
        allowed_document_ids: List[str],
        top_k: int,
        min_score: Optional[float] = None,
    ) -> Tuple[List[RetrievedChunk], SearchMode, Optional[str]]:
        """Search chunks restricted strictly to `allowed_document_ids`.

        Returns (chunks, search_mode, fallback_notice).
        """
        if not allowed_document_ids:
            return [], self._current_mode_hint(), None

        threshold = (
            self.settings.min_similarity_score if min_score is None else min_score
        )
        allowed_set = set(allowed_document_ids)

        # Refresh index status if it was previously building.
        if not self.db.vector_index_ready and "BUILDING" in self.db.vector_index_status:
            self.db.refresh_vector_index_status()

        if self.db.vector_index_ready:
            try:
                results = self._atlas_vector_search(
                    query_embedding=query_embedding,
                    allowed_document_ids=allowed_document_ids,
                    top_k=top_k,
                    min_score=threshold,
                    allowed_set=allowed_set,
                )
                return results, "atlas_vector_search", None
            except OperationFailure as exc:
                logger.warning(
                    "Atlas $vectorSearch failed (%s). Falling back to cosine similarity.",
                    exc,
                )
            except Exception as exc:
                logger.warning(
                    "Unexpected error in Atlas $vectorSearch (%s). Falling back to cosine similarity.",
                    exc,
                )

        # Cosine similarity fallback over stored embeddings in MongoDB.
        results = self._cosine_similarity_fallback(
            query_embedding=query_embedding,
            allowed_document_ids=allowed_document_ids,
            top_k=top_k,
            min_score=threshold,
            allowed_set=allowed_set,
        )
        return results, "cosine_similarity_fallback", FALLBACK_NOTICE

    def _current_mode_hint(self) -> SearchMode:
        return (
            "atlas_vector_search"
            if self.db.vector_index_ready
            else "cosine_similarity_fallback"
        )

    def _atlas_vector_search(
        self,
        query_embedding: Sequence[float],
        allowed_document_ids: List[str],
        top_k: int,
        min_score: float,
        allowed_set: set,
    ) -> List[RetrievedChunk]:
        """Run MongoDB Atlas `$vectorSearch` with document-level pre-filtering."""
        chunks_col = self.db.chunks_collection
        num_candidates = max(top_k * 10, 50)

        pipeline = [
            {
                "$vectorSearch": {
                    "index": self.settings.vector_index_name,
                    "path": "embedding",
                    "queryVector": list(query_embedding),
                    "numCandidates": num_candidates,
                    "limit": top_k,
                    "filter": {"document_id": {"$in": allowed_document_ids}},
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "document_id": 1,
                    "filename": 1,
                    "page_number": 1,
                    "chunk_index": 1,
                    "text": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]

        retrieved: List[RetrievedChunk] = []
        for doc in chunks_col.aggregate(pipeline):
            doc_id = doc.get("document_id", "")
            # Defense-in-depth check ensuring deleted/unrelated docs never slip through.
            if doc_id not in allowed_set:
                continue
            score = float(doc.get("score", 0.0))
            if score < min_score:
                continue
            retrieved.append(
                RetrievedChunk(
                    document_id=doc_id,
                    filename=doc.get("filename", "Unknown"),
                    page_number=int(doc.get("page_number", 0)),
                    chunk_index=int(doc.get("chunk_index", 0)),
                    text=doc.get("text", ""),
                    score=round(score, 4),
                )
            )
        return retrieved

    def _cosine_similarity_fallback(
        self,
        query_embedding: Sequence[float],
        allowed_document_ids: List[str],
        top_k: int,
        min_score: float,
        allowed_set: set,
    ) -> List[RetrievedChunk]:
        """Streaming cosine similarity fallback using a bounded min-heap.

        Memory-efficient: processes one MongoDB cursor batch at a time rather than
        loading the entire collection's embeddings into RAM at once.
        """
        chunks_col = self.db.chunks_collection
        query_vec = np.asarray(query_embedding, dtype=np.float32)
        query_norm = float(np.linalg.norm(query_vec))
        if query_norm == 0.0:
            return []
        query_vec = query_vec / query_norm

        projection = {
            "_id": 0,
            "document_id": 1,
            "filename": 1,
            "page_number": 1,
            "chunk_index": 1,
            "text": 1,
            "embedding": 1,
        }
        cursor = chunks_col.find(
            {"document_id": {"$in": allowed_document_ids}},
            projection,
            batch_size=128,
        )

        # Min-heap holding (score, tie_breaker, RetrievedChunk) of max size top_k.
        heap: List[Tuple[float, int, RetrievedChunk]] = []
        counter = 0

        for doc in cursor:
            doc_id = doc.get("document_id", "")
            if doc_id not in allowed_set:
                continue

            raw_embedding = doc.get("embedding")
            if not raw_embedding:
                continue

            emb_vec = np.asarray(raw_embedding, dtype=np.float32)
            emb_norm = float(np.linalg.norm(emb_vec))
            if emb_norm == 0.0 or emb_vec.shape != query_vec.shape:
                continue

            similarity = float(np.dot(query_vec, emb_vec) / emb_norm)
            if similarity < min_score:
                continue

            item = RetrievedChunk(
                document_id=doc_id,
                filename=doc.get("filename", "Unknown"),
                page_number=int(doc.get("page_number", 0)),
                chunk_index=int(doc.get("chunk_index", 0)),
                text=doc.get("text", ""),
                score=round(similarity, 4),
            )

            counter += 1
            if len(heap) < top_k:
                heapq.heappush(heap, (similarity, counter, item))
            elif similarity > heap[0][0]:
                heapq.heapreplace(heap, (similarity, counter, item))

        # Sort highest similarity first.
        heap.sort(key=lambda entry: entry[0], reverse=True)
        return [entry[2] for entry in heap]


_vector_search_service: Optional[VectorSearchService] = None


def get_vector_search_service() -> VectorSearchService:
    """Return the singleton VectorSearchService instance."""
    global _vector_search_service
    if _vector_search_service is None:
        _vector_search_service = VectorSearchService(get_db_manager(), get_settings())
    return _vector_search_service
