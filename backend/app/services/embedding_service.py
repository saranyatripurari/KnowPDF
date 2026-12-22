"""SentenceTransformer embedding generation service (384-dim all-MiniLM-L6-v2).

Loads strictly from local cache when available, and bypasses any stale/expired
HuggingFace OAuth token (`token=False`) when downloading public embedding models.
"""

import logging
import threading
from typing import TYPE_CHECKING, List, Optional

from app.config import Settings, get_settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Lazy, thread-safe wrapper around SentenceTransformer embeddings."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self.expected_dimensions = settings.embedding_dimensions
        self.batch_size = settings.embedding_batch_size
        self._model: Optional["SentenceTransformer"] = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_model(self) -> "SentenceTransformer":
        if self._model is None:
            with self._lock:
                if self._model is None:
                    # Import lazily so FastAPI boots immediately without waiting for PyTorch.
                    from sentence_transformers import SentenceTransformer

                    model = self._load_public_model(SentenceTransformer)
                    actual_dim = model.get_sentence_embedding_dimension()
                    if actual_dim != self.expected_dimensions:
                        logger.warning(
                            "Embedding model '%s' outputs %d dimensions (configured: %d). "
                            "Updating expected dimensions to %d.",
                            self.model_name,
                            actual_dim,
                            self.expected_dimensions,
                            actual_dim,
                        )
                        self.expected_dimensions = actual_dim
                    self._model = model
                    logger.info(
                        "Embedding model '%s' ready (%d dimensions).",
                        self.model_name,
                        actual_dim,
                    )
        return self._model

    def _load_public_model(self, cls):
        """Prefer local cache; fall back to anonymous download (ignoring expired HF tokens)."""
        # 1. Try local cache first — avoids network calls & HuggingFace auth completely.
        try:
            logger.info(
                "Loading embedding model '%s' from local cache...", self.model_name
            )
            return cls(self.model_name, local_files_only=True)
        except Exception:
            logger.info(
                "Embedding model '%s' not found in local cache; downloading anonymously "
                "(ignoring any expired HuggingFace token)...",
                self.model_name,
            )

        # 2. Download public model anonymously (`token=False`) so an expired HF_TOKEN or
        #    ~/.cache/huggingface/token never triggers HTTP 401 "OAuth token has expired".
        try:
            return cls(self.model_name, token=False)
        except TypeError:
            # Older sentence-transformers versions may not accept `token=`.
            return cls(self.model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate L2-normalized embeddings for a batch of texts."""
        if not texts:
            return []

        model = self._load_model()
        with self._inference_lock:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        return vectors.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Generate an L2-normalized embedding vector for a single search query."""
        model = self._load_model()
        with self._inference_lock:
            vector = model.encode(
                query,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        return vector.tolist()


_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Return the singleton EmbeddingService instance."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService(get_settings())
    return _embedding_service
