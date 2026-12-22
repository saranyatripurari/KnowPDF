"""Memory-efficient FastEmbed embedding generation using ONNX Runtime."""

import logging
import math
import os
import threading
from typing import TYPE_CHECKING, List, Optional, Sequence

from app.config import Settings, get_settings

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Lazy, thread-safe wrapper around FastEmbed's ONNX text embeddings."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self.expected_dimensions = settings.embedding_dimensions
        self.batch_size = settings.embedding_batch_size
        self._model: Optional["TextEmbedding"] = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_model(self) -> "TextEmbedding":
        if self._model is None:
            with self._lock:
                if self._model is None:
                    # The public model needs no Hugging Face credentials; avoid an
                    # expired local token turning its anonymous download into a 401.
                    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
                    from fastembed import TextEmbedding

                    logger.info(
                        "Loading FastEmbed ONNX model '%s' from cache or public source...",
                        self.model_name,
                    )
                    model = TextEmbedding(model_name=self.model_name, threads=1)

                    actual_dim = model.embedding_size
                    if actual_dim != self.expected_dimensions:
                        logger.warning(
                            "Embedding model '%s' outputs %d dimensions "
                            "(configured: %d). Updating expected dimensions to %d.",
                            self.model_name,
                            actual_dim,
                            self.expected_dimensions,
                            actual_dim,
                        )
                        self.expected_dimensions = actual_dim

                    self._model = model
                    logger.info(
                        "ONNX embedding model '%s' ready (%d dimensions).",
                        self.model_name,
                        actual_dim,
                    )
        return self._model

    def _embed(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []

        model = self._load_model()
        with self._inference_lock:
            raw_vectors = list(model.embed(texts, batch_size=self.batch_size))

        if len(raw_vectors) != len(texts):
            raise RuntimeError(
                f"Embedding model returned {len(raw_vectors)} vectors "
                f"for {len(texts)} input text(s)."
            )

        vectors: List[List[float]] = []
        for raw_vector in raw_vectors:
            vector = (
                raw_vector.tolist()
                if hasattr(raw_vector, "tolist")
                else list(raw_vector)
            )
            if len(vector) != self.expected_dimensions:
                raise ValueError(
                    f"Embedding model '{self.model_name}' returned "
                    f"{len(vector)} dimensions; expected {self.expected_dimensions}."
                )

            float_vector = [float(value) for value in vector]
            norm = math.sqrt(sum(value * value for value in float_vector))
            if norm == 0.0:
                raise ValueError(
                    f"Embedding model '{self.model_name}' returned a zero vector."
                )
            vectors.append([value / norm for value in float_vector])

        return vectors

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate L2-normalized embeddings for a batch of texts."""
        return self._embed(texts)

    def embed_query(self, query: str) -> List[float]:
        """Generate an L2-normalized embedding vector for a single search query."""
        return self._embed([query])[0]


_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Return the singleton EmbeddingService instance."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService(get_settings())
    return _embedding_service
