"""Health check and Groq model discovery endpoints."""

import logging

from fastapi import APIRouter

from app.config import get_settings
from app.database import get_db_manager
from app.models.schemas import HealthResponse, ModelsResponse
from app.services.embedding_service import get_embedding_service
from app.services.groq_service import get_groq_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check system health and component readiness",
)
def health_check() -> HealthResponse:
    """Return status for MongoDB Atlas, vector search mode, embeddings, and Groq."""
    settings = get_settings()
    db = get_db_manager()
    embeddings = get_embedding_service()

    # Bound health probe timeouts so the frontend status panel never hangs on "Checking...".
    mongodb_connected, mongodb_error = db.ping(timeout_seconds=4.0)
    doc_count, chunk_count = (0, 0)
    if mongodb_connected:
        if not db.vector_index_ready:
            db.refresh_vector_index_status(timeout_seconds=3.0)
        doc_count, chunk_count = db.get_counts(timeout_seconds=3.0)
        # Re-read live flag in case get_counts() caught a transient network drop.
        if not db.is_connected:
            mongodb_connected = False
            mongodb_error = db.last_error

    if not mongodb_connected:
        vector_mode = "unavailable"
    elif db.vector_index_ready:
        vector_mode = "atlas_vector_search"
    else:
        vector_mode = "cosine_similarity_fallback"

    is_healthy = (
        mongodb_connected
        and settings.is_groq_configured
        and settings.is_groq_model_configured
    )

    return HealthResponse(
        status="healthy" if is_healthy else "degraded",
        mongodb_configured=settings.is_mongodb_configured,
        mongodb_connected=mongodb_connected,
        mongodb_database=settings.mongodb_database,
        mongodb_error=mongodb_error,
        vector_search_mode=vector_mode,
        vector_index_name=settings.vector_index_name,
        vector_index_status=db.vector_index_status,
        embedding_model=settings.embedding_model,
        embedding_dimensions=embeddings.expected_dimensions,
        embedding_model_loaded=embeddings.is_loaded,
        groq_configured=settings.is_groq_configured,
        groq_model_configured=settings.is_groq_model_configured,
        groq_model=settings.groq_model if settings.is_groq_model_configured else None,
        document_count=doc_count,
        chunk_count=chunk_count,
    )


@router.get(
    "/models",
    response_model=ModelsResponse,
    summary="List configured and available Groq LLM models",
)
def get_models() -> ModelsResponse:
    """Query the Groq API for available models alongside embedding model metadata."""
    settings = get_settings()
    embeddings = get_embedding_service()
    groq = get_groq_service()

    available_models = []
    error_message = None

    if not settings.is_groq_configured:
        error_message = (
            "GROQ_API_KEY is not configured. Set it in your .env file to list live Groq models."
        )
    else:
        try:
            available_models = groq.list_models()
        except Exception as exc:
            logger.error("Failed to fetch Groq models: %s", exc)
            error_message = f"Unable to fetch models from Groq API: {exc}"

    return ModelsResponse(
        configured_groq_model=(
            settings.groq_model.strip() if settings.is_groq_model_configured else None
        ),
        groq_configured=settings.is_groq_configured,
        available_groq_models=available_models,
        embedding_model=settings.embedding_model,
        embedding_dimensions=embeddings.expected_dimensions,
        error=error_message,
    )
