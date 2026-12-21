"""API request and response models for PDF RAG Assistant."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Health and readiness status of all backend components."""

    status: Literal["healthy", "degraded"]
    app_name: str = "PDF RAG Assistant"
    mongodb_configured: bool
    mongodb_connected: bool
    mongodb_database: str
    mongodb_error: Optional[str] = None
    vector_search_mode: Literal[
        "atlas_vector_search", "cosine_similarity_fallback", "unavailable"
    ]
    vector_index_name: str
    vector_index_status: str
    embedding_model: str
    embedding_dimensions: int
    embedding_model_loaded: bool
    groq_configured: bool
    groq_model_configured: bool
    groq_model: Optional[str] = None
    document_count: int = 0
    chunk_count: int = 0


class ModelsResponse(BaseModel):
    """Configured and available Groq LLM models plus embedding model info."""

    configured_groq_model: Optional[str] = None
    groq_configured: bool
    available_groq_models: List[str] = Field(default_factory=list)
    embedding_model: str
    embedding_dimensions: int
    error: Optional[str] = None


class DocumentInfo(BaseModel):
    """Metadata for an uploaded PDF document."""

    document_id: str
    filename: str
    file_size_bytes: int
    page_count: int = 0
    pages_with_text: int = 0
    pages_without_text: List[int] = Field(default_factory=list)
    chunk_count: int = 0
    status: Literal["processing", "completed", "ocr_required", "failed"]
    ocr_required: bool = False
    message: Optional[str] = None
    error_message: Optional[str] = None
    uploaded_at: datetime
    processed_at: Optional[datetime] = None


class DocumentListResponse(BaseModel):
    """Response wrapper for listing uploaded documents."""

    documents: List[DocumentInfo]
    total: int


class DocumentUploadItemResult(BaseModel):
    """Per-file outcome returned when uploading one or multiple PDFs."""

    filename: str
    success: bool
    document: Optional[DocumentInfo] = None
    error: Optional[str] = None


class DocumentUploadResponse(BaseModel):
    """Summary response for a PDF upload request."""

    uploaded: int
    failed: int
    ocr_required: int
    results: List[DocumentUploadItemResult]


class DeleteDocumentResponse(BaseModel):
    """Confirmation returned after deleting a document and its chunks."""

    document_id: str
    filename: str
    deleted_document: bool
    deleted_chunks: int
    message: str


class ChatMessage(BaseModel):
    """Single message turn from conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """Request payload for asking questions against uploaded PDFs."""

    question: str = Field(..., min_length=1, max_length=4000)
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval. Omit or leave empty to search all completed documents.",
    )
    history: List[ChatMessage] = Field(
        default_factory=list,
        description="Recent conversation messages for follow-up context.",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Existing user-owned conversation to continue.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Override the default number of retrieved chunks.",
    )

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class Citation(BaseModel):
    """Accurate source reference strictly derived from a retrieved PDF chunk."""

    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    score: float
    excerpt: str


class ChatResponse(BaseModel):
    """Grounded RAG answer with citations and retrieval metadata."""

    question: str
    answer: str
    citations: List[Citation]
    model: str
    search_mode: Literal["atlas_vector_search", "cosine_similarity_fallback"]
    fallback_notice: Optional[str] = None
    retrieved_chunks_count: int
    searched_document_ids: List[str]
    retrieval_query: Optional[str] = None
    conversation_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
