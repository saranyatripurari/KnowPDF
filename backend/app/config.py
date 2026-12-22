"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the project root directory (two levels above backend/app/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = PROJECT_ROOT / ".env"

PLACEHOLDER_VALUES = {
    "",
    "your_mongodb_atlas_connection_string",
    "your_groq_api_key",
    "your_available_groq_model_id",
    "replace_with_a_long_random_secret",
}


class Settings(BaseSettings):
    """Typed application settings populated from .env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # MongoDB Atlas
    mongodb_uri: str = Field(default="", alias="MONGODB_URI")
    mongodb_database: str = Field(default="pdf_rag_chatbot", alias="MONGODB_DATABASE")
    documents_collection: str = Field(default="documents", alias="DOCUMENTS_COLLECTION")
    chunks_collection: str = Field(default="document_chunks", alias="CHUNKS_COLLECTION")
    vector_index_name: str = Field(
        default="chunk_embedding_index", alias="VECTOR_INDEX_NAME"
    )
    mongodb_server_selection_timeout_ms: int = Field(
        default=20000, ge=5000, le=120000, alias="MONGODB_SERVER_SELECTION_TIMEOUT_MS"
    )
    mongodb_connect_timeout_ms: int = Field(
        default=15000, ge=5000, le=120000, alias="MONGODB_CONNECT_TIMEOUT_MS"
    )
    mongodb_socket_timeout_ms: int = Field(
        default=45000, ge=5000, le=180000, alias="MONGODB_SOCKET_TIMEOUT_MS"
    )
    mongodb_max_retries: int = Field(
        default=3, ge=1, le=5, alias="MONGODB_MAX_RETRIES"
    )
    mongodb_retry_delay_seconds: float = Field(
        default=1.0, ge=0.2, le=10.0, alias="MONGODB_RETRY_DELAY_SECONDS"
    )
    mongodb_dns_timeout_seconds: float = Field(
        default=5.0, ge=1.0, le=30.0, alias="MONGODB_DNS_TIMEOUT_SECONDS"
    )
    mongodb_dns_lifetime_seconds: float = Field(
        default=15.0, ge=5.0, le=60.0, alias="MONGODB_DNS_LIFETIME_SECONDS"
    )
    mongodb_dns_nameservers: str = Field(
        default="",
        alias="MONGODB_DNS_NAMESERVERS",
        description="Optional comma-separated DNS servers for SRV lookup (e.g. 8.8.8.8,1.1.1.1).",
    )

    # Authentication and Email Delivery (Brevo Transactional Email API + optional SMTP fallback)
    auth_secret_key: str = Field(default="", alias="AUTH_SECRET_KEY")
    email_provider: str = Field(
        default="brevo",
        alias="EMAIL_PROVIDER",
        description="Email backend: 'brevo' (default, HTTPS port 443) or 'smtp' (explicit fallback).",
    )
    brevo_api_key: str = Field(default="", alias="BREVO_API_KEY")
    brevo_sender_email: str = Field(default="", alias="BREVO_SENDER_EMAIL")
    brevo_sender_name: str = Field(default="KnowPDF", alias="BREVO_SENDER_NAME")
    email_timeout_seconds: int = Field(
        default=20, ge=5, le=60, alias="EMAIL_TIMEOUT_SECONDS"
    )
    smtp_host: str = Field(default="smtp.gmail.com", alias="SMTP_HOST")
    smtp_port: int = Field(default=587, ge=1, le=65535, alias="SMTP_PORT")
    smtp_user: str = Field(default="", alias="SMTP_USER")
    smtp_password: str = Field(default="", alias="SMTP_PASSWORD")
    smtp_from_email: str = Field(default="", alias="SMTP_FROM_EMAIL")
    smtp_timeout_seconds: int = Field(
        default=20, ge=5, le=60, alias="SMTP_TIMEOUT_SECONDS"
    )

    # Groq LLM
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="", alias="GROQ_MODEL")
    groq_temperature: float = Field(default=0.2, ge=0.0, le=2.0, alias="GROQ_TEMPERATURE")
    groq_max_tokens: int = Field(default=1024, ge=64, le=8192, alias="GROQ_MAX_TOKENS")

    # Embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )
    embedding_dimensions: int = Field(default=384, alias="EMBEDDING_DIMENSIONS")
    embedding_batch_size: int = Field(
        default=8, ge=1, le=256, alias="EMBEDDING_BATCH_SIZE"
    )

    # RAG & Chunking
    chunk_size: int = Field(default=1000, ge=200, le=4000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, ge=0, le=1000, alias="CHUNK_OVERLAP")
    top_k_results: int = Field(default=5, ge=1, le=20, alias="TOP_K_RESULTS")
    min_similarity_score: float = Field(
        default=0.20, ge=-1.0, le=1.0, alias="MIN_SIMILARITY_SCORE"
    )
    max_history_messages: int = Field(
        default=8, ge=0, le=30, alias="MAX_HISTORY_MESSAGES"
    )

    # Automatic OCR fallback for scanned / image-only PDF pages
    ocr_enabled: bool = Field(
        default=False,
        alias="OCR_ENABLED",
        description="Enable OCR for scanned PDFs; this loads an additional native model into memory.",
    )
    ocr_engine: str = Field(
        default="auto",
        alias="OCR_ENGINE",
        description="OCR backend: 'auto' (fast Windows OCR with RapidOCR fallback), 'windows', or 'rapidocr'.",
    )
    ocr_batch_size: int = Field(default=2, ge=1, le=32, alias="OCR_BATCH_SIZE")
    ocr_dpi: int = Field(default=150, ge=100, le=300, alias="OCR_DPI")
    ocr_max_pages: int = Field(default=500, ge=1, le=2000, alias="OCR_MAX_PAGES")
    ocr_min_text_chars: int = Field(default=20, ge=1, le=200, alias="OCR_MIN_TEXT_CHARS")
    ocr_hybrid_text_chars: int = Field(
        default=120, ge=20, le=500, alias="OCR_HYBRID_TEXT_CHARS"
    )
    ocr_background_threshold_pages: int = Field(
        default=5, ge=1, le=100, alias="OCR_BACKGROUND_THRESHOLD_PAGES"
    )

    # Uploads & API
    max_file_size_mb: int = Field(default=100, ge=1, le=500, alias="MAX_FILE_SIZE_MB")
    max_files_per_upload: int = Field(
        default=10, ge=1, le=50, alias="MAX_FILES_PER_UPLOAD"
    )
    cors_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000", alias="CORS_ORIGINS"
    )
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 1000)
        if value >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return value

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["http://localhost:8000", "http://127.0.0.1:8000"]

    @property
    def mongodb_dns_nameserver_list(self) -> List[str]:
        return [
            server.strip()
            for server in self.mongodb_dns_nameservers.split(",")
            if server.strip()
        ]

    @property
    def is_mongodb_configured(self) -> bool:
        value = self.mongodb_uri.strip()
        return bool(value) and value not in PLACEHOLDER_VALUES

    @property
    def is_groq_configured(self) -> bool:
        key = self.groq_api_key.strip()
        return bool(key) and key not in PLACEHOLDER_VALUES

    @property
    def is_groq_model_configured(self) -> bool:
        model = self.groq_model.strip()
        return bool(model) and model not in PLACEHOLDER_VALUES

    @property
    def is_auth_configured(self) -> bool:
        key = self.auth_secret_key.strip()
        return len(key) >= 32 and key not in PLACEHOLDER_VALUES

    @property
    def is_brevo_configured(self) -> bool:
        key = self.brevo_api_key.strip()
        sender = self.brevo_sender_email.strip()
        return (
            bool(key)
            and key not in PLACEHOLDER_VALUES
            and bool(sender)
            and sender not in PLACEHOLDER_VALUES
        )

    @property
    def is_smtp_configured(self) -> bool:
        return all(
            value.strip()
            for value in (
                self.smtp_host,
                self.smtp_user,
                self.smtp_password,
                self.smtp_from_email,
            )
        )

    @property
    def frontend_dir(self) -> Path:
        return PROJECT_ROOT / "frontend"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
