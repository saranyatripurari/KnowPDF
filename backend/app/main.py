"""FastAPI application entry point for PDF RAG Assistant."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.database import get_db_manager
from app.routes import auth, chat, documents, health
from app.services.auth_service import ensure_auth_indexes
from app.utils.logging_config import setup_logging

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage MongoDB Atlas connection lifecycle during server startup and shutdown."""
    logger.info("Starting PDF RAG Assistant backend...")
    db = get_db_manager()
    db.connect(raise_on_error=False)
    if db.is_connected:
        try:
            ensure_auth_indexes(db.get_database())
        except Exception:
            logger.exception("Could not initialize authentication indexes.")
    yield
    db.close()
    logger.info("PDF RAG Assistant backend stopped.")


app = FastAPI(
    title="PDF RAG Assistant API",
    description=(
        "Production-structured PDF-based Retrieval-Augmented Generation (RAG) API "
        "powered by FastAPI, PyMuPDF, sentence-transformers (all-MiniLM-L6-v2), "
        "MongoDB Atlas Vector Search (with cosine similarity fallback), and Groq LLM."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Configure CORS for both local serving and standalone frontend access.
cors_origins = settings.cors_origin_list
allow_all = "*" in cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if allow_all else cors_origins + ["null"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a clean JSON error response for any unhandled exception."""
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Check server logs for details."},
    )


# Register API routers.
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(chat.router)

# Serve the frontend at "/" after API routes. Use this same-origin URL so the
# HttpOnly authentication cookie is available to the frontend.
frontend_dir = settings.frontend_dir
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
else:
    @app.get("/", include_in_schema=False)
    def api_root() -> dict:
        return {
            "app": "PDF RAG Assistant",
            "docs": "/docs",
            "health": "/api/health",
        }
