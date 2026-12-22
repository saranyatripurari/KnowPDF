

# KnowPDF – AI-Powered PDF RAG Assistant

KnowPDF is an AI-powered chatbot that allows users to upload PDF documents and ask questions in natural language. It uses Retrieval-Augmented Generation (RAG) to provide relevant, document-based answers.

## Tech Stack
- **Backend:** Python, FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Database:** MongoDB Atlas
- **Vector Search:** MongoDB Atlas Vector Search
- **LLM:** Groq API
- **Embeddings:** FastEmbed with ONNX Runtime
- **PDF Processing:** PyMuPDF with Tesseract OCR fallback

## Project Structure

```text
RAG chatbot/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, CORS, lifespan, static frontend serving
│   │   ├── config.py                # Typed settings loaded from .env
│   │   ├── database.py              # MongoDB Atlas connection & index management
│   │   ├── models/
│   │   │   └── schemas.py           # Pydantic request/response schemas
│   │   ├── routes/
│   │   │   ├── health.py            # GET /api/health, GET /api/models
│   │   │   ├── auth.py               # Email OTP registration, sessions & password recovery
│   │   │   ├── documents.py         # POST/GET/DELETE /api/documents
│   │   │   └── chat.py              # POST /api/chat
│   │   ├── services/
│   │   │   ├── auth_service.py       # Password hashing, OTP security & Gmail SMTP
│   │   │   ├── pdf_processor.py     # PyMuPDF streaming text extraction & OCR detection
│   │   │   ├── text_chunker.py      # Overlapping chunker preserving exact page numbers
│   │   │   ├── embedding_service.py # Lazy FastEmbed ONNX wrapper (384 dims)
│   │   │   ├── vector_search.py     # Atlas $vectorSearch + streaming cosine fallback
│   │   │   ├── groq_service.py      # Groq SDK answer generation & query rewriting
│   │   │   └── rag_service.py       # End-to-end ingestion & Q&A orchestration
│   │   └── utils/
│   │       ├── logging_config.py    # Centralized logging configuration
│   │       └── validators.py        # File extension, MIME, magic-byte & ID validation
│   └── requirements.txt
├── frontend/
│   ├── index.html                   # PDF RAG Assistant dashboard
│   ├── style.css                    # Responsive modern styling
│   └── script.js                    # Drag-and-drop upload, doc filter, chat & citations
├── .env                             # Local environment config (git-ignored)
├── .env.example                     # Environment variable template
├── .gitignore
└── README.md
```
# KnowPDF – AI-Powered PDF RAG Assistant

KnowPDF is an AI-powered chatbot that allows users to upload PDF documents and ask questions in natural language. It uses Retrieval-Augmented Generation (RAG) to provide relevant, document-based answers.

## Tech Stack
- **Backend:** Python, FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Database:** MongoDB Atlas
- **Vector Search:** MongoDB Atlas Vector Search
- **LLM:** Groq API
- **Embeddings:** FastEmbed with ONNX Runtime
- **PDF Processing:** PyMuPDF

## Key Features
- Upload and process PDF documents.
- Ask questions and get context-based answers.
- Semantic search using vector embeddings.
- User registration and login with email OTP.
- Chat history management.
- Secure, user-specific document storage.

## How It Works
PDF Upload → Text Extraction → Chunking → Embeddings → Vector Search → AI-Generated Answers.

## Run Locally

```bash
pip install -r backend/requirements.txt
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Open: `http://127.0.0.1:8000`

## Configuration
Create a `.env` file using `.env.example` and configure MongoDB, Groq, authentication, and SMTP credentials.

PDFs are read with PyMuPDF first; Tesseract runs only on pages with no embedded
text. It renders grayscale images and processes them one page at a time. Keep
`OCR_BATCH_SIZE=1`, `OCR_DPI=120`, and `EMBEDDING_BATCH_SIZE=8` for the 512 MB
Render instance. Ingestion is limited to one document at a time, and embeddings
use FastEmbed's ONNX Runtime backend rather than PyTorch.

Render's native Python runtime does not include the Tesseract executable. Use
the repository's `Dockerfile` and set the service runtime to **Docker** so the
system package is installed. In Render Environment, set `OCR_ENABLED=true`,
`OCR_BATCH_SIZE=1`, and `OCR_DPI=120`.

## Developer
**Tripurari Saranya**




