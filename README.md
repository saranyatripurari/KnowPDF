# PDF RAG Assistant

A full-stack, PDF-based Retrieval-Augmented Generation (RAG) chatbot built with **FastAPI**, **PyMuPDF**, **sentence-transformers (`all-MiniLM-L6-v2`)**, **MongoDB Atlas Vector Search**, **Groq LLM**, and a clean **HTML5 / CSS3 / Vanilla JavaScript** frontend.

---

## Technology Stack

- **Language:** Python 3.11+
- **Backend Framework:** FastAPI + Uvicorn
- **Database:** MongoDB Atlas (`pymongo`)
- **Vector Search:** MongoDB Atlas Vector Search (384 dimensions, cosine similarity) with streaming cosine similarity fallback
- **LLM Provider:** Groq API (official `groq` Python SDK)
- **PDF Processing:** PyMuPDF (`fitz`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (no build step required)

---

## RAG Pipeline

```text
PDF Upload (streaming + validation)
  -> Page-by-page Text Extraction (PyMuPDF)
  -> Text Cleaning & OCR Detection
  -> Overlapping Page-Preserving Chunking
  -> Batch Embedding Generation (all-MiniLM-L6-v2, 384-dim, L2-normalized)
  -> MongoDB Atlas Storage (documents + document_chunks collections)
  -> User Question (+ optional follow-up history)
  -> Follow-up Query Rewriting (Groq) -> Query Embedding
  -> Document-Filtered Vector Search ($vectorSearch or Cosine Fallback)
  -> Grounded Answer Generation (Groq LLM) with Filename & Page Citations
```

---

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
│   │   │   ├── embedding_service.py # Lazy SentenceTransformer wrapper (384 dims)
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

---

## MongoDB Atlas Collections & Vector Search Index

The backend automatically creates standard indexes on two collections:

1. **`documents`** — stores `document_id`, `filename`, `file_size_bytes`, `page_count`, `pages_with_text`, `pages_without_text`, `chunk_count`, `status` (`processing`, `completed`, `ocr_required`, `failed`), `ocr_required`, `message`, `error_message`, `uploaded_at`, and `processed_at`.
2. **`document_chunks`** — stores `document_id`, `filename`, `page_number` (1-indexed original PDF page), `chunk_index`, `text`, `char_count`, `embedding` (384-float array), and `created_at`.

### Atlas Vector Search Index Definition

On startup, the backend attempts to create a Vector Search index named `chunk_embedding_index` on `document_chunks`. If your Atlas tier requires manual creation in the Atlas UI (**Atlas Search → Create Search Index → JSON Editor**), use:

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 384,
      "similarity": "cosine"
    },
    {
      "type": "filter",
      "path": "document_id"
    }
  ]
}
```

> **Cosine Similarity Fallback:** If the Atlas Vector Search index is unavailable (for example, on a local MongoDB instance, an unsupported cluster, or while the index is still `BUILDING`), the backend automatically falls back to a streaming NumPy + min-heap cosine similarity scan over stored embeddings filtered by `document_id`. Every response and the `/api/health` endpoint explicitly report `"cosine_similarity_fallback"` when active. The fallback is slower than Atlas Vector Search on very large collections because it scans candidate embeddings in Python.

### PDF Types & OCR

The upload path accepts valid PDFs and extracts embedded text. When OCR is enabled (the default), scanned and image-only pages are processed through the configured OCR engine, including large scans in the background. Password-protected PDFs that cannot be opened without a password, malformed PDFs, and files over `MAX_FILE_SIZE_MB` cannot be indexed. OCR quality depends on scan clarity, language, and the selected engine.

---

## Windows PowerShell Setup & Run Commands

### 1. Create and Activate Virtual Environment

```powershell
cd "c:\Users\91709\OneDrive\Desktop\RAG chatbot"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

### 2. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

### 3. Configure Environment Variables

Open `.env` (copied from `.env.example`) and enter your real credentials:

```env
MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
MONGODB_DATABASE=pdf_rag_chatbot
GROQ_API_KEY=gsk_your_real_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
AUTH_SECRET_KEY=<generate-a-long-random-secret>
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your_gmail_address@gmail.com
SMTP_PASSWORD=your_google_app_password
SMTP_FROM_EMAIL=your_gmail_address@gmail.com
```

*(After setting `GROQ_API_KEY`, you can call `GET /api/models` to verify the exact model IDs currently available to your Groq account.)*

Generate a unique `AUTH_SECRET_KEY` rather than reusing a password (for example, `python -c "import secrets; print(secrets.token_urlsafe(48))"`). For Gmail, enable 2-Step Verification and create a Google App Password; put that value in `SMTP_PASSWORD`, not your normal Gmail password. Email delivery uses STARTTLS on port 587. These values stay on the backend and must not be added to frontend code.

### 4. Start the FastAPI Server

```powershell
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

### 5. Open the Frontend & Swagger Docs

- **Web App:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

Open the app through the FastAPI URL (not `file://`) so the HttpOnly session cookie works. Before any verified account exists, the app opens on **Create account**. After email verification, later visits open on **Sign in**, with **Forgot password?** available. Passwords must be at least 10 characters and contain uppercase, lowercase, a number, and a special character. Sessions expire after seven days; logging out or resetting a password revokes active sessions. A reachable MongoDB connection is required to create or verify accounts; check `/api/health` if authentication storage is unavailable. Each account sees only its own PDF uploads and recent chat conversations.

### 6. Test API Endpoints (PowerShell)

```powershell
# Health check
Invoke-RestMethod http://127.0.0.1:8000/api/health | ConvertTo-Json -Depth 5

# List available Groq models
Invoke-RestMethod http://127.0.0.1:8000/api/models | ConvertTo-Json -Depth 5

# Upload a PDF
curl.exe -X POST "http://127.0.0.1:8000/api/documents" -F "files=@C:\path\to\sample.pdf"

# List uploaded documents
Invoke-RestMethod http://127.0.0.1:8000/api/documents | ConvertTo-Json -Depth 5

# Ask a question
$body = @{ question = "What is the main topic of this document?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/chat -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6

# Delete a document (replace <document_id>)
Invoke-RestMethod -Method Delete -Uri "http://127.0.0.1:8000/api/documents/<document_id>" | ConvertTo-Json
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | MongoDB status, vector search mode, embedding model & Groq config status |
| `GET` | `/api/models` | Configured and live available Groq models plus embedding model info |
| `POST` | `/api/auth/register` | Create an unverified account and email a verification code |
| `POST` | `/api/auth/verify-email` | Verify registration code and activate account |
| `POST` | `/api/auth/resend-otp` | Resend an email or password-reset code (rate limited) |
| `POST` | `/api/auth/login` | Verify credentials and set an HttpOnly session cookie |
| `GET` | `/api/auth/me` | Return the currently authenticated user |
| `GET` | `/api/auth/setup-status` | Select first-time registration or sign-in based on verified accounts |
| `POST` | `/api/auth/forgot-password` | Request a password-reset code |
| `POST` | `/api/auth/verify-password-otp` | Verify reset code and issue a one-use reset grant |
| `POST` | `/api/auth/reset-password` | Update password using a verified reset grant |
| `POST` | `/api/auth/logout` | Revoke the current session |
| `POST` | `/api/documents` | Upload & index one or multiple PDFs (`multipart/form-data`, field `files`) |
| `GET` | `/api/documents` | List all uploaded documents and processing statuses |
| `GET` | `/api/documents/{document_id}` | Get metadata for a specific document |
| `DELETE` | `/api/documents/{document_id}` | Delete a document and all of its associated chunks |
| `POST` | `/api/chat` | Ask grounded questions with optional `document_ids` filter and `history` |
| `GET` | `/api/chat/history` | List the signed-in user's recent conversations |
| `GET` | `/api/chat/history/{conversation_id}` | Load one of the signed-in user's conversations |
| `DELETE` | `/api/chat/history/{conversation_id}` | Delete one of the signed-in user's conversations |

---

## Security Notes

- `.env` is excluded via `.gitignore` and must never be committed.
- `GROQ_API_KEY`, `MONGODB_URI`, `AUTH_SECRET_KEY`, and SMTP credentials are read exclusively on the backend and never exposed to frontend HTML/JS.
- Passwords use bcrypt; OTPs are HMAC-hashed, expire after five minutes, allow at most five verification attempts, and are limited to three sends per email/purpose in 15 minutes. Authentication data uses separate `users`, `auth_otps`, and `auth_sessions` collections; the existing `documents` and `document_chunks` collections retain their configured names.
- The document and chat APIs require a valid session cookie. Documents, chunks, and chat conversations are scoped to the authenticated user. Existing pre-auth documents without an owner are not exposed to newly registered accounts.
- File uploads validate `.pdf` extension, MIME type, `%PDF-` magic bytes, and size limits while streaming to temporary disk storage (deleted immediately after processing).
- Chat output in the frontend escapes HTML before rendering lightweight Markdown formatting to prevent XSS.
