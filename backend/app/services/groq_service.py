"""Official Groq API integration for grounded answer generation and query rewriting."""

import logging
from typing import Dict, List, Optional, Sequence

from groq import Groq, GroqError

from app.config import Settings, get_settings
from app.models.schemas import ChatMessage
from app.services.vector_search import RetrievedChunk

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = """You are PDF RAG Assistant, a precise, truthful document question-answering assistant.

Strict rules you must always follow:
1. Answer ONLY using the facts explicitly present in the provided DOCUMENT CONTEXT below.
2. Do NOT hallucinate, extrapolate, or use outside knowledge to fill gaps.
3. If the provided context does not contain enough information to answer the question, clearly say: "I could not find this information in the uploaded PDF documents."
4. Cite sources inline right after the claims they support using the exact format [filename, p. page_number] (for example: [report.pdf, p. 4]).
5. ONLY cite filenames and page numbers that actually appear in the DOCUMENT CONTEXT. Never invent citations or page numbers.
6. Use the conversation history solely to understand follow-up references (such as "it", "that section", or "explain further"), while still grounding every factual claim in the DOCUMENT CONTEXT.
7. Be clear, concise, well-structured, and helpful."""

QUERY_REWRITE_SYSTEM_PROMPT = """Rewrite the user's latest follow-up question into a single concise, standalone search query that captures the missing context from the conversation history.
Rules:
- Preserve key nouns, terms, and names from the conversation.
- Output ONLY the rewritten standalone query text, with no quotes, explanation, or preamble.
- If the latest question is already standalone, return it unchanged."""


class GroqService:
    """Wrapper around the official Groq Python SDK."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: Optional[Groq] = None

    def _get_client(self) -> Groq:
        if not self.settings.is_groq_configured:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Update your .env file with a valid Groq API key."
            )
        if self._client is None:
            self._client = Groq(api_key=self.settings.groq_api_key.strip())
        return self._client

    def list_models(self) -> List[str]:
        """Fetch currently available model IDs from the Groq API."""
        client = self._get_client()
        response = client.models.list()
        model_ids = sorted(
            model.id for model in getattr(response, "data", []) if getattr(model, "id", None)
        )
        return model_ids

    def rewrite_followup_query(
        self, question: str, history: Sequence[ChatMessage]
    ) -> str:
        """Expand a follow-up question into a standalone search query using Groq."""
        if not history or not self.settings.is_groq_configured or not self.settings.is_groq_model_configured:
            return question

        recent_history = history[-4:]
        formatted_history = "\n".join(
            f"{msg.role.capitalize()}: {msg.content[:500]}" for msg in recent_history
        )
        user_prompt = (
            f"Conversation history:\n{formatted_history}\n\n"
            f"Latest question: {question}\n\nStandalone search query:"
        )

        try:
            client = self._get_client()
            completion = client.chat.completions.create(
                model=self.settings.groq_model.strip(),
                messages=[
                    {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=120,
            )
            rewritten = (completion.choices[0].message.content or "").strip()
            return rewritten.strip('"\'') or question
        except Exception as exc:
            logger.warning(
                "Follow-up query rewrite failed (%s). Using original question.", exc
            )
            return question

    def generate_answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        history: Sequence[ChatMessage],
    ) -> str:
        """Generate a strictly grounded answer with citations using Groq LLM."""
        if not self.settings.is_groq_model_configured:
            raise RuntimeError(
                "GROQ_MODEL is not configured. Check GET /api/models for available model IDs "
                "and set GROQ_MODEL in your .env file."
            )

        context_block = self._format_context(chunks)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
        ]

        # Include bounded recent history so follow-up questions feel natural.
        max_hist = self.settings.max_history_messages
        if max_hist > 0 and history:
            for msg in history[-max_hist:]:
                messages.append({"role": msg.role, "content": msg.content})

        user_payload = (
            f"DOCUMENT CONTEXT:\n{context_block}\n\n"
            f"QUESTION:\n{question}\n\n"
            "Answer based ONLY on the DOCUMENT CONTEXT above and cite exact [filename, p. page_number] sources:"
        )
        messages.append({"role": "user", "content": user_payload})

        client = self._get_client()
        try:
            completion = client.chat.completions.create(
                model=self.settings.groq_model.strip(),
                messages=messages,
                temperature=self.settings.groq_temperature,
                max_tokens=self.settings.groq_max_tokens,
            )
        except GroqError as exc:
            logger.error("Groq API error: %s", exc)
            raise RuntimeError(f"Groq API request failed: {exc}") from exc

        answer = (completion.choices[0].message.content or "").strip()
        if not answer:
            return "I could not generate an answer from the retrieved document context."
        return answer

    @staticmethod
    def _format_context(chunks: Sequence[RetrievedChunk]) -> str:
        """Format retrieved chunks with explicit filename and page labels for citation."""
        sections: List[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            sections.append(
                f"[Source {idx}] File: {chunk.filename} | Page: {chunk.page_number} | Relevance: {chunk.score:.3f}\n"
                f"{chunk.text}"
            )
        return "\n\n---\n\n".join(sections)


_groq_service: Optional[GroqService] = None


def get_groq_service() -> GroqService:
    """Return the singleton GroqService instance."""
    global _groq_service
    if _groq_service is None:
        _groq_service = GroqService(get_settings())
    return _groq_service
