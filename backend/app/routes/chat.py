"""RAG chat endpoint for grounded Q&A with citations."""

import logging
from datetime import datetime, timezone
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from pymongo.errors import PyMongoError

from app.database import get_db_manager, is_tls_alert_error, is_transient_mongo_error
from app.models.schemas import ChatMessage, ChatRequest, ChatResponse
from app.services.rag_service import get_rag_service
from app.routes.auth import require_authenticated_user

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Chat"])


def _conversation_collection():
    return get_db_manager().get_database()["chat_conversations"]


@router.get("/chat/history")
def list_chat_history(user: dict = Depends(require_authenticated_user)) -> dict:
    """List recent conversations owned by the authenticated user."""
    try:
        conversations = list(
            _conversation_collection()
            .find(
                {"owner_id": user["id"]},
                {
                    "_id": 0,
                    "conversation_id": 1,
                    "title": 1,
                    "created_at": 1,
                    "updated_at": 1,
                    "messages": {"$slice": -1},
                },
            )
            .sort("updated_at", -1)
            .limit(30)
        )
    except PyMongoError as exc:
        logger.exception("Could not load chat history.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat history is temporarily unavailable.",
        ) from exc

    return {
        "conversations": [
            {
                "conversation_id": item["conversation_id"],
                "title": item.get("title", "New chat"),
                "created_at": item.get("created_at"),
                "updated_at": item.get("updated_at"),
                "preview": (
                    item.get("messages", [{}])[-1].get("content", "")
                    if item.get("messages")
                    else ""
                ),
            }
            for item in conversations
        ]
    }


@router.get("/chat/history/{conversation_id}")
def get_chat_history(
    conversation_id: str,
    user: dict = Depends(require_authenticated_user),
) -> dict:
    """Return one conversation only when it belongs to the authenticated user."""
    try:
        conversation = _conversation_collection().find_one(
            {"owner_id": user["id"], "conversation_id": conversation_id},
            {"_id": 0, "conversation_id": 1, "title": 1, "messages": 1},
        )
    except PyMongoError as exc:
        logger.exception("Could not load chat conversation.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat history is temporarily unavailable.",
        ) from exc
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


@router.delete("/chat/history/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat_history(
    conversation_id: str,
    user: dict = Depends(require_authenticated_user),
) -> None:
    """Delete one conversation owned by the authenticated user."""
    try:
        result = _conversation_collection().delete_one(
            {"owner_id": user["id"], "conversation_id": conversation_id}
        )
    except PyMongoError as exc:
        logger.exception("Could not delete chat conversation.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat history is temporarily unavailable.",
        ) from exc
    if not result.deleted_count:
        raise HTTPException(status_code=404, detail="Conversation not found.")


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question grounded in uploaded PDF documents",
)
def chat(
    request: ChatRequest,
    user: dict = Depends(require_authenticated_user),
) -> ChatResponse:
    """Retrieve relevant chunks from MongoDB and answer using Groq LLM with citations."""
    db = get_db_manager()
    if not db.is_connected:
        ok, error = db.ping()
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=error or "MongoDB Atlas is currently unavailable.",
            )

    try:
        conversations = _conversation_collection()
        conversation_id = request.conversation_id
        stored_history = []
        if conversation_id:
            conversation = conversations.find_one(
                {"owner_id": user["id"], "conversation_id": conversation_id},
                {"_id": 0, "messages": 1},
            )
            if not conversation:
                raise HTTPException(status_code=404, detail="Conversation not found.")
            stored_history = [
                ChatMessage(role=message["role"], content=message["content"])
                for message in conversation.get("messages", [])[-8:]
            ]
        else:
            conversation_id = str(uuid.uuid4())

        answer = get_rag_service().answer_question(
            owner_id=user["id"],
            question=request.question,
            document_ids=request.document_ids,
            history=stored_history if request.conversation_id else request.history,
            top_k=request.top_k,
        )
        now = datetime.now(timezone.utc)
        title = request.question.strip()[:80] or "New chat"
        messages = [
            {
                "role": "user",
                "content": request.question,
                "created_at": now,
            },
            {
                "role": "assistant",
                "content": answer.answer,
                "citations": [citation.model_dump() for citation in answer.citations],
                "created_at": now,
            },
        ]
        if not request.conversation_id:
            conversations.insert_one(
                {
                    "owner_id": user["id"],
                    "conversation_id": conversation_id,
                    "title": title,
                    "created_at": now,
                    "updated_at": now,
                    "messages": messages,
                }
            )
        else:
            conversations.update_one(
                {"owner_id": user["id"], "conversation_id": conversation_id},
                {
                    "$set": {"updated_at": now},
                    "$push": {"messages": {"$each": messages, "$slice": -100}},
                },
            )
        answer.conversation_id = conversation_id
        return answer
    except HTTPException:
        raise
    except PyMongoError as exc:
        detail = db.mark_connection_error(exc)
        status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
            if (is_transient_mongo_error(exc) or is_tls_alert_error(exc))
            else status.HTTP_500_INTERNAL_SERVER_ERROR
        )
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except RuntimeError as exc:
        logger.error("Chat configuration/service error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during chat request: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate answer: {exc}",
        ) from exc
