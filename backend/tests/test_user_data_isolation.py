"""Verify PDF documents and saved conversations remain private per account."""

from datetime import datetime, timezone
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.schemas import ChatResponse
from app.routes import chat as chat_routes
from app.routes.auth import require_authenticated_user
from app.services.rag_service import RAGService


class Cursor(list):
    def sort(self, key, direction):
        super().sort(key=lambda item: item.get(key), reverse=direction < 0)
        return self

    def limit(self, count):
        return Cursor(self[:count])


class Collection:
    def __init__(self, documents=None):
        self.documents = list(documents or [])
        self.last_query = None

    def find(self, query, projection=None):
        self.last_query = query
        results = [doc.copy() for doc in self.documents if self._matches(doc, query)]
        if projection:
            included = {key for key, value in projection.items() if value == 1}
            if included:
                results = [
                    {key: value for key, value in doc.items() if key in included}
                    for doc in results
                ]
            if isinstance(projection.get("messages"), dict):
                count = projection["messages"].get("$slice")
                if isinstance(count, int) and count < 0:
                    for doc in results:
                        doc["messages"] = doc.get("messages", [])[count:]
        return Cursor(results)

    def find_one(self, query, projection=None):
        results = self.find(query, projection)
        return results[0] if results else None

    def insert_one(self, document):
        self.documents.append(document.copy())

    def update_one(self, query, update):
        for doc in self.documents:
            if not self._matches(doc, query):
                continue
            doc.update(update.get("$set", {}))
            push = update.get("$push", {}).get("messages")
            if push:
                doc.setdefault("messages", []).extend(push.get("$each", []))
                if "$slice" in push:
                    doc["messages"] = doc["messages"][push["$slice"] :]
            return SimpleNamespace(matched_count=1)
        return SimpleNamespace(matched_count=0)

    def delete_one(self, query):
        for index, doc in enumerate(self.documents):
            if self._matches(doc, query):
                self.documents.pop(index)
                return SimpleNamespace(deleted_count=1)
        return SimpleNamespace(deleted_count=0)

    @staticmethod
    def _matches(document, query):
        for key, expected in query.items():
            actual = document.get(key)
            if isinstance(expected, dict) and "$in" in expected:
                if actual not in expected["$in"]:
                    return False
            elif actual != expected:
                return False
        return True


class UserDocumentIsolationTests(unittest.TestCase):
    def test_rag_document_queries_are_scoped_to_owner(self):
        uploaded_at = datetime.now(timezone.utc)
        collection = Collection(
            [
                {
                    "document_id": "doc-a",
                    "owner_id": "user-a",
                    "filename": "private-a.pdf",
                    "uploaded_at": uploaded_at,
                    "status": "completed",
                },
                {
                    "document_id": "doc-b",
                    "owner_id": "user-b",
                    "filename": "private-b.pdf",
                    "uploaded_at": uploaded_at,
                    "status": "completed",
                },
            ]
        )
        chunks = Collection()
        rag = RAGService.__new__(RAGService)
        rag.db = SimpleNamespace(
            documents_collection=collection,
            chunks_collection=chunks,
            vector_index_ready=False,
        )
        rag.settings = SimpleNamespace(groq_model="test", top_k_results=5)

        self.assertEqual(
            [doc.filename for doc in rag.list_documents("user-a")],
            ["private-a.pdf"],
        )
        self.assertIsNone(rag.get_document("doc-b", "user-a"))
        self.assertIsNone(rag.delete_document("doc-b", "user-a"))
        self.assertEqual(len(collection.documents), 2)

        response = rag.answer_question(
            owner_id="user-a",
            question="Find something",
            document_ids=["doc-b"],
        )
        self.assertEqual(response.searched_document_ids, [])
        self.assertEqual(collection.last_query["owner_id"], "user-a")
        self.assertEqual(collection.last_query["document_id"], {"$in": ["doc-b"]})


class ChatHistoryIsolationTests(unittest.TestCase):
    def test_chat_history_is_persisted_and_private_per_user(self):
        store = Collection()
        app = FastAPI()
        app.include_router(chat_routes.router)
        current_user_id = ["user-a"]
        app.dependency_overrides[require_authenticated_user] = lambda: {
            "id": current_user_id[0],
            "name": "Test",
            "email": "test@example.com",
        }

        answer_calls = []

        def answer_question(**kwargs):
            answer_calls.append(kwargs)
            return ChatResponse(
                question=kwargs["question"],
                answer="A grounded answer.",
                citations=[],
                model="test-model",
                search_mode="cosine_similarity_fallback",
                retrieved_chunks_count=0,
                searched_document_ids=[],
            )

        with (
            patch.object(chat_routes, "_conversation_collection", return_value=store),
            patch.object(
                chat_routes,
                "get_db_manager",
                return_value=SimpleNamespace(is_connected=True),
            ),
            patch.object(
                chat_routes,
                "get_rag_service",
                return_value=SimpleNamespace(answer_question=answer_question),
            ),
            TestClient(app) as client,
        ):
            question = "What is in this PDF?"
            response = client.post("/api/chat", json={"question": question})
            self.assertEqual(response.status_code, 200)
            conversation_id = response.json()["conversation_id"]
            self.assertEqual(store.documents[0]["owner_id"], "user-a")
            continuation = client.post(
                "/api/chat",
                json={
                    "question": "Can you explain more?",
                    "conversation_id": conversation_id,
                },
            )
            self.assertEqual(continuation.status_code, 200)
            self.assertEqual(answer_calls[1]["history"][0].content, question)
            self.assertEqual(len(store.documents[0]["messages"]), 4)
            self.assertEqual(len(client.get("/api/chat/history").json()["conversations"]), 1)

            current_user_id[0] = "user-b"
            self.assertEqual(client.get("/api/chat/history").json()["conversations"], [])
            self.assertEqual(
                client.get(f"/api/chat/history/{conversation_id}").status_code,
                404,
            )
            self.assertEqual(
                client.delete(f"/api/chat/history/{conversation_id}").status_code,
                404,
            )
            self.assertEqual(len(store.documents), 1)


if __name__ == "__main__":
    unittest.main()
