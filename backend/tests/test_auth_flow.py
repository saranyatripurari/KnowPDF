"""Focused authentication flow tests using in-memory Mongo-compatible collections."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import smtplib
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.routes import auth, chat, documents
from app.services import auth_service


class FakeCollection:
    def __init__(self):
        self.documents = []

    def create_index(self, *_args, **_kwargs):
        return "index"

    def insert_one(self, document):
        stored = deepcopy(document)
        stored.setdefault("_id", str(uuid4()))
        self.documents.append(stored)
        return type("InsertResult", (), {"inserted_id": stored["_id"]})()

    @staticmethod
    def _matches(document, query):
        for key, expected in query.items():
            actual = document.get(key)
            if isinstance(expected, dict):
                if "$gt" in expected and not actual > expected["$gt"]:
                    return False
                if "$gte" in expected and not actual >= expected["$gte"]:
                    return False
            elif actual != expected:
                return False
        return True

    def find_one(self, query, projection=None, sort=None):
        matches = [item for item in self.documents if self._matches(item, query)]
        if sort and matches:
            key, direction = sort[0]
            matches.sort(key=lambda item: item.get(key), reverse=direction < 0)
        if not matches:
            return None
        result = deepcopy(matches[0])
        if projection and projection.get("_id") == 0:
            result = {key: value for key, value in result.items() if key != "_id"}
        return result

    def find_one_and_update(self, query, update, return_document=False):
        for item in self.documents:
            if self._matches(item, query):
                before = deepcopy(item)
                for key, value in update.get("$set", {}).items():
                    item[key] = value
                for key, value in update.get("$inc", {}).items():
                    item[key] = item.get(key, 0) + value
                return deepcopy(item) if return_document else before
        return None

    def update_one(self, query, update):
        for item in self.documents:
            if self._matches(item, query):
                for key, value in update.get("$set", {}).items():
                    item[key] = value
                return type("UpdateResult", (), {"matched_count": 1})()
        return type("UpdateResult", (), {"matched_count": 0})()

    def delete_one(self, query):
        for index, item in enumerate(self.documents):
            if self._matches(item, query):
                self.documents.pop(index)
                break

    def delete_many(self, query):
        self.documents = [
            item for item in self.documents if not self._matches(item, query)
        ]

    def update_many(self, query, update):
        for item in self.documents:
            if self._matches(item, query):
                for key, value in update.get("$set", {}).items():
                    item[key] = value

    def count_documents(self, query):
        return sum(self._matches(item, query) for item in self.documents)


class FakeDatabase:
    def __init__(self):
        self.collections = {}

    def __getitem__(self, name):
        if name not in self.collections:
            self.collections[name] = FakeCollection()
        return self.collections[name]


class SMTPServerStub:
    def __init__(self, login_error=None):
        self.calls = []
        self.login_error = login_error
        self.exit_state = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.exit_state = (exc_type, exc_value, traceback)
        return False

    def ehlo(self):
        self.calls.append(("ehlo",))
        return 250, b"ok"

    def starttls(self, context):
        self.calls.append(("starttls", context))

    def login(self, user, password):
        self.calls.append(("login", user, password))
        if self.login_error is not None:
            raise self.login_error

    def send_message(self, message):
        self.calls.append(("send_message", message))
        return {}


class AuthFlowTests(unittest.TestCase):
    def test_registration_login_recovery_and_logout(self):
        database = FakeDatabase()
        secret = "unit-test-auth-secret-that-is-long-enough"
        settings = type("SettingsStub", (), {"is_auth_configured": True, "auth_secret_key": secret})()
        sent_codes = {}

        application = FastAPI()
        application.include_router(auth.router)
        application.include_router(chat.router)
        application.include_router(documents.router)

        with (
            patch.object(auth, "_database", return_value=database),
            patch.object(auth, "get_settings", return_value=settings),
            patch.object(auth_service, "get_settings", return_value=settings),
            patch.object(
                auth,
                "send_otp_email",
                side_effect=lambda email, code, purpose: sent_codes.__setitem__(
                    (email, purpose), code
                ),
            ),
        ):
            auth._indexes_ready = False
            with TestClient(application) as client:
                self.assertTrue(
                    client.get("/api/auth/setup-status").json()["registration_required"]
                )
                register = client.post(
                    "/api/auth/register",
                    json={
                        "name": "Ada Lovelace",
                        "email": "ADA@example.com",
                        "password": "StrongPass1!",
                    },
                )
                self.assertEqual(register.status_code, 201)
                initial_code = sent_codes[("ada@example.com", "register")]
                self.assertEqual(
                    client.post(
                        "/api/auth/resend-otp",
                        json={"email": "ada@example.com", "purpose": "register"},
                    ).status_code,
                    200,
                )
                active_code = sent_codes[("ada@example.com", "register")]
                self.assertTrue(
                    database["auth_otps"].find_one(
                        {"code_hash": auth_service.otp_digest(
                            "ada@example.com", "register", initial_code
                        )}
                    )["used_at"]
                )
                active_challenge = auth._active_challenge(
                    database, "ada@example.com", "register"
                )
                self.assertEqual(
                    active_challenge["code_hash"],
                    auth_service.otp_digest(
                        "ada@example.com", "register", active_code
                    ),
                )
                self.assertEqual(
                    client.post(
                        "/api/auth/verify-email",
                        json={
                            "email": "ada@example.com",
                            "code": "000000" if active_code != "000000" else "000001",
                        },
                    ).status_code,
                    400,
                )
                self.assertEqual(
                    client.post(
                        "/api/auth/login",
                        json={"email": "ada@example.com", "password": "StrongPass1!"},
                    ).status_code,
                    403,
                )

                verified = client.post(
                    "/api/auth/verify-email",
                    json={
                        "email": "ada@example.com",
                        "code": active_code,
                    },
                )
                self.assertEqual(verified.status_code, 200)
                self.assertFalse(
                    client.get("/api/auth/setup-status").json()["registration_required"]
                )
                self.assertEqual(
                    client.post(
                        "/api/auth/verify-email",
                        json={
                            "email": "ada@example.com",
                            "code": active_code,
                        },
                    ).status_code,
                    400,
                )

                login = client.post(
                    "/api/auth/login",
                    json={"email": "ada@example.com", "password": "StrongPass1!"},
                )
                self.assertEqual(login.status_code, 200)
                self.assertTrue(client.cookies.get(auth.SESSION_COOKIE))
                self.assertIn("httponly", login.headers["set-cookie"].lower())
                self.assertIn("samesite=strict", login.headers["set-cookie"].lower())
                self.assertEqual(client.get("/api/auth/me").json()["user"]["name"], "Ada Lovelace")

                forgot = client.post(
                    "/api/auth/forgot-password", json={"email": "ada@example.com"}
                )
                self.assertEqual(forgot.status_code, 200)
                reset_code = sent_codes[("ada@example.com", "password_reset")]
                grant_response = client.post(
                    "/api/auth/verify-password-otp",
                    json={"email": "ada@example.com", "code": reset_code},
                )
                self.assertEqual(grant_response.status_code, 200)
                reset = client.post(
                    "/api/auth/reset-password",
                    json={
                        "reset_token": grant_response.json()["reset_token"],
                        "password": "NewStrongPass2!",
                        "confirm_password": "NewStrongPass2!",
                    },
                )
                self.assertEqual(reset.status_code, 200)
                self.assertEqual(
                    client.post(
                        "/api/auth/reset-password",
                        json={
                            "reset_token": grant_response.json()["reset_token"],
                            "password": "OtherStrongPass3!",
                            "confirm_password": "OtherStrongPass3!",
                        },
                    ).status_code,
                    400,
                )
                self.assertEqual(client.get("/api/auth/me").status_code, 401)

                self.assertEqual(
                    client.post(
                        "/api/auth/login",
                        json={"email": "ada@example.com", "password": "NewStrongPass2!"},
                    ).status_code,
                    200,
                )
                self.assertEqual(client.post("/api/auth/logout").status_code, 200)
                self.assertEqual(client.get("/api/auth/me").status_code, 401)
                self.assertEqual(client.get("/api/documents").status_code, 401)
                self.assertEqual(
                    client.post("/api/chat", json={"question": "hello"}).status_code, 401
                )

    def test_password_strength_and_otp_expiry_are_validated(self):
        with self.assertRaises(ValueError):
            auth.RegisterRequest(
                name="Ada",
                email="ada@example.com",
                password="weak-password",
            )
        database = FakeDatabase()
        settings = type(
            "SettingsStub",
            (),
            {"is_auth_configured": True, "auth_secret_key": "test-key-long-enough-for-otp-hmac"},
        )()
        with patch.object(auth_service, "get_settings", return_value=settings):
            challenge = auth_service.make_otp_document(
                "ada@example.com", "register", "123456", datetime.now(timezone.utc)
            )
        challenge["expires_at"] = datetime.now(timezone.utc) - timedelta(seconds=1)
        database["auth_otps"].insert_one(challenge)
        self.assertIsNone(auth._active_challenge(database, "ada@example.com", "register"))

    def test_otp_send_limit_is_enforced(self):
        database = FakeDatabase()
        settings = type(
            "SettingsStub",
            (),
            {"is_auth_configured": True, "auth_secret_key": "test-key-long-enough-for-otp-hmac"},
        )()
        with (
            patch.object(auth, "get_settings", return_value=settings),
            patch.object(auth, "send_otp_email") as send_email,
        ):
            for _ in range(auth.OTP_MAX_SENDS):
                auth._send_new_otp(database, "ada@example.com", "register")
            with self.assertRaises(HTTPException) as raised:
                auth._send_new_otp(database, "ada@example.com", "register")
        self.assertEqual(send_email.call_count, auth.OTP_MAX_SENDS)
        self.assertEqual(raised.exception.status_code, 429)

    def test_forgot_password_returns_503_when_smtp_delivery_fails(self):
        database = FakeDatabase()
        database["users"].insert_one(
            {"email": "ada@example.com", "is_verified": True}
        )
        secret = "unit-test-auth-secret-that-is-long-enough"
        settings = type(
            "SettingsStub",
            (),
            {"is_auth_configured": True, "auth_secret_key": secret},
        )()
        application = FastAPI()
        application.include_router(auth.router)

        with (
            patch.object(auth, "_database", return_value=database),
            patch.object(auth, "get_settings", return_value=settings),
            patch.object(auth_service, "get_settings", return_value=settings),
            patch.object(
                auth,
                "send_otp_email",
                side_effect=smtplib.SMTPServerDisconnected("connection closed"),
            ),
        ):
            auth._indexes_ready = False
            with TestClient(application) as client:
                response = client.post(
                    "/api/auth/forgot-password",
                    json={"email": "ada@example.com"},
                )

        self.assertEqual(response.status_code, 503)

    def test_registration_returns_503_when_smtp_delivery_fails(self):
        database = FakeDatabase()
        secret = "unit-test-auth-secret-that-is-long-enough"
        settings = type(
            "SettingsStub",
            (),
            {"is_auth_configured": True, "auth_secret_key": secret},
        )()
        application = FastAPI()
        application.include_router(auth.router)

        with (
            patch.object(auth, "_database", return_value=database),
            patch.object(auth, "get_settings", return_value=settings),
            patch.object(auth_service, "get_settings", return_value=settings),
            patch.object(
                auth,
                "send_otp_email",
                side_effect=smtplib.SMTPServerDisconnected("connection closed"),
            ),
        ):
            auth._indexes_ready = False
            with TestClient(application) as client:
                response = client.post(
                    "/api/auth/register",
                    json={
                        "name": "Ada Lovelace",
                        "email": "ada@example.com",
                        "password": "StrongPass1!",
                    },
                )

        self.assertEqual(response.status_code, 503)

    def test_forgot_password_is_generic_and_does_not_send_for_unverified_user(self):
        database = FakeDatabase()
        database["users"].insert_one(
            {"email": "ada@example.com", "is_verified": False}
        )
        settings = type(
            "SettingsStub",
            (),
            {"is_auth_configured": True, "auth_secret_key": "unit-test-secret"},
        )()
        application = FastAPI()
        application.include_router(auth.router)

        with (
            patch.object(auth, "_database", return_value=database),
            patch.object(auth, "get_settings", return_value=settings),
            patch.object(auth, "send_otp_email") as send_email,
        ):
            with TestClient(application) as client:
                response = client.post(
                    "/api/auth/forgot-password",
                    json={"email": "ada@example.com"},
                )

        self.assertEqual(response.status_code, 200)
        send_email.assert_not_called()


class SMTPEmailServiceTests(unittest.TestCase):
    def test_send_otp_uses_starttls_auth_and_smtp_accepted_message(self):
        settings = type(
            "SettingsStub",
            (),
            {
                "email_provider": "smtp",
                "brevo_sender_name": "KnowPDF",
                "smtp_host": " smtp.gmail.com ",
                "smtp_port": 587,
                "smtp_user": " sender@example.com ",
                "smtp_password": " abcd efgh ijkl mnop ",
                "smtp_from_email": " sender@example.com ",
            },
        )()
        server = SMTPServerStub()

        with self.assertLogs(auth_service.logger, level="INFO") as captured_logs:
            with (
                patch.object(auth_service, "get_settings", return_value=settings),
                patch.object(auth_service.smtplib, "SMTP", return_value=server) as smtp,
            ):
                auth_service.send_otp_email(
                    "recipient@example.com", "123456", "register"
                )

        smtp.assert_called_once_with("smtp.gmail.com", 587, timeout=20)
        logs = "\n".join(captured_logs.output)
        self.assertIn("STARTTLS", logs)
        self.assertIn("authentication succeeded", logs)
        self.assertIn("server accepted OTP email", logs)
        for secret_value in (
            "sender@example.com",
            "abcdefghijklmnop",
            "123456",
            "recipient@example.com",
        ):
            self.assertNotIn(secret_value, logs)
        self.assertEqual(
            [call[0] for call in server.calls],
            ["ehlo", "starttls", "ehlo", "login", "send_message"],
        )
        self.assertEqual(
            server.calls[3],
            ("login", "sender@example.com", "abcdefghijklmnop"),
        )

    def test_send_otp_propagates_smtp_login_failure_without_sending(self):
        settings = type(
            "SettingsStub",
            (),
            {
                "email_provider": "smtp",
                "brevo_sender_name": "KnowPDF",
                "smtp_host": "smtp.gmail.com",
                "smtp_port": 587,
                "smtp_user": "sender@example.com",
                "smtp_password": "abcdefghijklmnop",
                "smtp_from_email": "sender@example.com",
            },
        )()
        server = SMTPServerStub(
            login_error=smtplib.SMTPServerDisconnected("connection closed")
        )
        with (
            patch.object(auth_service, "get_settings", return_value=settings),
            patch.object(auth_service.smtplib, "SMTP", return_value=server),
            self.assertRaises(smtplib.SMTPServerDisconnected),
        ):
            auth_service.send_otp_email("recipient@example.com", "123456", "password_reset")

        self.assertNotIn("send_message", [call[0] for call in server.calls])
        self.assertIsNotNone(server.exit_state[0])

    def test_brevo_https_sends_html_and_text_otp_email(self):
        settings = type(
            "SettingsStub",
            (),
            {
                "email_provider": "brevo",
                "brevo_api_key": "xkeysib-test-secret-value",
                "brevo_sender_email": "sender@example.com",
                "brevo_sender_name": "KnowPDF",
                "email_timeout_seconds": 15,
            },
        )()
        response = type("ResponseStub", (), {"status_code": 201})()

        with self.assertLogs(auth_service.logger, level="INFO") as captured_logs:
            with (
                patch.object(auth_service, "get_settings", return_value=settings),
                patch.object(auth_service.httpx, "post", return_value=response) as post,
                patch.object(auth_service.smtplib, "SMTP") as smtp,
            ):
                auth_service.send_otp_email("recipient@example.com", "654321", "register")

        smtp.assert_not_called()
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], auth_service.BREVO_API_URL)
        self.assertEqual(post.call_args.kwargs["headers"]["api-key"], "xkeysib-test-secret-value")
        self.assertEqual(post.call_args.kwargs["timeout"], 15)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["sender"], {"name": "KnowPDF", "email": "sender@example.com"})
        self.assertEqual(payload["to"], [{"email": "recipient@example.com"}])
        self.assertIn("654321", payload["textContent"])
        self.assertIn("654321", payload["htmlContent"])
        self.assertIn("5 minutes", payload["htmlContent"])
        logs = "\n".join(captured_logs.output)
        self.assertIn("Brevo accepted OTP email", logs)
        for secret in ("xkeysib-test-secret-value", "654321", "recipient@example.com"):
            self.assertNotIn(secret, logs)

    def test_brevo_https_raises_on_api_error_status(self):
        settings = type(
            "SettingsStub",
            (),
            {
                "email_provider": "brevo",
                "brevo_api_key": "xkeysib-test-secret-value",
                "brevo_sender_email": "sender@example.com",
                "brevo_sender_name": "KnowPDF",
                "email_timeout_seconds": 15,
            },
        )()
        response = type("ResponseStub", (), {"status_code": 401})()

        with (
            patch.object(auth_service, "get_settings", return_value=settings),
            patch.object(auth_service.httpx, "post", return_value=response),
            self.assertRaises(RuntimeError) as ctx,
        ):
            auth_service.send_otp_email("recipient@example.com", "112233", "password_reset")

        self.assertIn("401", str(ctx.exception))
        self.assertNotIn("xkeysib-test-secret-value", str(ctx.exception))
        self.assertNotIn("112233", str(ctx.exception))

    def test_brevo_https_raises_on_timeout(self):
        settings = type(
            "SettingsStub",
            (),
            {
                "email_provider": "brevo",
                "brevo_api_key": "xkeysib-test-secret-value",
                "brevo_sender_email": "sender@example.com",
                "brevo_sender_name": "KnowPDF",
                "email_timeout_seconds": 10,
            },
        )()

        with (
            patch.object(auth_service, "get_settings", return_value=settings),
            patch.object(
                auth_service.httpx,
                "post",
                side_effect=auth_service.httpx.TimeoutException("timed out"),
            ),
            self.assertRaises(RuntimeError),
        ):
            auth_service.send_otp_email("recipient@example.com", "223344", "login")

    def test_brevo_requires_api_key_and_sender_email(self):
        settings = type(
            "SettingsStub",
            (),
            {
                "email_provider": "brevo",
                "brevo_api_key": "",
                "brevo_sender_email": "",
                "brevo_sender_name": "KnowPDF",
                "email_timeout_seconds": 15,
            },
        )()

        with (
            patch.object(auth_service, "get_settings", return_value=settings),
            self.assertRaises(RuntimeError),
        ):
            auth_service.send_otp_email("recipient@example.com", "334455", "register")

    def test_smtp_port_465_uses_implicit_ssl(self):
        settings = type(
            "SettingsStub",
            (),
            {
                "email_provider": "smtp",
                "smtp_host": "smtp.gmail.com",
                "smtp_port": 465,
                "smtp_user": "sender@example.com",
                "smtp_password": "abcdefghijklmnop",
                "smtp_from_email": "sender@example.com",
                "smtp_timeout_seconds": 20,
            },
        )()
        server = SMTPServerStub()

        with (
            patch.object(auth_service, "get_settings", return_value=settings),
            patch.object(auth_service.smtplib, "SMTP_SSL", return_value=server) as smtp_ssl,
            patch.object(auth_service.smtplib, "SMTP") as smtp,
        ):
            auth_service.send_otp_email("recipient@example.com", "123456", "register")

        smtp.assert_not_called()
        smtp_ssl.assert_called_once()
        self.assertEqual(
            [call[0] for call in server.calls],
            ["ehlo", "login", "send_message"],
        )


if __name__ == "__main__":
    unittest.main()
