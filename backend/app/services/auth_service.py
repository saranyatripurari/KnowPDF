"""Security helpers and email delivery for authentication."""

from datetime import datetime, timezone
from email.message import EmailMessage
import hashlib
import hmac
import logging
import secrets
import smtplib
import ssl
from typing import Any

import bcrypt
from pymongo.database import Database

from app.config import get_settings

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def ensure_auth_indexes(database: Database) -> None:
    """Create auth-only indexes without modifying document or chunk collections."""
    database["users"].create_index("email", unique=True)
    database["auth_otps"].create_index(
        [("email", 1), ("purpose", 1), ("created_at", -1)]
    )
    database["auth_otps"].create_index("purge_at", expireAfterSeconds=0)
    database["auth_sessions"].create_index("token_hash", unique=True)
    database["auth_sessions"].create_index("expires_at", expireAfterSeconds=0)
    database["chat_conversations"].create_index(
        [("owner_id", 1), ("updated_at", -1)]
    )
    database["chat_conversations"].create_index("conversation_id", unique=True)


def new_otp() -> str:
    """Generate an unbiased six-digit OTP, including possible leading zeroes."""
    return f"{secrets.randbelow(1_000_000):06d}"


def otp_digest(email: str, purpose: str, otp: str) -> str:
    """Key OTP hashes so a database-only leak cannot cheaply brute-force codes."""
    key = get_settings().auth_secret_key.encode("utf-8")
    message = f"{purpose}:{email}:{otp}".encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def token_digest(token: str) -> str:
    """Hash a random bearer token before storing it in MongoDB."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    """Hash a password with bcrypt."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    """Compare a password with its bcrypt hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        return False


def send_otp_email(email: str, otp: str, purpose: str) -> None:
    """Deliver an OTP through Gmail SMTP using STARTTLS."""
    settings = get_settings()
    smtp_host = settings.smtp_host.strip()
    smtp_user = settings.smtp_user.strip()
    smtp_password = "".join(settings.smtp_password.split())
    smtp_from_email = settings.smtp_from_email.strip()
    if not all(
        value.strip()
        for value in (
            smtp_host,
            smtp_user,
            smtp_password,
            smtp_from_email,
        )
    ):
        raise RuntimeError("Email delivery is not configured. Set the SMTP environment variables.")

    action = "verify your email address" if purpose == "register" else "reset your password"
    message = EmailMessage()
    message["Subject"] = "Your PDF RAG Assistant verification code"
    message["From"] = smtp_from_email
    message["To"] = email
    message.set_content(
        f"Your code to {action} is {otp}.\n\n"
        "It expires in 5 minutes. If you did not request this code, you can ignore this email."
    )

    stage = "connect"
    try:
        logger.info(
            "SMTP connection starting (host=%s, port=%d, purpose=%s)",
            smtp_host,
            settings.smtp_port,
            purpose,
        )
        with smtplib.SMTP(smtp_host, settings.smtp_port, timeout=20) as server:
            logger.info("SMTP connection established (purpose=%s)", purpose)
            stage = "ehlo"
            code, response = server.ehlo()
            if code != 250:
                raise smtplib.SMTPHeloError(code, response)

            stage = "starttls"
            server.starttls(context=ssl.create_default_context())
            logger.info("SMTP STARTTLS established (purpose=%s)", purpose)

            stage = "ehlo_after_starttls"
            code, response = server.ehlo()
            if code != 250:
                raise smtplib.SMTPHeloError(code, response)

            stage = "login"
            server.login(smtp_user, smtp_password)
            logger.info("SMTP authentication succeeded (purpose=%s)", purpose)

            stage = "send_message"
            logger.info("SMTP message send starting (purpose=%s)", purpose)
            refused = server.send_message(message)
            if refused:
                raise smtplib.SMTPException("SMTP server refused one or more recipients.")
            logger.info("SMTP server accepted OTP email (purpose=%s)", purpose)
    except (OSError, smtplib.SMTPException) as exc:
        logger.error(
            "SMTP OTP delivery failed (purpose=%s, stage=%s, error=%s)",
            purpose,
            stage,
            type(exc).__name__,
        )
        raise


def make_otp_document(email: str, purpose: str, otp: str, now: datetime) -> dict[str, Any]:
    """Build a database document for a single-use, five-minute OTP."""
    from datetime import timedelta

    return {
        "email": email,
        "purpose": purpose,
        "code_hash": otp_digest(email, purpose, otp),
        "created_at": now,
        "expires_at": now + timedelta(minutes=5),
        "purge_at": now + timedelta(minutes=15),
        "attempts": 0,
        "used_at": None,
    }
