"""Security helpers and Gmail email delivery for authentication."""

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
import httpx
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


def _build_otp_content(otp: str, purpose: str) -> tuple[str, str]:
    """Build subject and plain-text body for an OTP email."""
    action = "verify your email address" if purpose == "register" else "reset your password"
    subject = "Your PDF RAG Assistant verification code"
    body = (
        f"Your code to {action} is {otp}.\n\n"
        "It expires in 5 minutes. If you did not request this code, you can ignore this email."
    )
    return subject, body


def _resolve_email_provider(settings) -> str:
    """Select the active Gmail delivery backend without exposing credentials."""
    configured = (getattr(settings, "email_provider", "auto") or "auto").strip().lower()
    if configured in ("gmail_webhook", "smtp"):
        return configured

    # auto mode: prefer Google Apps Script HTTPS webhook on Render free tier
    webhook_url = (getattr(settings, "gmail_webhook_url", "") or "").strip()
    webhook_secret = (getattr(settings, "gmail_webhook_secret", "") or "").strip()
    if webhook_url.startswith("https://") and webhook_secret:
        return "gmail_webhook"
    return "smtp"


def _send_via_gmail_webhook(
    settings, email: str, subject: str, body: str, purpose: str
) -> None:
    """Deliver an OTP through a free Google Apps Script Web App over HTTPS (port 443).

    This uses only your existing Gmail account and bypasses Render Free tier's
    outbound SMTP port restrictions (25, 465, 587).
    """
    webhook_url = (getattr(settings, "gmail_webhook_url", "") or "").strip()
    webhook_secret = (getattr(settings, "gmail_webhook_secret", "") or "").strip()
    timeout = int(getattr(settings, "smtp_timeout_seconds", 20))

    if not webhook_url.startswith("https://") or not webhook_secret:
        raise RuntimeError(
            "Gmail HTTPS webhook is not configured. Set GMAIL_WEBHOOK_URL and GMAIL_WEBHOOK_SECRET."
        )

    payload = {
        "secret": webhook_secret,
        "to": email,
        "subject": subject,
        "body": body,
    }

    logger.info("Gmail HTTPS webhook send starting (purpose=%s)", purpose)
    try:
        # Google Apps Script web apps respond with a 302 redirect on POST.
        response = httpx.post(
            webhook_url,
            json=payload,
            timeout=timeout,
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        logger.error(
            "Gmail HTTPS webhook delivery failed (purpose=%s, stage=request, error=%s)",
            purpose,
            type(exc).__name__,
        )
        raise RuntimeError("Gmail HTTPS webhook delivery failed due to a network error.") from exc

    if response.status_code >= 400:
        logger.error(
            "Gmail HTTPS webhook delivery failed (purpose=%s, stage=response, status=%d)",
            purpose,
            response.status_code,
        )
        raise RuntimeError(
            f"Gmail HTTPS webhook rejected request (HTTP {response.status_code})."
        )

    try:
        data = response.json()
    except ValueError as exc:
        logger.error(
            "Gmail HTTPS webhook delivery failed (purpose=%s, stage=parse, status=%d)",
            purpose,
            response.status_code,
        )
        raise RuntimeError(
            "Gmail HTTPS webhook returned a non-JSON response. Check Web App deployment permissions."
        ) from exc

    if not data.get("ok"):
        logger.error(
            "Gmail HTTPS webhook delivery failed (purpose=%s, stage=app_error)",
            purpose,
        )
        raise RuntimeError("Gmail HTTPS webhook reported a delivery error.")

    logger.info("Gmail HTTPS webhook accepted OTP email (purpose=%s)", purpose)


def _send_via_smtp(settings, email: str, subject: str, body: str, purpose: str) -> None:
    """Deliver an OTP through Gmail SMTP using implicit TLS (port 465) or STARTTLS (port 587)."""
    smtp_host = settings.smtp_host.strip()
    smtp_port = int(settings.smtp_port)
    smtp_user = settings.smtp_user.strip()
    smtp_password = "".join(settings.smtp_password.split())
    smtp_from_email = settings.smtp_from_email.strip()
    timeout = int(getattr(settings, "smtp_timeout_seconds", 20))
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

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = smtp_from_email
    message["To"] = email
    message.set_content(body)

    use_ssl = smtp_port == 465
    stage = "connect"
    try:
        logger.info(
            "SMTP connection starting (host=%s, port=%d, ssl=%s, purpose=%s)",
            smtp_host,
            smtp_port,
            use_ssl,
            purpose,
        )
        smtp_ctx = (
            smtplib.SMTP_SSL(
                smtp_host,
                smtp_port,
                timeout=timeout,
                context=ssl.create_default_context(),
            )
            if use_ssl
            else smtplib.SMTP(smtp_host, smtp_port, timeout=timeout)
        )
        with smtp_ctx as server:
            logger.info("SMTP connection established (purpose=%s)", purpose)
            stage = "ehlo"
            code, response = server.ehlo()
            if code != 250:
                raise smtplib.SMTPHeloError(code, response)

            if not use_ssl:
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
        errno = getattr(exc, "errno", None)
        logger.error(
            "SMTP OTP delivery failed (purpose=%s, stage=%s, error=%s, errno=%s)",
            purpose,
            stage,
            type(exc).__name__,
            errno,
        )
        raise


def send_otp_email(email: str, otp: str, purpose: str) -> None:
    """Deliver an OTP via free Gmail HTTPS webhook (port 443) or Gmail SMTP."""
    settings = get_settings()
    subject, body = _build_otp_content(otp, purpose)
    provider = _resolve_email_provider(settings)

    if provider == "gmail_webhook":
        _send_via_gmail_webhook(settings, email, subject, body, purpose)
    else:
        _send_via_smtp(settings, email, subject, body, purpose)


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
