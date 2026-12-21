"""Security helpers and email delivery for authentication."""

from datetime import datetime, timezone
from email.message import EmailMessage
import hashlib
import hmac
import html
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

BREVO_API_URL = "https://api.brevo.com/v3/smtp/email"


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


def _build_otp_content(otp: str, purpose: str, sender_name: str = "KnowPDF") -> tuple[str, str, str]:
    """Build subject, plain-text body, and HTML body for an OTP email."""
    if purpose == "register":
        action = "verify your email address"
        heading = "Verify your email address"
    elif purpose == "login":
        action = "complete your sign in"
        heading = "Your sign-in verification code"
    else:
        action = "reset your password"
        heading = "Reset your password"

    safe_app_name = html.escape(sender_name or "KnowPDF")
    safe_action = html.escape(action)
    safe_heading = html.escape(heading)
    safe_otp = html.escape(otp)

    subject = f"Your {sender_name or 'KnowPDF'} verification code"
    text_body = (
        f"Your code to {action} is {otp}.\n\n"
        "It expires in 5 minutes. If you did not request this code, you can ignore this email."
    )
    html_body = (
        "<!DOCTYPE html>"
        "<html lang=\"en\">"
        "<body style=\"margin:0;padding:24px;background-color:#f4f6f9;font-family:Arial,Helvetica,sans-serif;color:#1f2937;\">"
        "<table role=\"presentation\" width=\"100%\" cellspacing=\"0\" cellpadding=\"0\" style=\"max-width:520px;margin:0 auto;background:#ffffff;border-radius:10px;border:1px solid #e5e7eb;overflow:hidden;\">"
        "<tr><td style=\"padding:24px 28px 12px 28px;border-bottom:1px solid #f1f5f9;\">"
        f"<div style=\"font-size:18px;font-weight:700;color:#111827;\">{safe_app_name}</div>"
        "</td></tr>"
        "<tr><td style=\"padding:24px 28px;\">"
        f"<h1 style=\"margin:0 0 12px 0;font-size:20px;font-weight:600;color:#111827;\">{safe_heading}</h1>"
        f"<p style=\"margin:0 0 20px 0;font-size:15px;line-height:1.5;color:#374151;\">Use the verification code below to {safe_action}:</p>"
        f"<div style=\"margin:0 0 20px 0;padding:16px 20px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;text-align:center;font-size:30px;font-weight:700;letter-spacing:8px;color:#111827;\">{safe_otp}</div>"
        "<p style=\"margin:0 0 8px 0;font-size:14px;line-height:1.5;color:#4b5563;\">This code expires in <strong>5 minutes</strong> and can only be used once.</p>"
        "<p style=\"margin:0;font-size:13px;line-height:1.5;color:#6b7280;\">If you did not request this code, you can safely ignore this email.</p>"
        "</td></tr>"
        "</table>"
        "</body>"
        "</html>"
    )
    return subject, text_body, html_body


def _resolve_email_provider(settings) -> str:
    """Resolve the explicitly configured email delivery provider."""
    configured = (getattr(settings, "email_provider", "brevo") or "brevo").strip().lower()
    if configured == "smtp":
        return "smtp"
    return "brevo"


def _send_via_brevo(
    settings,
    email: str,
    subject: str,
    text_body: str,
    html_body: str,
    purpose: str,
) -> None:
    """Deliver an OTP email over HTTPS (port 443) via Brevo Transactional Email API."""
    api_key = (getattr(settings, "brevo_api_key", "") or "").strip()
    sender_email = (getattr(settings, "brevo_sender_email", "") or "").strip()
    sender_name = (getattr(settings, "brevo_sender_name", "KnowPDF") or "KnowPDF").strip()
    timeout = int(
        getattr(settings, "email_timeout_seconds", getattr(settings, "smtp_timeout_seconds", 20))
    )

    if not api_key or not sender_email:
        raise RuntimeError(
            "Brevo email delivery is not configured. Set BREVO_API_KEY and BREVO_SENDER_EMAIL."
        )
    if api_key.startswith("xsmtpsib-"):
        logger.error(
            "Brevo OTP delivery misconfigured (purpose=%s, error=smtp_key_provided_instead_of_api_key)",
            purpose,
        )
        raise RuntimeError(
            "BREVO_API_KEY must be a Brevo REST API key (starts with 'xkeysib-'), not an SMTP key ('xsmtpsib-')."
        )

    payload = {
        "sender": {"name": sender_name, "email": sender_email},
        "to": [{"email": email}],
        "subject": subject,
        "textContent": text_body,
        "htmlContent": html_body,
    }
    headers = {
        "api-key": api_key,
        "accept": "application/json",
        "content-type": "application/json",
    }

    logger.info("Brevo HTTPS email send starting (purpose=%s)", purpose)
    try:
        response = httpx.post(
            BREVO_API_URL,
            json=payload,
            headers=headers,
            timeout=timeout,
        )
    except httpx.TimeoutException as exc:
        logger.error(
            "Brevo OTP delivery failed (purpose=%s, stage=request, error=TimeoutException)",
            purpose,
        )
        raise RuntimeError("Brevo email delivery timed out.") from exc
    except httpx.HTTPError as exc:
        logger.error(
            "Brevo OTP delivery failed (purpose=%s, stage=request, error=%s)",
            purpose,
            type(exc).__name__,
        )
        raise RuntimeError("Brevo email delivery failed due to a network error.") from exc

    if response.status_code >= 400:
        brevo_code = None
        try:
            err_body = response.json()
            if isinstance(err_body, dict) and err_body.get("code"):
                brevo_code = str(err_body["code"])[:64]
        except (ValueError, AttributeError):
            pass
        logger.error(
            "Brevo OTP delivery failed (purpose=%s, stage=response, status=%d, code=%s)",
            purpose,
            response.status_code,
            brevo_code,
        )
        raise RuntimeError(f"Brevo email API rejected request (HTTP {response.status_code}).")

    logger.info(
        "Brevo accepted OTP email (purpose=%s, status=%d)",
        purpose,
        response.status_code,
    )


def _send_via_smtp(
    settings,
    email: str,
    subject: str,
    text_body: str,
    html_body: str,
    purpose: str,
) -> None:
    """Deliver an OTP through SMTP using implicit TLS (port 465) or STARTTLS (port 587)."""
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
    message.set_content(text_body)
    message.add_alternative(html_body, subtype="html")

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
    """Deliver an OTP via Brevo Transactional Email API (default) or explicit SMTP fallback."""
    settings = get_settings()
    sender_name = (getattr(settings, "brevo_sender_name", "KnowPDF") or "KnowPDF").strip()
    subject, text_body, html_body = _build_otp_content(otp, purpose, sender_name=sender_name)
    provider = _resolve_email_provider(settings)

    if provider == "smtp":
        _send_via_smtp(settings, email, subject, text_body, html_body, purpose)
    else:
        _send_via_brevo(settings, email, subject, text_body, html_body, purpose)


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
