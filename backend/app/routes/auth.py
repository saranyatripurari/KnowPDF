"""Registration, email verification, login, and password recovery endpoints."""

from datetime import timedelta
import hmac
import logging
import re
import secrets
import smtplib
import threading
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, model_validator
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.config import get_settings
from app.database import get_db_manager
from app.services.auth_service import (
    ensure_auth_indexes,
    hash_password,
    make_otp_document,
    new_otp,
    otp_digest,
    send_otp_email,
    token_digest,
    utc_now,
    verify_password,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["Authentication"])

SESSION_COOKIE = "pdf_rag_session"
SESSION_DAYS = 7
OTP_MAX_ATTEMPTS = 5
OTP_MAX_SENDS = 3
OTP_SEND_WINDOW = timedelta(minutes=15)
RESET_GRANT_LIFETIME = timedelta(minutes=10)
_indexes_ready = False
_indexes_lock = threading.Lock()


class AuthModel(BaseModel):
    @classmethod
    def clean_email(cls, value: str) -> str:
        value = value.strip().lower()
        if len(value) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("Enter a valid email address.")
        return value


class RegisterRequest(AuthModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=10, max_length=72)

    @model_validator(mode="after")
    def validate_registration(self) -> "RegisterRequest":
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("Name cannot be empty.")
        self.email = self.clean_email(self.email)
        validate_password_strength(self.password)
        return self


class EmailRequest(AuthModel):
    email: str = Field(min_length=3, max_length=254)

    @model_validator(mode="after")
    def normalize_email(self) -> "EmailRequest":
        self.email = self.clean_email(self.email)
        return self


class LoginRequest(EmailRequest):
    password: str = Field(min_length=1, max_length=72)


class OtpRequest(EmailRequest):
    purpose: Literal["register", "password_reset"]


class VerifyOtpRequest(EmailRequest):
    code: str = Field(pattern=r"^\d{6}$")


class ResetPasswordRequest(BaseModel):
    reset_token: str = Field(min_length=32, max_length=128)
    password: str = Field(min_length=10, max_length=72)
    confirm_password: str = Field(min_length=10, max_length=72)

    @model_validator(mode="after")
    def validate_passwords(self) -> "ResetPasswordRequest":
        validate_password_strength(self.password)
        if self.password != self.confirm_password:
            raise ValueError("Passwords do not match.")
        return self


def validate_password_strength(password: str) -> None:
    if len(password.encode("utf-8")) > 72:
        raise ValueError("Password must be no more than 72 UTF-8 bytes.")
    if not (
        len(password) >= 10
        and re.search(r"[a-z]", password)
        and re.search(r"[A-Z]", password)
        and re.search(r"\d", password)
        and re.search(r"[^A-Za-z0-9]", password)
    ):
        raise ValueError(
            "Password must be at least 10 characters and include uppercase, lowercase, "
            "a number, and a special character."
        )


def _database():
    global _indexes_ready
    try:
        database = get_db_manager().get_database()
        if not _indexes_ready:
            with _indexes_lock:
                if not _indexes_ready:
                    ensure_auth_indexes(database)
                    _indexes_ready = True
        return database
    except (RuntimeError, PyMongoError) as exc:
        logger.warning("Authentication database unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication storage is currently unavailable.",
        ) from exc


def _require_auth_configuration() -> None:
    if not get_settings().is_auth_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured. Set AUTH_SECRET_KEY.",
        )


def _send_new_otp(database, email: str, purpose: str) -> None:
    _require_auth_configuration()
    now = utc_now()
    recent_count = database["auth_otps"].count_documents(
        {"email": email, "purpose": purpose, "created_at": {"$gte": now - OTP_SEND_WINDOW}}
    )
    if recent_count >= OTP_MAX_SENDS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many codes requested. Please wait 15 minutes before trying again.",
        )

    otp = new_otp()
    database["auth_otps"].update_many(
        {"email": email, "purpose": purpose, "used_at": None},
        {"$set": {"used_at": now}},
    )
    database["auth_otps"].insert_one(make_otp_document(email, purpose, otp, now))
    try:
        send_otp_email(email, otp, purpose)
    except (RuntimeError, OSError, smtplib.SMTPException) as exc:
        logger.warning("Authentication email delivery failed: %s", exc.__class__.__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Email delivery is temporarily unavailable. Please try again later.",
        ) from exc


def _active_challenge(database, email: str, purpose: str) -> Optional[dict]:
    now = utc_now()
    challenge = database["auth_otps"].find_one(
        {
            "email": email,
            "purpose": purpose,
            "used_at": None,
            "expires_at": {"$gt": now},
        },
        sort=[("created_at", -1)],
    )
    if challenge and challenge.get("attempts", 0) >= OTP_MAX_ATTEMPTS:
        return None
    return challenge


def _check_challenge(database, email: str, purpose: str, code: str) -> dict:
    challenge = _active_challenge(database, email, purpose)
    if not challenge:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The code is invalid or expired. Request a new code and try again.",
        )

    current_attempt = database["auth_otps"].find_one_and_update(
        {
            "_id": challenge["_id"],
            "attempts": challenge.get("attempts", 0),
            "used_at": None,
            "expires_at": {"$gt": utc_now()},
        },
        {"$inc": {"attempts": 1}},
        return_document=True,
    )
    if not current_attempt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The code is invalid or expired. Request a new code and try again.",
        )

    expected = otp_digest(email, purpose, code)
    if not hmac.compare_digest(current_attempt["code_hash"], expected):
        remaining = max(0, OTP_MAX_ATTEMPTS - current_attempt["attempts"])
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Incorrect code. {remaining} attempt(s) remaining.",
        )
    consumed = database["auth_otps"].find_one_and_update(
        {
            "_id": current_attempt["_id"],
            "used_at": None,
            "expires_at": {"$gt": utc_now()},
        },
        {"$set": {"used_at": utc_now()}},
        return_document=True,
    )
    if not consumed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The code is invalid or expired. Request a new code and try again.",
        )
    return consumed


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest) -> dict:
    database = _database()
    _require_auth_configuration()
    if database["users"].find_one({"email": payload.email, "is_verified": True}):
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    if database["users"].find_one({"email": payload.email, "is_verified": False}):
        raise HTTPException(
            status_code=409,
            detail="Registration is already pending. Resend your verification code.",
        )

    now = utc_now()
    try:
        database["users"].insert_one(
            {
                "name": payload.name,
                "email": payload.email,
                "password_hash": hash_password(payload.password),
                "is_verified": False,
                "created_at": now,
                "updated_at": now,
            }
        )
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists or is pending verification.",
        ) from exc

    _send_new_otp(database, payload.email, "register")
    return {"message": "A 6-digit verification code was sent to your email."}


@router.post("/verify-email")
def verify_email(payload: VerifyOtpRequest) -> dict:
    database = _database()
    _require_auth_configuration()
    user = database["users"].find_one({"email": payload.email, "is_verified": False})
    if not user:
        raise HTTPException(status_code=400, detail="No pending registration exists for this email.")
    challenge = _check_challenge(database, payload.email, "register", payload.code)
    database["users"].update_one(
        {"_id": user["_id"], "is_verified": False},
        {"$set": {"is_verified": True, "updated_at": utc_now()}},
    )
    return {"message": "Email verified. You can now log in."}


@router.post("/resend-otp")
def resend_otp(payload: OtpRequest) -> dict:
    database = _database()
    _require_auth_configuration()
    user = database["users"].find_one({"email": payload.email})
    permitted = (
        bool(user and not user.get("is_verified"))
        if payload.purpose == "register"
        else bool(user and user.get("is_verified"))
    )
    if permitted:
        _send_new_otp(database, payload.email, payload.purpose)
    return {"message": "If the account is eligible, a new code has been sent."}


@router.post("/login")
def login(payload: LoginRequest, request: Request, response: Response) -> dict:
    _require_auth_configuration()
    database = _database()
    user = database["users"].find_one({"email": payload.email})
    if not user or not verify_password(payload.password, user.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    if not user.get("is_verified"):
        raise HTTPException(status_code=403, detail="Verify your email address before logging in.")

    now = utc_now()
    token = secrets.token_urlsafe(48)
    expires_at = now + timedelta(days=SESSION_DAYS)
    database["auth_sessions"].insert_one(
        {
            "token_hash": token_digest(token),
            "user_id": user["_id"],
            "email": user["email"],
            "created_at": now,
            "expires_at": expires_at,
        }
    )
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=int(timedelta(days=SESSION_DAYS).total_seconds()),
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/",
    )
    return {
        "user": {
            "id": str(user["_id"]),
            "name": user["name"],
            "email": user["email"],
        }
    }


def require_authenticated_user(request: Request) -> dict:
    _require_auth_configuration()
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required.")
    database = _database()
    session = database["auth_sessions"].find_one(
        {"token_hash": token_digest(token), "expires_at": {"$gt": utc_now()}}
    )
    if not session:
        raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
    user = database["users"].find_one(
        {"_id": session["user_id"], "is_verified": True},
        {"name": 1, "email": 1},
    )
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return {
        "id": str(session["user_id"]),
        "name": user["name"],
        "email": user["email"],
    }


@router.get("/me")
def current_user(user: dict = Depends(require_authenticated_user)) -> dict:
    return {
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
        }
    }


@router.get("/setup-status")
def setup_status() -> dict:
    """Tell the frontend whether it should start on first-time account creation."""
    _require_auth_configuration()
    database = _database()
    verified_users = database["users"].count_documents({"is_verified": True})
    return {"registration_required": verified_users == 0}


@router.post("/forgot-password")
def forgot_password(payload: EmailRequest) -> dict:
    database = _database()
    _require_auth_configuration()
    user = database["users"].find_one({"email": payload.email, "is_verified": True})
    if user:
        _send_new_otp(database, payload.email, "password_reset")
    return {"message": "If a verified account exists, a password reset code has been sent."}


@router.post("/verify-password-otp")
def verify_password_otp(payload: VerifyOtpRequest) -> dict:
    _require_auth_configuration()
    database = _database()
    user = database["users"].find_one({"email": payload.email, "is_verified": True})
    if not user:
        raise HTTPException(status_code=400, detail="The code is invalid or expired.")

    challenge = _check_challenge(database, payload.email, "password_reset", payload.code)
    token = secrets.token_urlsafe(48)
    now = utc_now()
    database["auth_otps"].insert_one(
        {
            "email": payload.email,
            "purpose": "password_reset_grant",
            "token_hash": token_digest(token),
            "created_at": now,
            "expires_at": now + RESET_GRANT_LIFETIME,
            "purge_at": now + RESET_GRANT_LIFETIME,
            "used_at": None,
        }
    )
    return {"reset_token": token}


@router.post("/reset-password")
def reset_password(payload: ResetPasswordRequest) -> dict:
    _require_auth_configuration()
    database = _database()
    grant = database["auth_otps"].find_one_and_update(
        {
            "purpose": "password_reset_grant",
            "token_hash": token_digest(payload.reset_token),
            "used_at": None,
            "expires_at": {"$gt": utc_now()},
        },
        {"$set": {"used_at": utc_now()}},
        return_document=True,
    )
    if not grant:
        raise HTTPException(
            status_code=400,
            detail="Password reset authorization is invalid or expired. Request a new code.",
        )
    updated = database["users"].update_one(
        {"email": grant["email"], "is_verified": True},
        {"$set": {"password_hash": hash_password(payload.password), "updated_at": utc_now()}},
    )
    if not updated.matched_count:
        raise HTTPException(status_code=400, detail="The account for this reset link no longer exists.")
    database["auth_sessions"].delete_many({"email": grant["email"]})
    return {"message": "Password updated. You can now log in with your new password."}


@router.post("/logout")
def logout(request: Request, response: Response) -> dict:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        _database()["auth_sessions"].delete_one({"token_hash": token_digest(token)})
    response.delete_cookie(
        SESSION_COOKIE,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/",
    )
    return {"message": "You have been logged out."}
