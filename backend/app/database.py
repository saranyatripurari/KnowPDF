"""MongoDB Atlas connection manager with client reuse, DNS resilience, and index management."""

import logging
import threading
import time
from typing import Optional, Tuple

import certifi
from dns import resolver as dns_resolver
import pymongo
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import (
    AutoReconnect,
    ConfigurationError,
    ConnectionFailure,
    NetworkTimeout,
    OperationFailure,
    PyMongoError,
    ServerSelectionTimeoutError,
)
from pymongo.operations import SearchIndexModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Substrings indicating a transient DNS lookup failure during SRV/TXT resolution.
_DNS_ERROR_MARKERS = (
    "resolution lifetime expired",
    "dns operation timed out",
    "nameserver",
    "do53:",
    "timed out",
    "nonameservers",
    "servfail",
)

_TRANSIENT_PYMONGO_ERRORS = (
    AutoReconnect,
    NetworkTimeout,
    ServerSelectionTimeoutError,
    ConnectionFailure,
)


def is_dns_error(exc: Exception) -> bool:
    """Return True when an exception looks like a DNS resolution or timeout failure."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _DNS_ERROR_MARKERS)


def is_tls_alert_error(exc: Exception) -> bool:
    """Return True for TLS handshake alerts (commonly Atlas IP Access List rejection)."""
    msg = str(exc).lower()
    return "tlsv1 alert internal error" in msg or "ssl handshake failed" in msg


def is_transient_mongo_error(exc: Exception) -> bool:
    """Return True for recoverable network, timeout, cancellation, or DNS errors."""
    if is_tls_alert_error(exc):
        return False
    if isinstance(exc, _TRANSIENT_PYMONGO_ERRORS):
        return True
    if isinstance(exc, ConfigurationError) and is_dns_error(exc):
        return True
    msg = str(exc).lower()
    return "operation cancelled" in msg or is_dns_error(exc)


def format_mongo_error(prefix: str, exc: Exception) -> str:
    """Build a clear, concise, credential-safe error message with actionable guidance."""
    detail = str(exc).strip()
    if is_tls_alert_error(exc):
        return (
            f"{prefix}: Atlas rejected the TLS handshake (TLSV1_ALERT_INTERNAL_ERROR). "
            "Check MongoDB Atlas -> Network Access -> IP Access List to ensure your "
            "current IP address is allowed, and verify the cluster is not paused."
        )
    if is_dns_error(exc):
        # Trim verbose topology dumps if present.
        short = detail.split(", Timeout:")[0]
        return (
            f"{prefix}: {short} "
            "(DNS resolution timed out. Check your internet/router DNS, try setting "
            "MONGODB_DNS_NAMESERVERS=8.8.8.8,1.1.1.1, or switch to the Atlas standard "
            "non-SRV connection string.)"
        )
    if "operation cancelled" in detail.lower():
        return (
            f"{prefix}: {detail} "
            "(A MongoDB operation was interrupted or timed out; the existing client "
            "pool will retry automatically on the next request.)"
        )
    short = detail.split(", Topology Description:")[0]
    return f"{prefix}: {short}"


class DatabaseManager:
    """Manages a single long-lived MongoDB Atlas client, retries, and index initialization.

    Key design guarantees:
    - Creates at most one long-lived MongoClient and reuses it across all requests so
      PyMongo's internal connection pool, cached SRV host list, and SDAM monitor stay intact.
    - Never closes or recreates a healthy client in response to a single transient ping error
      (which previously forced repeated SRV DNS lookups against flaky local DNS).
    - Initializes standard and Vector Search indexes once per successful bootstrap rather
      than on every reconnect or health check.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._client: Optional[MongoClient] = None
        self._db: Optional[Database] = None
        self._connected: bool = False
        self._last_error: Optional[str] = None
        self._indexes_ensured: bool = False
        self._vector_index_ready: bool = False
        self._vector_index_status: str = "not_checked"
        self._dns_configured: bool = False

    @property
    def is_connected(self) -> bool:
        return self._connected and self._db is not None

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def vector_index_ready(self) -> bool:
        return self._vector_index_ready

    @property
    def vector_index_status(self) -> str:
        return self._vector_index_status

    def _configure_dns_resolver(self) -> None:
        """Apply conservative dnspython timeout/lifetime settings once.

        Never replaces system nameservers unless MONGODB_DNS_NAMESERVERS is explicitly set.
        """
        if self._dns_configured:
            return
        try:
            default_resolver = dns_resolver.get_default_resolver()
            desired_timeout = self.settings.mongodb_dns_timeout_seconds
            desired_lifetime = self.settings.mongodb_dns_lifetime_seconds

            if default_resolver.timeout < desired_timeout:
                default_resolver.timeout = desired_timeout
            if default_resolver.lifetime < desired_lifetime:
                default_resolver.lifetime = desired_lifetime

            custom_nameservers = self.settings.mongodb_dns_nameserver_list
            if custom_nameservers:
                default_resolver.nameservers = custom_nameservers
                logger.info(
                    "Configured custom DNS nameservers for MongoDB SRV lookup: %s",
                    ", ".join(custom_nameservers),
                )

            self._dns_configured = True
            logger.debug(
                "dnspython resolver configured (timeout=%.1fs, lifetime=%.1fs).",
                default_resolver.timeout,
                default_resolver.lifetime,
            )
        except Exception as exc:
            logger.warning("Could not tune dnspython resolver settings: %s", exc)

    def _build_client_kwargs(self) -> dict:
        """Construct resilient PyMongo client options for MongoDB Atlas."""
        kwargs = {
            "serverSelectionTimeoutMS": self.settings.mongodb_server_selection_timeout_ms,
            "connectTimeoutMS": self.settings.mongodb_connect_timeout_ms,
            "socketTimeoutMS": self.settings.mongodb_socket_timeout_ms,
            "retryWrites": True,
            "retryReads": True,
            "maxIdleTimeMS": 60000,
            "heartbeatFrequencyMS": 15000,
            "appName": "pdf-rag-assistant",
        }
        uri_lower = self.settings.mongodb_uri.lower()
        if (
            "mongodb+srv://" in uri_lower
            or "tls=true" in uri_lower
            or "ssl=true" in uri_lower
        ):
            kwargs["tlsCAFile"] = certifi.where()
        return kwargs

    def _get_or_create_client_locked(self) -> MongoClient:
        """Return the singleton MongoClient, creating it only when none exists.

        Caller MUST hold `self._lock`.
        """
        if self._client is not None:
            return self._client

        self._configure_dns_resolver()
        client_kwargs = self._build_client_kwargs()
        client = MongoClient(self.settings.mongodb_uri, **client_kwargs)
        self._client = client
        self._db = client[self.settings.mongodb_database]
        logger.info(
            "Initialized MongoDB Atlas client pool (serverSelectionTimeoutMS=%d, "
            "connectTimeoutMS=%d, socketTimeoutMS=%d).",
            client_kwargs["serverSelectionTimeoutMS"],
            client_kwargs["connectTimeoutMS"],
            client_kwargs["socketTimeoutMS"],
        )
        return client

    def connect(
        self,
        raise_on_error: bool = False,
        max_attempts: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ) -> bool:
        """Ensure a reusable MongoClient exists, ping Atlas with retries, and set up indexes once."""
        if not self.settings.is_mongodb_configured:
            with self._lock:
                self._connected = False
                self._last_error = (
                    "MONGODB_URI is not configured. Update your .env file with a valid "
                    "MongoDB Atlas connection string."
                )
                self._vector_index_ready = False
                self._vector_index_status = "mongodb_not_configured"
                logger.warning(self._last_error)
            if raise_on_error:
                raise RuntimeError(self._last_error)
            return False

        attempts_limit = (
            max_attempts if max_attempts is not None else self.settings.mongodb_max_retries
        )
        base_delay = self.settings.mongodb_retry_delay_seconds
        last_exc: Optional[Exception] = None

        with self._lock:
            for attempt in range(1, attempts_limit + 1):
                try:
                    client = self._get_or_create_client_locked()
                    if timeout_seconds is not None:
                        with pymongo.timeout(timeout_seconds):
                            client.admin.command("ping")
                    else:
                        client.admin.command("ping")

                    if self._db is None:
                        self._db = client[self.settings.mongodb_database]

                    was_connected = self._connected
                    self._connected = True
                    self._last_error = None

                    if not was_connected:
                        logger.info(
                            "Connected to MongoDB database '%s'.",
                            self.settings.mongodb_database,
                        )

                    if not self._indexes_ensured:
                        self._ensure_standard_indexes()
                        self._ensure_vector_search_index()
                        self._indexes_ensured = True

                    return True

                except Exception as exc:
                    last_exc = exc
                    transient = is_transient_mongo_error(exc)

                    # Only discard self._client if constructor failed (it remained None anyway).
                    # For transient ping/network failures, KEEP the existing client so PyMongo
                    # reuses its SRV cache & connection pool.
                    if (
                        transient
                        and not isinstance(exc, ServerSelectionTimeoutError)
                        and attempt < attempts_limit
                    ):
                        delay = base_delay * (2 ** (attempt - 1))
                        logger.warning(
                            "MongoDB connection attempt %d/%d failed (%s). Retrying in %.1fs...",
                            attempt,
                            attempts_limit,
                            exc,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    break

            assert last_exc is not None
            self._connected = False
            if not self._indexes_ensured:
                self._vector_index_ready = False
                self._vector_index_status = "mongodb_disconnected"
            self._last_error = format_mongo_error("MongoDB connection failed", last_exc)
            logger.error(self._last_error)

        if raise_on_error:
            raise RuntimeError(self._last_error) from last_exc
        return False

    def close(self) -> None:
        """Close the MongoDB client connection cleanly on server shutdown."""
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception as exc:
                    logger.debug("Error while closing MongoDB client: %s", exc)
                logger.info("Closed MongoDB connection.")
            self._client = None
            self._db = None
            self._connected = False
            self._indexes_ensured = False

    def mark_connection_error(self, exc: Exception) -> str:
        """Record a live database error without destroying the pooled MongoClient."""
        formatted = format_mongo_error("MongoDB operation failed", exc)
        if is_transient_mongo_error(exc) or is_tls_alert_error(exc):
            self._connected = False
            self._last_error = formatted
            logger.warning(formatted)
        return formatted

    def ping(self, timeout_seconds: Optional[float] = None) -> Tuple[bool, Optional[str]]:
        """Execute a live MongoDB ping while reusing the singleton client pool.

        When `timeout_seconds` is supplied (e.g., from GET /api/health), bounds the
        wait time via `pymongo.timeout()` so health probes return promptly even if
        Atlas is unreachable or DNS/TLS is failing.
        """
        if not self.settings.is_mongodb_configured:
            return self.connect(raise_on_error=False), self._last_error

        if self._client is None:
            ok = self.connect(
                raise_on_error=False,
                max_attempts=1 if timeout_seconds is not None else None,
                timeout_seconds=timeout_seconds,
            )
            return ok, self._last_error

        client = self._client
        last_exc: Optional[Exception] = None
        max_ping_attempts = 1 if timeout_seconds is not None else 2

        for attempt in range(1, max_ping_attempts + 1):
            try:
                if timeout_seconds is not None:
                    with pymongo.timeout(timeout_seconds):
                        client.admin.command("ping")
                else:
                    client.admin.command("ping")
                was_disconnected = not self._connected
                self._connected = True
                self._last_error = None

                if was_disconnected:
                    logger.info(
                        "MongoDB Atlas connection recovered on database '%s'.",
                        self.settings.mongodb_database,
                    )
                if not self._indexes_ensured:
                    with self._lock:
                        if not self._indexes_ensured:
                            self._ensure_standard_indexes()
                            self._ensure_vector_search_index()
                            self._indexes_ensured = True
                return True, None

            except Exception as exc:
                last_exc = exc
                # Skip a redundant second ping if PyMongo already spent the full
                # server selection timeout or hit a non-transient TLS/IP error.
                should_retry_fast = (
                    attempt < max_ping_attempts
                    and is_transient_mongo_error(exc)
                    and not isinstance(exc, ServerSelectionTimeoutError)
                )
                if should_retry_fast:
                    logger.debug(
                        "Transient MongoDB ping error (%s); retrying once on existing client.",
                        exc,
                    )
                    time.sleep(0.5)
                    continue
                break

        assert last_exc is not None
        self._connected = False
        self._last_error = format_mongo_error("MongoDB ping failed", last_exc)
        logger.warning(self._last_error)
        return False, self._last_error

    def get_database(self) -> Database:
        """Return the active Database handle, connecting lazily if the client is missing."""
        if self._client is None or self._db is None:
            self.connect(raise_on_error=True)
        elif not self._connected:
            ok, error = self.ping()
            if not ok:
                raise RuntimeError(error or "MongoDB Atlas is currently unavailable.")
        assert self._db is not None
        return self._db

    @property
    def documents_collection(self) -> Collection:
        return self.get_database()[self.settings.documents_collection]

    @property
    def chunks_collection(self) -> Collection:
        return self.get_database()[self.settings.chunks_collection]

    def _ensure_standard_indexes(self) -> None:
        """Create B-tree indexes for document management and filtered retrieval."""
        if self._db is None:
            return
        try:
            docs_col = self._db[self.settings.documents_collection]
            chunks_col = self._db[self.settings.chunks_collection]

            docs_col.create_index([("document_id", ASCENDING)], unique=True)
            docs_col.create_index([("uploaded_at", DESCENDING)])
            docs_col.create_index([("status", ASCENDING)])
            docs_col.create_index(
                [("owner_id", ASCENDING), ("uploaded_at", DESCENDING)]
            )

            chunks_col.create_index([("document_id", ASCENDING), ("chunk_index", ASCENDING)])
            chunks_col.create_index([("document_id", ASCENDING), ("page_number", ASCENDING)])
            chunks_col.create_index(
                [("owner_id", ASCENDING), ("document_id", ASCENDING)]
            )
            logger.info("Ensured standard MongoDB indexes on documents and document_chunks.")
        except Exception as exc:
            logger.warning("Could not ensure standard MongoDB indexes yet: %s", exc)
            raise

    def _ensure_vector_search_index(self) -> None:
        """Attempt to verify or create the MongoDB Atlas Vector Search index."""
        if self._db is None:
            return
        chunks_col = self._db[self.settings.chunks_collection]
        index_name = self.settings.vector_index_name

        # Ensure the collection exists before listing/creating Atlas Search indexes.
        if self.settings.chunks_collection not in self._db.list_collection_names():
            try:
                self._db.create_collection(self.settings.chunks_collection)
            except PyMongoError:
                pass

        definition = {
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": self.settings.embedding_dimensions,
                    "similarity": "cosine",
                },
                {
                    "type": "filter",
                    "path": "document_id",
                },
            ]
        }

        try:
            existing_indexes = list(chunks_col.list_search_indexes(name=index_name))
            if existing_indexes:
                index_info = existing_indexes[0]
                status = str(index_info.get("status", "UNKNOWN")).upper()
                queryable = bool(index_info.get("queryable", status == "READY"))
                self._vector_index_ready = queryable
                self._vector_index_status = (
                    "READY" if queryable else f"BUILDING ({status})"
                )
                logger.info(
                    "Atlas Vector Search index '%s' status: %s (queryable=%s).",
                    index_name,
                    status,
                    queryable,
                )
                return

            model = SearchIndexModel(
                definition=definition,
                name=index_name,
                type="vectorSearch",
            )
            chunks_col.create_search_index(model=model)
            self._vector_index_ready = False
            self._vector_index_status = "BUILDING"
            logger.info(
                "Requested creation of Atlas Vector Search index '%s' (%d dims, cosine). "
                "Using cosine similarity fallback until the index becomes READY.",
                index_name,
                self.settings.embedding_dimensions,
            )

        except OperationFailure as exc:
            self._vector_index_ready = False
            self._vector_index_status = f"unavailable ({exc.code})"
            logger.warning(
                "Atlas Vector Search index is unavailable on this MongoDB deployment (%s). "
                "Cosine similarity fallback will be used.",
                exc,
            )
        except Exception as exc:
            self._vector_index_ready = False
            self._vector_index_status = "unavailable"
            logger.warning(
                "Could not verify or create Atlas Vector Search index '%s': %s. "
                "Cosine similarity fallback will be used.",
                index_name,
                exc,
            )

    def refresh_vector_index_status(
        self, timeout_seconds: Optional[float] = None
    ) -> Tuple[bool, str]:
        """Re-check whether the Atlas Vector Search index is now READY."""
        if not self._connected or self._db is None:
            return False, self._vector_index_status

        try:
            chunks_col = self._db[self.settings.chunks_collection]
            if timeout_seconds is not None:
                with pymongo.timeout(timeout_seconds):
                    existing = list(
                        chunks_col.list_search_indexes(name=self.settings.vector_index_name)
                    )
            else:
                existing = list(
                    chunks_col.list_search_indexes(name=self.settings.vector_index_name)
                )
            if not existing:
                self._vector_index_ready = False
                self._vector_index_status = "missing"
                return False, self._vector_index_status

            info = existing[0]
            status = str(info.get("status", "UNKNOWN")).upper()
            queryable = bool(info.get("queryable", status == "READY"))
            self._vector_index_ready = queryable
            self._vector_index_status = (
                "READY" if queryable else f"BUILDING ({status})"
            )
            return self._vector_index_ready, self._vector_index_status
        except OperationFailure as exc:
            # Non-Atlas clusters or missing privileges: report truthfully without killing DB status.
            self._vector_index_ready = False
            self._vector_index_status = f"unavailable ({exc.code})"
            return False, self._vector_index_status
        except Exception as exc:
            logger.debug("Vector index status check skipped due to error: %s", exc)
            return self._vector_index_ready, self._vector_index_status

    def get_counts(self, timeout_seconds: Optional[float] = None) -> Tuple[int, int]:
        """Return total (documents, chunks) counts when connected."""
        if not self._connected or self._db is None:
            return 0, 0
        try:
            if timeout_seconds is not None:
                with pymongo.timeout(timeout_seconds):
                    docs_count = self._db[self.settings.documents_collection].count_documents({})
                    chunks_count = self._db[self.settings.chunks_collection].count_documents({})
            else:
                docs_count = self._db[self.settings.documents_collection].count_documents({})
                chunks_count = self._db[self.settings.chunks_collection].count_documents({})
            return docs_count, chunks_count
        except Exception as exc:
            if is_transient_mongo_error(exc):
                self.mark_connection_error(exc)
            return 0, 0


_db_manager: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    """Return the singleton DatabaseManager instance."""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager(get_settings())
    return _db_manager
