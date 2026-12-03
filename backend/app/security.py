import base64
import hashlib
import logging
from urllib.parse import urlsplit, urlunsplit

from cryptography.fernet import Fernet

from app.config import get_settings

logger = logging.getLogger("attendiq.security")


def _get_fernet() -> Fernet:
    settings = get_settings()
    if settings.fernet_key:
        return Fernet(settings.fernet_key.encode("utf-8"))

    # Dev fallback so local testing works without a pre-generated FERNET_KEY
    logger.warning("FERNET_KEY is not set; deriving temporary key from JWT_SECRET_KEY.")
    digest = hashlib.sha256(settings.jwt_secret_key.encode("utf-8")).digest()
    key = base64.urlsafe_b64encode(digest)
    return Fernet(key)


def encrypt_rtsp_url(rtsp_url: str) -> str:
    return _get_fernet().encrypt(rtsp_url.encode("utf-8")).decode("utf-8")


def decrypt_rtsp_url(token: str) -> str:
    return _get_fernet().decrypt(token.encode("utf-8")).decode("utf-8")


def mask_rtsp_url(url: str) -> str:
    """Mask credentials in RTSP/HTTP URLs as rtsp://***@host/path."""
    if url.isdigit():
        return f"webcam:{url}"
    try:
        parts = urlsplit(url)
        if parts.scheme and parts.hostname:
            if parts.username or parts.password:
                port = f":{parts.port}" if parts.port else ""
                netloc = f"***@{parts.hostname}{port}"
                return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
            return url
        return url
    except Exception:
        return "<masked-source>"
