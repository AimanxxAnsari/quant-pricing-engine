"""HTTP downloads with retries, URL redaction and a cache under ``data/raw/`` (git-ignored).

Used by the rates loaders (U.S. Treasury yield curves). Downloaded data are never committed.
"""

from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests

from quant_pricing.errors import PricingError

USER_AGENT = "quant-pricing-engine/0.1 (educational research; python-requests)"
SECRET_PARAMS = {"api_key", "apikey", "token", "key", "access_token"}
RETRY_STATUS = {429, 500, 502, 503, 504}


class FetchError(PricingError, RuntimeError):
    """A download failed after all retries, or a key is missing."""


def redact_url(url: str) -> str:
    """Replace secret query-parameter values with REDACTED."""
    parts = urlsplit(url)
    query = [
        (k, "REDACTED" if k.lower() in SECRET_PARAMS else v) for k, v in parse_qsl(parts.query)
    ]
    return urlunsplit(parts._replace(query=urlencode(query)))


def get(
    url: str,
    params: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    retries: int = 3,
    timeout: float = 30.0,
) -> bytes:
    """GET with retries on transient errors (network, 429, 5xx) and exponential backoff."""
    h = {"User-Agent": USER_AGENT, **(headers or {})}
    last = ""
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, params=params, headers=h, timeout=timeout)
        except requests.RequestException as e:
            last = type(e).__name__
        else:
            if r.status_code < 400:
                return r.content
            last = f"HTTP {r.status_code}"
            if r.status_code not in RETRY_STATUS:
                break  # a permission or request problem; retrying will not fix it
        if attempt < retries:
            time.sleep(2.0**attempt)
    raise FetchError(f"giving up on {redact_url(url)}: {last}")


def _cached(path: Path, fetch: bool, download: object) -> bytes:
    if path.exists() and not fetch:
        return path.read_bytes()
    assert callable(download)
    content: bytes = download()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return content
