"""The download helpers, offline: URLs are redacted and the cache is reused."""

from __future__ import annotations

from pathlib import Path

from quant_pricing import data


def test_redact_url_hides_keys() -> None:
    url = "https://api.example.com/x?series_id=DGS10&api_key=SECRET123&file_type=json"
    out = data.redact_url(url)
    assert "SECRET123" not in out and "api_key=REDACTED" in out and "series_id=DGS10" in out


def test_cache_is_reused_unless_fetch_is_asked(tmp_path: Path) -> None:
    calls: list[int] = []

    def download() -> bytes:
        calls.append(1)
        return b"payload"

    path = tmp_path / "raw" / "x.csv"
    assert data._cached(path, False, download) == b"payload"
    assert data._cached(path, False, download) == b"payload" and len(calls) == 1
    assert data._cached(path, True, download) == b"payload" and len(calls) == 2
