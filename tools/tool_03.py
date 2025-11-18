from __future__ import annotations

import requests
import sys


class FetchTextError(Exception):
    """Raised when text cannot be fetched from the given URL."""


def fetch_text(url: str, timeout: float = 10.0) -> str:
    """Download and return text/html content from a public URL.

    Args:
        url: Public URL to fetch.
        timeout: Request timeout in seconds.

    Returns:
        The decoded response text.

    Raises:
        FetchTextError: On invalid URL, network error, non-200 status, or
            non-text content-type.
    """
    if not isinstance(url, str) or not url.strip():
        raise FetchTextError("URL must be a non-empty string.")

    try:
        resp = requests.get(url, timeout=timeout)
    except requests.RequestException as exc:
        raise FetchTextError(f"Network error when fetching URL: {exc}") from exc

    if resp.status_code != 200:
        raise FetchTextError(f"Failed to fetch URL. HTTP {resp.status_code} from {url!r}")

    content_type = (resp.headers.get("Content-Type") or "").lower()
    # Accept common textual content types (text/*, application/json, application/xhtml+xml, etc.)
    is_text = content_type.startswith("text/") or "json" in content_type or "xml" in content_type or "html" in content_type
    if not is_text:
        raise FetchTextError(f"URL did not return text/html. Content-Type was {content_type!r}")

    text = resp.text
    if text is None:
        raise FetchTextError("Empty response body when fetching URL.")

    return text


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/tool_03.py <url>")
        sys.exit(1)

    url = sys.argv[1]
    try:
        body = fetch_text(url)
        print(body[:1000])
    except FetchTextError as e:
        print(f"Error fetching text: {e}")
        sys.exit(2)
