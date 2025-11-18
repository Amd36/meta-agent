from __future__ import annotations

import requests
from dataclasses import dataclass


class FetchImageError(Exception):
    """Raised when an image cannot be fetched from the given URL."""


@dataclass
class FetchImageResult:
    data: bytes
    content_type: str | None = None
    url: str | None = None
    status_code: int | None = None


def fetch_image(url: str, timeout: float = 10.0) -> bytes:
    """
    Download image bytes from a public URL.

    Args:
        url: Public URL pointing to the image file.
        timeout: Request timeout in seconds.

    Returns:
        Raw image bytes.

    Raises:
        FetchImageError: If the image cannot be fetched or response is invalid.
    """
    if not isinstance(url, str) or not url.strip():
        raise FetchImageError("URL must be a non-empty string.")

    try:
        response = requests.get(url, timeout=timeout)
    except requests.RequestException as exc:
        raise FetchImageError(f"Network error when fetching image: {exc}") from exc

    if response.status_code != 200:
        raise FetchImageError(
            f"Failed to fetch image. HTTP {response.status_code} from {url!r}"
        )

    content_type = response.headers.get("Content-Type", "")
    if not content_type.startswith("image/"):
        raise FetchImageError(
            f"URL did not return an image. Content-Type was {content_type!r}"
        )

    if not response.content:
        raise FetchImageError("Empty response content when fetching image.")

    return response.content

if __name__ == "__main__":
    test_url = "https://t3.ftcdn.net/jpg/05/10/59/90/360_F_510599032_I93413B9F0GWJYf0lHz2O5j2VHA3ekpR.jpg"
    try:
        image_bytes = fetch_image(test_url)
        print(f"Fetched image of {len(image_bytes)} bytes from {test_url}")
    except FetchImageError as e:
        print(e)