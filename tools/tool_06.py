from __future__ import annotations

import json
import os
from typing import Any

import requests


class GeocodeError(Exception):
    """Raised when geocoding fails or returns no results."""


def geocode_place(name: str, limit: int = 1, timeout: float = 10.0) -> dict[str, Any]:
    """Fetch latitude/longitude for a place name using Open-Meteo Geocoding API.

    The result is saved to `memory/location.json` (overwritten) and the
    returned dictionary includes a `saved_path` key with that file path.

    Args:
        name: Place name to geocode (e.g. 'Dhaka').
        limit: Number of results to return from the API (default 1).
        timeout: HTTP request timeout in seconds.

    Returns:
        The parsed JSON response from Open-Meteo with an added `saved_path`.

    Raises:
        GeocodeError: On invalid input, network errors, or if no results found.
    """
    if not isinstance(name, str) or not name.strip():
        raise GeocodeError("`name` must be a non-empty string")

    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": name, "count": int(limit)}

    try:
        resp = requests.get(url, params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise GeocodeError(f"Network error when calling geocoding API: {exc}") from exc

    if resp.status_code != 200:
        raise GeocodeError(f"Geocoding API returned HTTP {resp.status_code}")

    try:
        data = resp.json()
    except Exception as exc:
        raise GeocodeError(f"Failed to parse geocoding response as JSON: {exc}") from exc

    # The Open-Meteo geocoding response includes a 'results' list when matches found
    results = data.get("results")
    if not results:
        raise GeocodeError(f"No geocoding results found for: {name!r}")

    # Persist to memory/location.json for downstream use
    try:
        os.makedirs("memory", exist_ok=True)
        path = os.path.join("memory", "location.json")
        # Save full API response for completeness
        out = dict(data)
        out["saved_path"] = path
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
    except Exception as exc:
        raise GeocodeError(f"Failed to save geocoding result to memory/: {exc}") from exc

    return out


__all__ = ["geocode_place", "GeocodeError"]


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python tools/tool_06.py <place name> [limit]")
        raise SystemExit(2)

    place = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) >= 3 else 1

    try:
        res = geocode_place(place, limit=limit)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"Saved to: {res.get('saved_path')}")
    except GeocodeError as e:
        print(f"Error: {e}")
        raise SystemExit(3)
