
from __future__ import annotations

import datetime
import json
import os
from typing import Optional

try:
	import openmeteo_requests
	import requests_cache
	from retry_requests import retry
except Exception as exc:  # pragma: no cover - surface a helpful error to users
	openmeteo_requests = None  # type: ignore
	requests_cache = None  # type: ignore
	retry = None  # type: ignore


class WeatherToolError(Exception):
	"""Raised when the weather tool fails to fetch or parse data."""


def _ensure_client():
	"""Create and return a configured openmeteo_requests.Client instance.

	Uses a cached session and a retry wrapper similar to the project's
	top-level `weather_api.py` implementation. Raises `WeatherToolError` if
	required packages are missing.
	"""
	if openmeteo_requests is None or requests_cache is None or retry is None:
		raise WeatherToolError(
			"Required packages not available. Ensure `openmeteo_requests`, "
			"`requests_cache` and `retry_requests` are installed."
		)

	sess = requests_cache.CachedSession('.cache', expire_after=3600)
	wrapped = retry(sess, retries=5, backoff_factor=0.2)
	client = openmeteo_requests.Client(session=wrapped)
	return client


def get_current_weather(
	latitude: Optional[float] = None,
	longitude: Optional[float] = None,
	timezone: str = "auto",
	start_date: Optional[str] = None,
	end_date: Optional[str] = None,
) -> dict:
	"""Return basic current weather for the given coordinates.

	Args:
		latitude: Decimal latitude (e.g. 23.8)
		longitude: Decimal longitude (e.g. 90.4)
		timezone: Timezone string passed to Open-Meteo (default: 'auto').
		start_date: Optional start date (YYYY-MM-DD) for forecast window.
		end_date: Optional end date (YYYY-MM-DD) for forecast window.

	Returns:
		A dictionary with keys: `latitude`, `longitude`, `elevation`,
		`timezone`, and `current` (sub-dict of current variables).

	Raises:
		WeatherToolError: On missing deps, network or parse errors.
	"""
	# If latitude/longitude not provided, try to read them from memory/location.json
	if latitude is None or longitude is None:
		loc_path = os.path.join("memory", "location.json")
		try:
			with open(loc_path, "r", encoding="utf-8") as fh:
				loc = json.load(fh)
		except FileNotFoundError:
			raise WeatherToolError(
				"Latitude/longitude not provided and memory/location.json not found."
			) from None
		except Exception as exc:
			raise WeatherToolError(f"Failed to read memory/location.json: {exc}") from exc

		# Expect the Open-Meteo geocoding response shape with `results` list
		results = loc.get("results") if isinstance(loc, dict) else None
		if not results or not isinstance(results, list) or len(results) == 0:
			raise WeatherToolError("memory/location.json does not contain geocoding results.")

		first = results[0]
		try:
			latitude = float(first.get("latitude"))
			longitude = float(first.get("longitude"))
		except Exception as exc:
			raise WeatherToolError(f"Invalid latitude/longitude in memory/location.json: {exc}") from exc

	try:
		client = _ensure_client()
	except WeatherToolError:
		raise
	except Exception as exc:  # pragma: no cover - defensive
		raise WeatherToolError(f"Failed to create Open-Meteo client: {exc}") from exc

	url = "https://api.open-meteo.com/v1/forecast"
	# Keep the same variables as the project's `weather_api.py` for compatibility
	params = {
		"latitude": float(latitude),
		"longitude": float(longitude),
		"current": [
			"temperature_2m",
			"apparent_temperature",
			"relative_humidity_2m",
			"rain",
		],
		"timezone": timezone,
	}
	if start_date:
		params["start_date"] = start_date
	if end_date:
		params["end_date"] = end_date

	try:
		responses = client.weather_api(url, params=params)
	except Exception as exc:
		raise WeatherToolError(f"Open-Meteo request failed: {exc}") from exc

	if not responses or len(responses) < 1:
		raise WeatherToolError("Open-Meteo returned no responses for the coordinates.")

	resp = responses[0]
	try:
		latitude_r = resp.Latitude()
		longitude_r = resp.Longitude()
		elevation = resp.Elevation()
		tz = resp.Timezone()
		tz_abbrev = resp.TimezoneAbbreviation()
	except Exception:
		# If the response shape is unexpected, fall back to best-effort attrs
		try:
			latitude_r = getattr(resp, "latitude", latitude)
			longitude_r = getattr(resp, "longitude", longitude)
			elevation = getattr(resp, "elevation", None)
			tz = getattr(resp, "timezone", timezone)
			tz_abbrev = getattr(resp, "timezone_abbreviation", "")
		except Exception:
			latitude_r = latitude
			longitude_r = longitude
			elevation = None
			tz = timezone
			tz_abbrev = ""

	# Extract current variables in the expected order
	try:
		current = resp.Current()
		vars_list = current.Variables
		# The object's API in weather_api.py used .Variables(index).Value()
		# So attempt to read accordingly.
		try:
			temp = current.Variables(0).Value()
			app_temp = current.Variables(1).Value()
			rh = current.Variables(2).Value()
			rain = current.Variables(3).Value()
			time = current.Time()
		except Exception:
			# Fallback: try attribute style
			temp = getattr(current, "temperature_2m", None)
			app_temp = getattr(current, "apparent_temperature", None)
			rh = getattr(current, "relative_humidity_2m", None)
			rain = getattr(current, "rain", None)
			time = getattr(current, "time", None)
	except Exception:
		temp = app_temp = rh = rain = time = None

	result = {
		"latitude": latitude_r,
		"longitude": longitude_r,
		"elevation": elevation,
		"timezone": f"{tz}{tz_abbrev or ''}",
		"current": {
			"time": time,
			"temperature_2m": temp,
			"apparent_temperature": app_temp,
			"relative_humidity_2m": rh,
			"rain": rain,
		},
	}

	# Persist the result to memory/ for downstream agents or inspection.
	try:
		os.makedirs("memory", exist_ok=True)
		ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
		lat_s = f"{float(latitude):.4f}".replace(".", "_")
		lon_s = f"{float(longitude):.4f}".replace(".", "_")
		fname = f"current_weather_data.json"
		path = os.path.join("memory", fname)
		# Include saved path in the result for convenience
		result["saved_path"] = path
		with open(path, "w", encoding="utf-8") as fh:
			json.dump(result, fh, ensure_ascii=False, indent=2, default=str)
	except Exception as exc:
		# Writing is best-effort: surface an error type but still return the result
		raise WeatherToolError(f"Failed to save weather JSON to memory/: {exc}") from exc

	return result


def format_weather_text(data: dict) -> str:
	"""Return a short human-readable summary for weather data returned by `get_current_weather`.

	This is convenient for agents that want a quick sentence about current conditions.
	"""
	if not isinstance(data, dict):
		raise WeatherToolError("format_weather_text expects the dict returned by get_current_weather")

	cur = data.get("current", {})
	t = cur.get("temperature_2m")
	at = cur.get("apparent_temperature")
	rh = cur.get("relative_humidity_2m")
	rain = cur.get("rain")
	time = cur.get("time")

	parts = []
	if time:
		parts.append(f"At {time},")
	if t is not None:
		parts.append(f"temperature {t}°C")
	if at is not None:
		parts.append(f"(feels like {at}°C)")
	if rh is not None:
		parts.append(f"humidity {rh}%")
	if rain is not None:
		parts.append(f"rain {rain} mm")

	if not parts:
		return "No current weather data available."

	return " ".join(parts)


__all__ = ["get_current_weather", "format_weather_text", "WeatherToolError"]


if __name__ == "__main__":
	# Simple CLI: python tools/tool_05.py <lat> <lon>
	import sys

	if len(sys.argv) < 3:
		print("Usage: python tools/tool_05.py <latitude> <longitude> [start_date] [end_date]")
		raise SystemExit(2)

	lat = float(sys.argv[1])
	lon = float(sys.argv[2])
	start = sys.argv[3] if len(sys.argv) >= 4 else None
	end = sys.argv[4] if len(sys.argv) >= 5 else None

	try:
		w = get_current_weather(latitude=None, longitude=None, start_date=start, end_date=end)
		print(json.dumps(w, indent=2, default=str))
	except WeatherToolError as e:
		print(f"Error: {e}")
		raise SystemExit(3)

