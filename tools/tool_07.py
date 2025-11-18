from __future__ import annotations

import json
import os
import sys
from typing import Optional

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

client: Optional[object] = None


class DescribeWeatherError(Exception):
    """Raised when the weather description cannot be generated."""


def _load_agent_constraints_text() -> str:
    """Load constraints from candidate `memory/agent_spec.yaml` locations.

    Returns a formatted Constraints block or empty string if none found.
    """
    candidates = [
        os.path.join(os.getcwd(), "memory", "agent_spec.yaml"),
    ]
    try:
        this_dir = os.path.dirname(__file__)
        candidates.append(os.path.normpath(os.path.join(this_dir, "..", "memory", "agent_spec.yaml")))
    except Exception:
        pass

    for path in candidates:
        try:
            if not path or not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as fh:
                import yaml

                data = yaml.safe_load(fh)
            if not isinstance(data, dict):
                continue
            constraints = data.get("constraints")
            if not constraints:
                continue

            if isinstance(constraints, dict):
                lines = [f"- {k}: {v}" for k, v in constraints.items()]
            elif isinstance(constraints, list):
                lines = []
                for item in constraints:
                    if isinstance(item, dict):
                        for k, v in item.items():
                            lines.append(f"- {k}: {v}")
                    else:
                        lines.append(f"- {item}")
            else:
                lines = [f"- {constraints}"]

            return "Constraints:\n" + "\n".join(lines)
        except Exception:
            continue
    return ""


def _call_text_model(text: str, max_sentences: int = 3) -> str:
    """Call the LLM to describe the provided weather JSON/text."""
    if OpenAI is None:
        raise DescribeWeatherError("The `openai` package is not installed. Install it with: pip install openai")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise DescribeWeatherError("OPENAI_API_KEY environment variable is not set.")

    global client
    if client is None:
        try:
            client = OpenAI(api_key=api_key)
        except TypeError:
            client = OpenAI()

    constraints_text = _load_agent_constraints_text()

    prompt = f"Describe the current weather in {max_sentences} sentence(s). Be concise and factual."
    user_content = f"{prompt}\n\nWeather JSON:\n{text}"
    if constraints_text:
        user_content += "\n\n" + constraints_text

    # Call Responses API similarly to other tools in this project.
    try:
        resp = client.responses.create(model="gpt-4o-mini", input=user_content)
    except Exception as exc:
        raise DescribeWeatherError(f"OpenAI Responses API error: {exc}") from exc

    # Extract text from common response shapes
    try:
        if hasattr(resp, "output_text") and resp.output_text:
            return resp.output_text.strip()
    except Exception:
        pass

    try:
        out = getattr(resp, "output", None)
        if out and len(out) > 0:
            first = out[0]
            content = getattr(first, "content", None)
            if content is None and isinstance(first, dict):
                content = first.get("content")
            if content and len(content) > 0:
                c0 = content[0]
                text_res = getattr(c0, "text", None) if not isinstance(c0, dict) else c0.get("text")
                if text_res:
                    return text_res.strip()
    except Exception:
        pass

    try:
        return str(resp)[:1000].strip()
    except Exception as exc:
        raise DescribeWeatherError(f"Unexpected OpenAI response format: {exc}") from exc


def describe_weather(source: Optional[str] = None, max_sentences: int = 3) -> str:
    """Read weather JSON (default `memory/current_weather_data.json`) and return an LLM description.

    Args:
        source: Path to JSON file or None to use `memory/current_weather_data.json`.
        max_sentences: Target number of sentences in the description.

    Returns:
        A natural language description string.

    Raises:
        DescribeWeatherError on failures.
    """
    path = source or os.path.join("memory", "current_weather_data.json")
    if not os.path.exists(path):
        # Try other common filename used earlier
        alt = os.path.join("memory", "current_weather_data.json")
        if os.path.exists(alt):
            path = alt
        else:
            raise DescribeWeatherError(f"Weather JSON file not found at {path}")

    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        raise DescribeWeatherError(f"Failed to read or parse weather JSON: {exc}") from exc

    # Prepare a compact textual representation for the model
    try:
        pretty = json.dumps(data, indent=2, ensure_ascii=False)
    except Exception:
        pretty = str(data)

    return _call_text_model(pretty, max_sentences=max_sentences)


__all__ = ["describe_weather", "DescribeWeatherError"]


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        src = sys.argv[1]
    else:
        src = None
    try:
        out = describe_weather(source=src)
        print(out)
    except DescribeWeatherError as e:
        print(f"Error: {e}")
        raise SystemExit(2)
