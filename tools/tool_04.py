from __future__ import annotations

from typing import Optional
import os
import sys
import yaml

try:
    from openai import OpenAI
except Exception:
    OpenAI = None
client: Optional[object] = None


class DescribeTextError(Exception):
    """Raised when the text description cannot be generated."""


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


def _call_text_model(text: str, max_sentences: int = 2) -> str:
    """Call the LLM to describe the provided text/HTML."""
    if OpenAI is None:
        raise DescribeTextError("The `openai` package is not installed. Install it with: pip install openai")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise DescribeTextError("OPENAI_API_KEY environment variable is not set.")

    global client
    if client is None:
        try:
            client = OpenAI(api_key=api_key)
        except TypeError:
            client = OpenAI()

    constraints_text = _load_agent_constraints_text()

    prompt = f"Describe the following text/HTML in {max_sentences} sentence(s)."
    user_content = f"{prompt}\n\nText:\n{text}"
    if constraints_text:
        user_content += "\n\n" + constraints_text

    messages = [
        {"role": "system", "content": "You are a concise assistant that summarizes and describes text or HTML content."},
        {"role": "user", "content": user_content},
    ]

    # Use Responses API input shape similar to other tools. Provide textual input.
    try:
        resp = client.responses.create(model="gpt-4o-mini", input=user_content)
    except Exception as exc:
        raise DescribeTextError(f"OpenAI Responses API error: {exc}") from exc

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
        raise DescribeTextError(f"Unexpected OpenAI response format: {exc}") from exc


def describe_text(text: str, max_sentences: int = 2) -> str:
    """Public API: describe the given text/html using an LLM.

    Args:
        text: The textual content or HTML to describe.
        max_sentences: How many sentences to aim for in the description.

    Returns:
        A natural language description string.

    Raises:
        DescribeTextError on failures.
    """
    if not isinstance(text, str) or not text.strip():
        raise DescribeTextError("Input text must be a non-empty string.")
    if not isinstance(max_sentences, int) or max_sentences <= 0:
        raise DescribeTextError("max_sentences must be a positive integer.")

    return _call_text_model(text, max_sentences=max_sentences)


if __name__ == "__main__":
    # CLI: read a file path or STDIN
    if len(sys.argv) >= 2:
        path = sys.argv[1]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = fh.read()
        except Exception as exc:
            print(f"Failed to read file {path}: {exc}")
            sys.exit(2)
    else:
        data = sys.stdin.read()

    try:
        desc = describe_text(data)
        print(desc)
    except DescribeTextError as exc:
        print(f"Error describing text: {exc}")
        sys.exit(3)
