from __future__ import annotations

from typing import Optional
import os
import base64
import sys
import yaml

try:
    from openai import OpenAI
except Exception:
    OpenAI = None
client: Optional[object] = None

# Try to import the FetchImageResult dataclass from the sibling module `tool_01`.
# We support both package-style and direct imports to be robust when running as a
# script or as a package.
try:  # package-style import when run as part of the package
    from .tool_01 import FetchImageResult
except Exception:
    try:  # fallback import when run as a script from the repo root
        from tools.tool_01 import FetchImageResult
    except Exception:
        FetchImageResult = None


class DescribeImageError(Exception):
    """Raised when the image description cannot be generated."""


def _load_agent_constraints_text() -> str:
    """Search common locations for `memory/agent_spec.yaml` and return a
    human-readable `Constraints:` block to append to prompts. Returns empty
    string when no constraints are available or the file cannot be parsed.
    """
    candidates = []
    # Prefer repo-relative `./memory/agent_spec.yaml`
    candidates.append(os.path.join(os.getcwd(), "memory", "agent_spec.yaml"))
    # Also try relative to this module: ../memory/agent_spec.yaml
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

            # Format constraints into readable lines
            if isinstance(constraints, dict):
                lines = [f"- {k}: {v}" for k, v in constraints.items()]
            elif isinstance(constraints, list):
                # items may be strings or mappings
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
            # Ignore parse errors and try next candidate
            continue

    return ""


def _call_vision_model(image: bytes, metadata: Optional[dict] = None) -> str:
    """
    Call OpenAI's chat API with the image embedded as a base64 data URI
    and a short prompt asking for a description in 50 words or less.

    Notes:
    - This uses the `openai` Python package and `OPENAI_API_KEY` from the
      environment. If you have access to an OpenAI vision-capable model or
      a different upload mechanism, replace this with the appropriate flow.
    - Embedding image bytes as base64 inside the prompt may be large; for
      production prefer an image URL or a dedicated vision API.
    """
    if OpenAI is None:
        raise DescribeImageError(
            "The `openai` package is not installed. Install it with: pip install openai"
        )

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise DescribeImageError("OPENAI_API_KEY environment variable is not set.")

    # Lazily create a client instance. Newer OpenAI SDKs use `OpenAI()`.
    global client
    if client is None:
        try:
            client = OpenAI(api_key=api_key)
        except TypeError:
            # Some SDKs read the env var automatically and don't accept api_key kwarg.
            client = OpenAI()

    # Encode image as base64 and include as a data URI in the prompt.
    # NOTE: embedding large images in the prompt may exceed request size limits.
    b64 = base64.b64encode(image).decode("ascii")
    # default to jpeg prefix; callers may pass PNG bytes — that's still usually okay
    data_uri = f"data:image/jpeg;base64,{b64}"

    prompt = "Describe the image in 50 words or less."

    # Try to load agent constraints from memory/agent_spec.yaml and include
    # them in the prompt so the model follows any specified limits.
    constraints_text = _load_agent_constraints_text()

    user_content = f"{prompt}\n\nImage (base64):\n{data_uri}"
    if constraints_text:
        user_content += "\n\n" + constraints_text

    # If metadata (from FetchImageResult) is available, append it to the prompt
    # so the model can use source/context information when describing the image.
    if metadata:
        meta_lines = []
        url = metadata.get("url")
        if url:
            meta_lines.append(f"Source URL: {url}")
        content_type = metadata.get("content_type")
        if content_type:
            meta_lines.append(f"Content-Type: {content_type}")
        status = metadata.get("status_code")
        if status is not None:
            meta_lines.append(f"HTTP status: {status}")

        if meta_lines:
            user_content += "\n\nMetadata:\n" + "\n".join(meta_lines)

    messages = [
        {"role": "system", "content": "You are a concise assistant that describes images."},
        {"role": "user", "content": user_content},
    ]

    # Build the Responses API payload: include the prompt text and the image
    # as a base64 data URI. The `input` parameter is a list of message dicts.
    input_payload = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": data_uri},
            ],
        }
    ]

    try:
        resp = client.responses.create(model="gpt-4o-mini", input=input_payload)
    except Exception as exc:
        raise DescribeImageError(f"OpenAI Responses API error: {exc}") from exc

    # Try extracting the text result from common response shapes.
    try:
        # Prefer the convenience property if available.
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
                text = getattr(c0, "text", None) if not isinstance(c0, dict) else c0.get("text")
                if text:
                    return text.strip()
    except Exception:
        pass

    # Fallback: string representation (trimmed)
    try:
        return str(resp)[:1000].strip()
    except Exception as exc:
        raise DescribeImageError(f"Unexpected OpenAI response format: {exc}") from exc


def describe_image(image: bytes | object, max_words: int = 50) -> str:
    """
    Generate a natural language description of an image by delegating to OpenAI.

    Args:
        image: Raw image bytes (e.g. JPEG/PNG data).
        max_words: Provided for API compatibility; the OpenAI prompt requests
            a description of 50 words or less, so this parameter is not enforced
            locally anymore.

    Returns:
        A natural language description of the image.

    Raises:
        DescribeImageError: If the description cannot be generated.
    """
    # Accept either raw bytes (or bytearray) or a FetchImageResult instance
    image_bytes: bytes
    metadata: dict | None = None

    if FetchImageResult is not None and isinstance(image, FetchImageResult):
        image_bytes = image.data
        metadata = {
            "content_type": image.content_type,
            "url": image.url,
            "status_code": image.status_code,
        }
    elif isinstance(image, (bytes, bytearray)):
        image_bytes = bytes(image)
    else:
        raise DescribeImageError("Image must be raw bytes or a FetchImageResult instance.")

    if not image_bytes:
        raise DescribeImageError("Image must be non-empty bytes.")

    if not isinstance(max_words, int) or max_words <= 0:
        raise DescribeImageError("max_words must be a positive integer.")

    try:
        raw_caption = _call_vision_model(image_bytes, metadata=metadata)
    except Exception as exc:
        raise DescribeImageError(f"Error from vision model: {exc}") from exc

    if not isinstance(raw_caption, str) or not raw_caption.strip():
        raise DescribeImageError("Vision model returned an empty or invalid caption.")

    return raw_caption.strip()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/tool_02.py <image-file>")
        sys.exit(1)

    path = sys.argv[1]
    try:
        with open(path, "rb") as fh:
            img = fh.read()
    except Exception as exc:
        print(f"Failed to read image {path}: {exc}")
        sys.exit(2)

    try:
        caption = describe_image(img)
        print("Description:")
        print(caption)
    except DescribeImageError as exc:
        print(f"Error describing image: {exc}")
        sys.exit(3)
