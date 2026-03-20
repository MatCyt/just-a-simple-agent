"""Tool for AI image generation."""

import base64
import re
from datetime import UTC, datetime
from pathlib import Path

import requests

from config import OPENROUTER_API_KEY
from tools import Tool

OUTPUT_DIR = Path(__file__).parent.parent / "output"

_REQUEST_TIMEOUT = 120


def _slugify(text: str, max_len: int = 40) -> str:
    """Convert text to a filesystem-safe slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len]


def generate_image(prompt: str, aspect_ratio: str = "1:1") -> str:
    """Generate an image from a text prompt and save it to disk."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "google/gemini-3.1-flash-image-preview",
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image"],
        "image_config": {"aspect_ratio": aspect_ratio},
    }

    response = requests.post(url, headers=headers, json=payload, timeout=_REQUEST_TIMEOUT)
    response.raise_for_status()
    result = response.json()

    if "error" in result:
        return f"Error: {result['error'].get('message', result['error'])}"

    message = result["choices"][0]["message"]
    images = message.get("images", [])

    if not images:
        return "No images were returned by the model."

    saved_paths: list[str] = []
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    slug = _slugify(prompt)

    for i, image in enumerate(images):
        data_url = image["image_url"]["url"]
        header, b64_data = data_url.split(",", 1)
        ext = "png"
        if "image/jpeg" in header:
            ext = "jpg"
        elif "image/webp" in header:
            ext = "webp"

        suffix = f"_{i}" if len(images) > 1 else ""
        filename = f"{timestamp}_{slug}{suffix}.{ext}"
        filepath = OUTPUT_DIR / filename

        filepath.write_bytes(base64.b64decode(b64_data))
        saved_paths.append(str(filepath))

    return f"Saved {len(saved_paths)} image(s): {', '.join(saved_paths)}"


# Explicit parameters — from_function() can't infer per-field descriptions or defaults.
tool = Tool(
    name="generate_image",
    description="Generate an image from a text prompt using AI. Returns the file path of the saved image.",
    parameters={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "A detailed text description of the image to generate",
            },
            "aspect_ratio": {
                "type": "string",
                "description": "Aspect ratio for the image (e.g. '1:1', '16:9', '9:16', '4:3')",
                "default": "1:1",
            },
        },
        "required": ["prompt"],
    },
    execute=generate_image,
)
