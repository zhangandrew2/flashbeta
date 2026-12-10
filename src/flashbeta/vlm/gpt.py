"""Ask a GPT model, through the OpenAI SDK's Responses API.

The key must come from OPENAI_API_KEY and is passed to the client explicitly.
"""

from __future__ import annotations

import base64
import os
from typing import Any

from flashbeta.errors import FlashbetaError
from flashbeta.vlm.task import SCHEMA, Reply

DEFAULT_MODEL = "gpt-6.2-astra"


def client() -> Any:
    try:
        import openai  # noqa: PLC0415
    except ImportError:
        raise FlashbetaError(
            "Asking models needs the optional packages. Install them with: uv sync --extra models"
        ) from None
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise FlashbetaError("Set OPENAI_API_KEY to your own key first, for example in ~/.zshrc.")
    return openai.OpenAI(api_key=key)


def ask(api: Any, model: str, effort: str, image: bytes, prompt: str) -> Reply:
    """One question with one JPEG photo. A cut-off or refused answer is marked in the reply's
    stop field."""
    data_url = "data:image/jpeg;base64," + base64.standard_b64encode(image).decode("ascii")
    response = api.responses.create(
        model=model,
        max_output_tokens=16000,
        reasoning={"effort": effort},
        text={"format": {"type": "json_schema", "name": "beta", "schema": SCHEMA, "strict": True}},
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": data_url},
                    {"type": "input_text", "text": prompt},
                ],
            }
        ],
    )
    usage = response.usage
    text = response.output_text or ""
    stop = ""
    if response.status == "incomplete":
        stop = "max_tokens"
    elif not text:
        stop = "refusal"
    return Reply(text, usage.input_tokens, usage.output_tokens, response.model, stop)
