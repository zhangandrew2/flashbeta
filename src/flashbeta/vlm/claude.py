"""Ask a Claude model, through the Anthropic SDK.

The key must come from ANTHROPIC_API_KEY and is passed to the client explicitly, so the
benchmark never runs on some other login on this machine, such as a work account.
"""

from __future__ import annotations

import base64
import os
from typing import Any

from flashbeta.errors import FlashbetaError
from flashbeta.vlm.task import SCHEMA, Reply

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def client() -> Any:
    try:
        import anthropic  # noqa: PLC0415
    except ImportError:
        raise FlashbetaError(
            "Asking models needs the optional packages. Install them with: uv sync --extra models"
        ) from None
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise FlashbetaError(
            "Set ANTHROPIC_API_KEY to your own key first, for example in ~/.zshrc."
        )
    return anthropic.Anthropic(api_key=key)


def ask(api: Any, model: str, effort: str, image: bytes, prompt: str) -> Reply:
    """One question with one JPEG photo. A refusal, a cut-off answer or an answer from a
    fallback model is marked in the reply's stop field, never scored as the model's own."""
    response = api.beta.messages.create(
        model=model,
        max_tokens=16000,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.standard_b64encode(image).decode("ascii"),
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )
    usage = response.usage
    text = next((block.text for block in response.content if block.type == "text"), "")
    fell_back = any(
        getattr(entry, "type", "") == "fallback_message"
        for entry in getattr(usage, "iterations", None) or []
    )
    stop = ""
    if response.stop_reason in ("refusal", "max_tokens"):
        stop = response.stop_reason
    elif fell_back or response.model != model:
        stop = "fallback"
    return Reply(text, usage.input_tokens, usage.output_tokens, response.model, stop)
