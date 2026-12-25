"""Turns provider errors into advice someone can act on."""

from __future__ import annotations

import re

from config.settings import Settings


def advice(message: str, settings: Settings) -> str:
    """A sentence about the likely fix, or an empty string when the cause is not recognised."""
    text = message.lower()
    where = settings.openai_base_url or "the model provider"
    if re.search(r"context (length|size|window)|exceeds? the (available|maximum) context|too many tokens|n_ctx", text):
        return (
            "The text did not fit in the model's context. Load the model with a longer context, or lower "
            "SOURCE_EXCERPT_CHARS and the number of sources."
        )
    if re.search(r"timed? ?out|timeout", text):
        return f"The model took longer than LLM_TIMEOUT_SECONDS ({settings.llm_timeout_seconds:g}). Raise it."
    if re.search(r"connection (error|refused|reset)|could ?n.t connect|cannot connect|connect(ion)? ?error", text):
        return f"Could not reach {where}. Check that the server is running and OPENAI_BASE_URL is right."
    if re.search(r"\b401\b|unauthori[sz]ed|invalid api key|incorrect api key|authentication", text):
        return "The provider refused the key. Check OPENAI_API_KEY."
    if re.search(r"model.{0,60}(not found|does not exist|not loaded|no models? loaded)|no models? loaded", text):
        return f"The model '{settings.openai_model}' is not available. Check OPENAI_MODEL and that it is loaded."
    if re.search(r"response_format|json_schema|json_object", text):
        return (
            "The server rejected the answer format. Try another LLM_RESPONSE_FORMAT: json_schema, json_object or none."
        )
    if re.search(r"\b429\b|rate limit|quota|insufficient", text):
        return "The provider's rate limit or quota was reached. Wait, or check the account's billing."
    return ""
