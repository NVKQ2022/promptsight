"""Lightweight token estimation helper with optional tiktoken accuracy."""

from __future__ import annotations

import math
from typing import Any, Optional


def estimate_tokens(text: Any, model: Optional[str] = None) -> int:
    """Estimate LLM token count for text or structured payloads.

    Uses `tiktoken` when installed; falls back to a deterministic 4-char/token
    heuristic calibrated for English/code/JSON mixed prompts.
    """
    if text is None:
        return 0
    raw = text if isinstance(text, str) else str(text)
    if not raw:
        return 0

    try:
        import tiktoken  # type: ignore[import-not-found]

        if model:
            try:
                enc = tiktoken.encoding_for_model(model)
            except KeyError:
                enc = tiktoken.get_encoding("cl100k_base")
        else:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(raw))
    except ImportError:
        pass

    return max(1, math.ceil(len(raw) / 4))
