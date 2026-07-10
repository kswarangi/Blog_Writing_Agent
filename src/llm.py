"""LLM factory + small helpers (OpenAI)."""
from __future__ import annotations

from langchain_openai import ChatOpenAI


def get_llm(model: str, temperature: float = 0.7, max_tokens: int = 4096) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=180,
        max_retries=2,
    )


def to_text(message) -> str:
    """Normalize message content to a plain string (OpenAI returns a string,
    but stay defensive in case content arrives as a list of blocks)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(getattr(block, "text", str(block)))
        return "".join(parts)
    return str(content)
