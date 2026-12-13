"""Google Gemini LLM factory and structured-output helpers."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from talent_market_scout.config import Settings


class LLMConfigError(Exception):
    """Raised when the Gemini API key is missing."""


def create_gemini_llm(
    settings: Settings,
    *,
    temperature: float = 0.0,
) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance from Settings."""
    if not settings.has_google_credentials():
        raise LLMConfigError(
            "GOOGLE_API_KEY is not configured. Set GOOGLE_API_KEY in .env."
        )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
    )
