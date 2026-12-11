"""The one place that knows which LLM we use. Graph nodes ask for a model; they never build one."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# gemini-3.8-flash won a Dec 2026 comparison on one real report: valid JSON, every number traced,
# and about 2.3x faster than gemini-3.5-flash. gemini-2.5-flash is closed to new API keys.
DEFAULT_MODELS = {"gemini": "gemini-3.8-flash", "ollama": "qwen2.5:7b"}
MAX_RETRIES = 6          # free-tier rate limits (HTTP 429) are retried with backoff


def provider() -> str:
    return os.getenv("HL_LLM_PROVIDER", "gemini")


def model_name() -> str:
    return os.getenv("HL_LLM_MODEL", DEFAULT_MODELS[provider()])


def get_chat_model() -> BaseChatModel:
    """A deterministic (temperature 0) chat model for the configured provider."""
    if provider() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("GOOGLE_API_KEY is not set. Add it to .env in the project root.")
        return ChatGoogleGenerativeAI(model=model_name(), temperature=0, max_retries=MAX_RETRIES)
    if provider() == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model_name(), temperature=0, num_ctx=16384)
    raise ValueError(f"Unknown HL_LLM_PROVIDER: {provider()}")
