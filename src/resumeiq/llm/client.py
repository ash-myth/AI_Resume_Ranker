from __future__ import annotations

import random
import time
from typing import Any, Literal

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

from resumeiq.config import get_settings
from resumeiq.logging_utils import get_logger

logger = get_logger(__name__)

LLMProvider = Literal["groq", "nvidia", "custom"]


def resolve_openai_client(
    provider: LLMProvider = "nvidia",
    vision: bool = False,
    model_override: str | None = None,
) -> tuple[OpenAI, str]:
    """Instantiate an OpenAI-compatible client and model ID for NVIDIA NIM, Groq, or custom base URL."""
    settings = get_settings()
    if provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not configured in environment.")
        model = model_override or "openai/gpt-oss-120b"
        return (
            OpenAI(
                api_key=settings.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
                timeout=settings.ocr_request_timeout,
            ),
            model,
        )

    if provider == "custom":
        if not settings.custom_llm_base_url:
            raise ValueError("CUSTOM_LLM_BASE_URL is not configured in environment.")
        client = OpenAI(
            api_key=settings.custom_llm_api_key,
            base_url=settings.custom_llm_base_url,
            timeout=settings.ocr_request_timeout,
        )
        model = model_override or settings.custom_llm_model or ""
        if not model:
            models = client.models.list()
            if models.data:
                model = models.data[0].id
        if not model:
            raise ValueError("CUSTOM_LLM_MODEL could not be determined from custom endpoint.")
        return client, model

    if not settings.nvidia_api_key:
        raise ValueError("NVIDIA_API_KEY is not configured in environment.")
    default_model = settings.nvidia_vision_model if vision else "nvidia/nemotron-3.5-super-vl-120b-a12b"
    return (
        OpenAI(
            api_key=settings.nvidia_api_key,
            base_url="https://integrate.api.nvidia.com/v1",
            timeout=settings.ocr_request_timeout,
        ),
        model_override or default_model,
    )


def build_vision_messages(prompt: str, image_b64: str, mime_type: str = "image/png") -> list[dict[str, Any]]:
    """Build single-image OpenAI multimodal chat messages (compatible with NIM 1-image constraint)."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
                },
            ],
        }
    ]


def _retry_delay(exc: Exception, attempt: int, base_delay: float) -> float:
    response = getattr(exc, "response", None)
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return max(0.5, min(30.0, float(retry_after)))
            except ValueError:
                pass
    return base_delay * (2**attempt) + random.uniform(0.1, 0.6)


def call_chat_with_retry(
    client: OpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    max_tokens: int = 1200,
    response_format: dict[str, Any] | None = None,
    extra_body: dict[str, Any] | None = None,
    max_retries: int | None = None,
    base_delay: float = 1.5,
) -> str:
    """Execute chat.completions.create with HTTP 429 and transient failure backoff."""
    retries = get_settings().ocr_max_retries if max_retries is None else max_retries
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    if extra_body is not None:
        kwargs["extra_body"] = extra_body

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            content = (choice.message.content or "").strip()
            if getattr(choice, "finish_reason", None) == "length" and not content:
                logger.warning("Model %s hit max_tokens=%d before emitting output content.", model, max_tokens)
            return content
        except RateLimitError as exc:
            last_exc = exc
            if attempt >= retries:
                break
            delay = _retry_delay(exc, attempt, base_delay)
            logger.warning("Rate limited (HTTP 429) calling %s; retrying in %.2fs", model, delay)
            time.sleep(delay)
        except (APITimeoutError, APIConnectionError) as exc:
            last_exc = exc
            if attempt >= retries:
                break
            delay = _retry_delay(exc, attempt, base_delay)
            logger.warning("Transient network error calling %s (%s); retrying in %.2fs", model, exc, delay)
            time.sleep(delay)
        except APIStatusError as exc:
            last_exc = exc
            if exc.status_code not in {429, 500, 502, 503, 504} or attempt >= retries:
                raise
            delay = _retry_delay(exc, attempt, base_delay)
            logger.warning("HTTP %s from %s; retrying in %.2fs", exc.status_code, model, delay)
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc
