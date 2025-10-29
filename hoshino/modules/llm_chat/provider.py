import asyncio
import logging
import random
from typing import Dict, List, Optional, Sequence, Tuple

from hoshino import aiorequests

try:  # pragma: no cover - fallback if requests missing
    from requests import exceptions as requests_exceptions
except Exception:  # pragma: no cover
    requests_exceptions = None

from .config import ProviderConfig

LOGGER = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    pass


class BaseProvider:
    @property
    def configured(self) -> bool:
        raise NotImplementedError

    async def chat(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: Optional[int],
    ) -> Tuple[str, Dict[str, int]]:
        raise NotImplementedError


class OpenAIProvider(BaseProvider):
    def __init__(
        self,
        config: ProviderConfig,
        logger: logging.Logger,
        *,
        backoff_initial: float = 1.0,
        backoff_max: float = 10.0,
    ) -> None:
        self._api_key = config.api_key
        self._base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
        self._model_default = config.model or "gpt-4o-mini"
        self._timeout = max(1, int(config.timeout or 30))
        self._max_retries = max(0, int(config.max_retries or 3))
        self._organization = config.organization
        self._logger = logger
        self._backoff_initial = max(0.5, float(backoff_initial))
        self._backoff_max = max(self._backoff_initial, float(backoff_max))

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._organization:
            headers["OpenAI-Organization"] = self._organization
        return headers

    def _url(self) -> str:
        return f"{self._base_url}/chat/completions"

    async def chat(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: Optional[int],
    ) -> Tuple[str, Dict[str, int]]:
        if not self.configured:
            raise ProviderError("LLM provider is not configured. Please set an API key first.")

        payload: Dict[str, object] = {
            "model": model or self._model_default,
            "messages": list(messages),
            "temperature": max(0.0, min(2.0, float(temperature))),
        }
        if max_tokens and max_tokens > 0:
            payload["max_tokens"] = int(max_tokens)

        headers = self._headers()
        url = self._url()
        attempt = 0
        delay = self._backoff_initial
        last_error: Optional[str] = None

        while True:
            try:
                self._logger.debug(
                    "llm_chat.provider.request model=%s msgs=%s temp=%s max_tokens=%s attempt=%s",
                    payload["model"],
                    len(payload["messages"]),
                    payload["temperature"],
                    payload.get("max_tokens"),
                    attempt + 1,
                )
                response = await aiorequests.post(url, json=payload, headers=headers, timeout=self._timeout)
                status = response.status_code
                if 200 <= status < 300:
                    data = await response.json()
                    choices = data.get("choices", []) if isinstance(data, dict) else []
                    if not choices:
                        raise ProviderError("LLM provider returned an empty response.")
                    first = choices[0]
                    message = first.get("message", {}) if isinstance(first, dict) else {}
                    content = message.get("content", "")
                    usage = data.get("usage", {}) if isinstance(data, dict) else {}
                    completion_text = content.strip()
                    self._logger.debug(
                        "llm_chat.provider.success status=%s completion_chars=%s prompt_tokens=%s completion_tokens=%s",
                        status,
                        len(completion_text),
                        usage.get("prompt_tokens"),
                        usage.get("completion_tokens"),
                    )
                    return completion_text, {k: int(v) for k, v in usage.items() if isinstance(v, (int, float))}

                text_body = ""
                try:
                    text_body = await response.text
                except Exception:  # pragma: no cover - diagnostic path
                    text_body = ""

                if status in RETRYABLE_STATUS and attempt < self._max_retries:
                    last_error = f"HTTP {status}: {text_body[:200]}"
                    self._logger.warning(
                        "llm_chat.provider.retryable status=%s attempt=%s reason=%s",
                        status,
                        attempt + 1,
                        last_error,
                    )
                else:
                    try:
                        payload_json = await response.json()
                        error_msg = payload_json.get("error", {}).get("message") if isinstance(payload_json, dict) else None
                    except Exception:
                        error_msg = None
                    raise ProviderError(error_msg or f"LLM provider error HTTP {status}: {text_body[:200]}")

            except ProviderError:
                raise
            except asyncio.TimeoutError as exc:
                last_error = f"timeout: {exc}"
                self._logger.warning(
                    "llm_chat.provider.timeout attempt=%s info=%s",
                    attempt + 1,
                    last_error,
                )
            except Exception as exc:
                if requests_exceptions and isinstance(exc, requests_exceptions.RequestException):
                    last_error = str(exc)
                else:
                    last_error = str(exc)
                self._logger.warning(
                    "llm_chat.provider.exception attempt=%s info=%s",
                    attempt + 1,
                    last_error,
                )

            attempt += 1
            if attempt > self._max_retries:
                message = last_error or "unknown error"
                raise ProviderError(f"LLM provider request failed after retries: {message}")

            sleep_time = min(self._backoff_max, delay) + random.uniform(0, 0.3)
            await asyncio.sleep(sleep_time)
            delay = min(self._backoff_max, delay * 2)


def create_provider(
    config: ProviderConfig,
    *,
    logger: Optional[logging.Logger] = None,
    backoff_initial: float = 1.0,
    backoff_max: float = 10.0,
) -> OpenAIProvider:
    provider_logger = logger or LOGGER
    return OpenAIProvider(config, provider_logger, backoff_initial=backoff_initial, backoff_max=backoff_max)
