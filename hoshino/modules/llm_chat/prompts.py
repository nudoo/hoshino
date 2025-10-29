import logging
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .storage import MessageRecord

try:  # pragma: no cover - optional tool
    import tiktoken
except Exception:  # pragma: no cover
    tiktoken = None

LOGGER = logging.getLogger(__name__)

USER_INPUT_OVERFLOW = "user_input"
CONTEXT_OVERFLOW = "context"


class PromptOverflowError(RuntimeError):
    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass
class PromptAssemblyResult:
    messages: List[Dict[str, str]]
    history_used: List[MessageRecord]
    total_prompt_tokens: int
    user_tokens: int
    dropped_history: int


class TokenCounter:
    def __init__(self, fallback_ratio: float = 0.25, per_message_overhead: int = 4) -> None:
        self._fallback_ratio = fallback_ratio
        self._per_message_overhead = per_message_overhead
        self._encoding_cache: Dict[str, "tiktoken.Encoding"] = {}

    def _encoding_for_model(self, model: str):  # type: ignore[no-untyped-def]
        if not tiktoken:
            return None
        key = model or "default"
        if key in self._encoding_cache:
            return self._encoding_cache[key]
        try:
            encoding = tiktoken.encoding_for_model(model)  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - fallback path
            encoding = tiktoken.get_encoding("cl100k_base")  # type: ignore[attr-defined]
        self._encoding_cache[key] = encoding
        return encoding

    def count_text(self, text: str, model: str) -> int:
        encoding = self._encoding_for_model(model)
        if encoding:
            return len(encoding.encode(text or ""))
        approx = int(len(text or "") * self._fallback_ratio) + 1
        return max(1, approx)

    def count_message(self, role: str, content: str, model: str) -> int:
        tokens = self.count_text(content, model)
        # add a small overhead for role/metadata per message
        return tokens + self._per_message_overhead


def build_system_message(persona: str) -> Dict[str, str]:
    persona_text = persona.strip() if persona else "You are a helpful assistant."
    return {"role": "system", "content": persona_text}


def assemble_prompt(
    persona: str,
    history: Sequence[MessageRecord],
    user_message: str,
    model: str,
    token_budget: int,
    counter: TokenCounter,
    *,
    include_history: bool = True,
) -> PromptAssemblyResult:
    if token_budget <= 0:
        raise PromptOverflowError("Token budget must be positive.", CONTEXT_OVERFLOW)

    system_message = build_system_message(persona)
    system_tokens = counter.count_message(system_message["role"], system_message["content"], model)

    selected_history: List[MessageRecord] = []
    prompt_tokens = system_tokens

    history_seq = list(history) if include_history else []
    if include_history and history_seq:
        for record in reversed(history_seq):
            message_tokens = record.token_count if record.token_count is not None else counter.count_message(record.role, record.content, model)
            if prompt_tokens + message_tokens > token_budget:
                break
            selected_history.insert(0, record)
            prompt_tokens += message_tokens

    user_tokens = counter.count_message("user", user_message, model)
    if prompt_tokens + user_tokens > token_budget:
        # try removing history entirely
        prompt_tokens = system_tokens
        selected_history = []
        if prompt_tokens + user_tokens > token_budget:
            LOGGER.debug(
                "User input exceeds token budget: prompt=%s, user=%s, budget=%s",
                prompt_tokens,
                user_tokens,
                token_budget,
            )
            raise PromptOverflowError("User input is too long for the configured context window.", USER_INPUT_OVERFLOW)

    messages: List[Dict[str, str]] = [system_message]
    dropped_history = len(history_seq) - len(selected_history)
    for record in selected_history:
        messages.append({"role": record.role, "content": record.content})
    messages.append({"role": "user", "content": user_message})

    total_tokens = prompt_tokens + user_tokens
    return PromptAssemblyResult(
        messages=messages,
        history_used=selected_history,
        total_prompt_tokens=total_tokens,
        user_tokens=user_tokens,
        dropped_history=dropped_history,
    )
