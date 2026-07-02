from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

logger = logging.getLogger("dataformater")

T = TypeVar("T")


def _with_retries(call: Callable[[], T], *, retries: int, backoff: float) -> T:
    """
    Runs a call, retrying with exponential backoff on any exception.

    Input:
    - call: the zero-argument callable to run.
    - retries: extra attempts after the first failure.
    - backoff: initial delay in seconds, doubled per retry; 0 disables
      sleeping (useful in tests).

    Output:
    - The call's return value. Re-raises the last exception once all
      attempts are exhausted.
    """
    delay = backoff
    for attempt in range(retries + 1):
        try:
            return call()
        except Exception as exc:
            if attempt == retries:
                raise
            logger.warning(
                "LLM call failed (%s); retry %d/%d in %.1fs",
                exc,
                attempt + 1,
                retries,
                delay,
            )
            if delay > 0:
                time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


class LiteLLMClient:
    """The single adapter that talks to a real model provider via LiteLLM."""

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        retries: int = 3,
        backoff: float = 1.0,
    ):
        """
        Stores the model id, sampling settings, and retry policy.

        Input:
        - model: a LiteLLM model string (e.g. anthropic/claude-opus-4-8,
          openai/gpt-4o, ollama/llama3) that selects the provider.
        - temperature: default sampling temperature.
        - max_tokens: default completion cap.
        - retries: extra attempts per call on provider errors.
        - backoff: initial retry delay in seconds, doubled per retry.

        Output:
        - None.
        """
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._retries = retries
        self._backoff = backoff

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """
        Completes a prompt with the configured provider, retrying transient
        failures with exponential backoff.

        Input:
        - prompt: the prompt string.
        - kwargs: optional overrides for temperature and max_tokens.

        Output:
        - The model's text response (empty string if none). Raises
          RuntimeError if litellm is not installed; re-raises the provider
          error once retries are exhausted.

        Interacts with:
        - litellm.completion: performs the actual provider call.
        - _with_retries: wraps the call with the retry policy.
        """
        try:
            from litellm import completion  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise RuntimeError(
                "LiteLLMClient needs litellm. Install with: pip install dataformater[llm]"
            ) from exc

        def call() -> str:
            """
            Performs one provider completion attempt.

            Input:
            - None; uses the enclosing prompt and settings.

            Output:
            - The response text, empty string if the provider returned none.
            """
            response = completion(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", self._temperature),
                max_tokens=kwargs.get("max_tokens", self._max_tokens),
            )
            return response.choices[0].message.content or ""

        return _with_retries(call, retries=self._retries, backoff=self._backoff)
