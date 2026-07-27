"""
Pluggable LLM provider interface.

The rest of the package only depends on the `LLMProvider` abstract
interface, not on any specific vendor SDK. This keeps `shacl_nl`
model-agnostic: swap providers via `get_llm_provider(...)` or by
implementing your own subclass.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Minimal interface every provider must implement."""

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Send a system + user prompt, return the raw text response."""
        raise NotImplementedError


class AnthropicProvider(LLMProvider):
    """Uses the Anthropic Messages API. Requires `pip install shacl-nl[anthropic]`."""

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError(
                "AnthropicProvider requires the `anthropic` package. "
                "Install with: pip install shacl-nl[anthropic]"
            ) from e

        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._model = model

    def complete(self, system: str, user: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=2000,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class OpenAIProvider(LLMProvider):
    """Uses the OpenAI Chat Completions API. Requires `pip install shacl-nl[openai]`."""

    def __init__(self, model: str = "gpt-4o", api_key: str | None = None):
        try:
            import openai
        except ImportError as e:
            raise ImportError(
                "OpenAIProvider requires the `openai` package. "
                "Install with: pip install shacl-nl[openai]"
            ) from e

        self._client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._model = model

    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""


class EchoProvider(LLMProvider):
    """
    Test/offline provider with no external calls or API key required.

    Returns a fixed or callback-generated response. Useful for unit
    tests and for dry-running the pipeline before wiring up real
    credentials.
    """

    def __init__(self, fixed_response: str | None = None, fn=None):
        if fixed_response is None and fn is None:
            raise ValueError("EchoProvider needs either fixed_response or fn")
        self._fixed_response = fixed_response
        self._fn = fn

    def complete(self, system: str, user: str) -> str:
        if self._fn is not None:
            return self._fn(system, user)
        return self._fixed_response


_PROVIDERS = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "echo": EchoProvider,
}


def get_llm_provider(provider: str, model: str | None = None, api_key: str | None = None, **kwargs) -> LLMProvider:
    """
    Factory for LLM providers.

    Args:
        provider: one of "anthropic", "openai", "echo", or a key
            registered via `register_provider`.
        model: model name override (provider-specific default used if omitted).
        api_key: explicit API key (falls back to the provider's standard env var).
        **kwargs: forwarded to the provider constructor (e.g. EchoProvider's fixed_response).
    """
    try:
        cls = _PROVIDERS[provider]
    except KeyError:
        raise ValueError(
            f"Unknown provider '{provider}'. Available: {sorted(_PROVIDERS)}"
        ) from None

    if provider == "echo":
        return cls(**kwargs)

    init_kwargs = {"api_key": api_key, **kwargs}
    if model is not None:
        init_kwargs["model"] = model
    return cls(**init_kwargs)


def register_provider(name: str, cls: type[LLMProvider]) -> None:
    """Register a custom LLMProvider subclass under `name` for use with get_llm_provider."""
    if not issubclass(cls, LLMProvider):
        raise TypeError("cls must subclass LLMProvider")
    _PROVIDERS[name] = cls
