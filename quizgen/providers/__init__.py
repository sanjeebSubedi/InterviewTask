"""LLM provider abstraction.

Agents own prompt text and response schemas. Providers only know how to take a
(system, user, response_model) and return a validated instance of response_model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

from ..models import ProviderName


T = TypeVar("T", bound=BaseModel)


class ProviderError(RuntimeError):
    """Raised when a provider cannot return a valid structured response."""


class LLMProvider(ABC):
    name: ProviderName
    model: str

    @abstractmethod
    def complete_structured(
        self,
        system: str,
        user: str,
        response_model: type[T],
        *,
        max_retries: int = 2,
    ) -> T:
        """Return a validated instance of `response_model`."""


def create_provider(name: ProviderName, model: str | None = None) -> LLMProvider:
    if name == "claude":
        from .claude import ClaudeProvider

        return ClaudeProvider(model=model)
    if name == "ollama":
        from .ollama import OllamaProvider

        return OllamaProvider(model=model)
    raise ValueError(f"unknown provider: {name}")


__all__ = ["LLMProvider", "ProviderError", "create_provider"]
