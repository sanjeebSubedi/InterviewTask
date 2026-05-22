"""Ollama provider using the local /api/chat endpoint with structured outputs."""

from __future__ import annotations

import json
from typing import TypeVar

from ollama import Client
from pydantic import BaseModel, ValidationError

from . import LLMProvider, ProviderError


T = TypeVar("T", bound=BaseModel)


DEFAULT_MODEL = "gemma4:31b-cloud"


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, model: str | None = None, client: Client | None = None) -> None:
        self.model = model or DEFAULT_MODEL
        self._client = client or Client()

    def complete_structured(
        self,
        system: str,
        user: str,
        response_model: type[T],
        *,
        max_retries: int = 2,
    ) -> T:
        schema = response_model.model_json_schema()
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": user
                + "\n\nRespond ONLY with JSON matching this schema:\n"
                + json.dumps(schema),
            },
        ]
        last_err: Exception | None = None
        for _ in range(max_retries + 1):
            response = self._client.chat(
                model=self.model,
                messages=messages,
                format=schema,
            )
            content = _content_from_response(response)
            try:
                return response_model.model_validate_json(content)
            except (ValidationError, ValueError, json.JSONDecodeError) as err:
                last_err = err
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous response failed validation: "
                            f"{err}. Return a valid JSON object matching the schema."
                        ),
                    }
                )
        raise ProviderError(f"Ollama failed after {max_retries + 1} attempts: {last_err}")


def _content_from_response(response: object) -> str:
    msg = getattr(response, "message", None) or (response.get("message") if isinstance(response, dict) else None)
    if msg is None:
        raise ProviderError("Ollama response missing 'message'")
    content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
    if not content:
        raise ProviderError("Ollama response message has no content")
    return content
