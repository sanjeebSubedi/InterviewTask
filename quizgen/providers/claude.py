"""Claude provider via the Anthropic SDK.

Uses tool_use with a Pydantic-derived input_schema, then validates the tool
input back into the requested response_model.
"""

from __future__ import annotations

from typing import Any, TypeVar

from anthropic import Anthropic
from pydantic import BaseModel, ValidationError

from . import LLMProvider, ProviderError


T = TypeVar("T", bound=BaseModel)


DEFAULT_MODEL = "claude-haiku-4-5"
TOOL_NAME = "emit_structured_response"


def _inline_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline `$defs` references so Anthropic's tool input_schema accepts the shape."""
    defs = schema.pop("$defs", None) or schema.pop("definitions", None) or {}

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node and node["$ref"].startswith("#/$defs/"):
                name = node["$ref"].split("/")[-1]
                target = defs.get(name, {})
                merged = {k: v for k, v in node.items() if k != "$ref"}
                resolved = _resolve(target)
                if isinstance(resolved, dict):
                    return {**resolved, **merged}
                return resolved
            return {k: _resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    return _resolve(schema)


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(self, model: str | None = None, client: Anthropic | None = None) -> None:
        self.model = model or DEFAULT_MODEL
        self._client = client or Anthropic()

    def complete_structured(
        self,
        system: str,
        user: str,
        response_model: type[T],
        *,
        max_retries: int = 2,
    ) -> T:
        schema = _inline_defs(response_model.model_json_schema())
        tool = {
            "name": TOOL_NAME,
            "description": f"Return a structured {response_model.__name__} object.",
            "input_schema": schema,
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        last_err: Exception | None = None
        for _ in range(max_retries + 1):
            response = self._client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=system,
                tools=[tool],
                tool_choice={"type": "tool", "name": TOOL_NAME},
                messages=messages,
            )
            tool_input = _find_tool_use(response, TOOL_NAME)
            if tool_input is None:
                last_err = ProviderError("Claude did not return a tool_use block")
            else:
                try:
                    return response_model.model_validate(tool_input)
                except ValidationError as err:
                    last_err = err
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response failed validation: "
                                f"{err}. Return a valid response now."
                            ),
                        }
                    )
        raise ProviderError(f"Claude failed after {max_retries + 1} attempts: {last_err}")


def _find_tool_use(response: Any, name: str) -> dict[str, Any] | None:
    for block in getattr(response, "content", []) or []:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == name:
            return dict(getattr(block, "input", {}) or {})
    return None
