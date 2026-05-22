import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from quizgen.providers import ProviderError
from quizgen.providers.claude import ClaudeProvider
from quizgen.providers.ollama import OllamaProvider


class _Demo(BaseModel):
    name: str
    count: int


class _FakeAnthropic:
    def __init__(self, tool_inputs: list[dict[str, Any]]):
        self._tool_inputs = list(tool_inputs)
        self.calls: list[dict[str, Any]] = []
        self.messages = self  # provide .messages.create

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._tool_inputs:
            return SimpleNamespace(content=[])
        nxt = self._tool_inputs.pop(0)
        block = SimpleNamespace(type="tool_use", name="emit_structured_response", input=nxt)
        return SimpleNamespace(content=[block])


def test_claude_returns_validated_model_on_first_try():
    fake = _FakeAnthropic([{"name": "alice", "count": 3}])
    provider = ClaudeProvider(model="claude-test", client=fake)  # type: ignore[arg-type]
    out = provider.complete_structured("sys", "user", _Demo)
    assert out == _Demo(name="alice", count=3)
    call = fake.calls[0]
    assert call["tools"][0]["name"] == "emit_structured_response"
    assert call["tool_choice"]["name"] == "emit_structured_response"
    assert call["model"] == "claude-test"


def test_claude_retries_on_validation_error_then_succeeds():
    fake = _FakeAnthropic(
        [
            {"name": "alice", "count": "not-an-int"},  # invalid
            {"name": "alice", "count": 7},              # valid
        ]
    )
    provider = ClaudeProvider(model="claude-test", client=fake)  # type: ignore[arg-type]
    out = provider.complete_structured("sys", "user", _Demo)
    assert out.count == 7
    # second call should have an additional message with the validation feedback
    assert len(fake.calls) == 2
    assert any("failed validation" in m["content"] for m in fake.calls[1]["messages"])


def test_claude_raises_after_exhausting_retries():
    fake = _FakeAnthropic(
        [
            {"name": "a", "count": "x"},
            {"name": "a", "count": "y"},
            {"name": "a", "count": "z"},
        ]
    )
    provider = ClaudeProvider(model="claude-test", client=fake)  # type: ignore[arg-type]
    with pytest.raises(ProviderError):
        provider.complete_structured("sys", "user", _Demo, max_retries=2)


class _FakeOllama:
    def __init__(self, contents: list[str]):
        self._contents = list(contents)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"message": {"content": self._contents.pop(0)}}


def test_ollama_returns_validated_model():
    fake = _FakeOllama([json.dumps({"name": "bob", "count": 5})])
    provider = OllamaProvider(model="m", client=fake)  # type: ignore[arg-type]
    out = provider.complete_structured("sys", "user", _Demo)
    assert out == _Demo(name="bob", count=5)
    call = fake.calls[0]
    assert call["format"] == _Demo.model_json_schema()


def test_ollama_retries_on_invalid_json():
    fake = _FakeOllama(
        [
            "not-json-at-all",
            json.dumps({"name": "bob", "count": 9}),
        ]
    )
    provider = OllamaProvider(model="m", client=fake)  # type: ignore[arg-type]
    out = provider.complete_structured("sys", "user", _Demo)
    assert out.count == 9
    assert len(fake.calls) == 2
