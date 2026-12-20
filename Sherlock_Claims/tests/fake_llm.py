"""A scripted chat model so agent tests run without a Groq key or network."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedLLM(BaseChatModel):
    """Returns the scripted AIMessages in order; repeats the last one when it runs out.
    Records the messages it was called with in .calls."""

    script: list[AIMessage]
    calls: list = []
    i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        msg = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name: str, args: dict | None = None, id: str | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": id or f"call_{name}", "type": "tool_call"}


def ai(*tool_calls: dict, content: str = "") -> AIMessage:
    return AIMessage(content=content, tool_calls=list(tool_calls))
