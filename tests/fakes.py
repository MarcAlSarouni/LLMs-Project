"""
Scripted fake LLMs so the whole graph runs offline, without an API key.

FakeProvider.get_llm(...) returns a real LangChain BaseChatModel (so create_react_agent accepts it)
that replies with scripted AIMessages; get_structured_output_llm(schema) returns an object whose
.invoke() returns scripted Pydantic objects. Replies are scripted per agent: the provider reads the
agent from the system prompt ("You are the Tutor agent", ...).
"""

import re
from collections import defaultdict, deque
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROLE_PATTERNS = [("router", "Router"), ("tutor", "Tutor agent"), ("reviewer", "Reviewer agent"),
                 ("quiz_master", "Quiz Master agent"), ("grader", "Grader agent"), ("responder", "front-desk agent")]


def role_of(messages) -> str:
    system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
    for role, marker in ROLE_PATTERNS:
        if re.search(re.escape(marker), system):
            return role
    return "unknown"


class FakeChatModel(BaseChatModel):
    provider: Any

    @property
    def _llm_type(self) -> str:
        return "fake-scripted"

    def bind_tools(self, tools, **kwargs):
        self.provider.bound_tools.append([t.name for t in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        role = role_of(messages)
        self.provider.calls.append((role, "chat"))
        self.provider.seen_messages[role].append(list(messages))
        queue = self.provider.chat[role]
        reply = queue.popleft() if queue else AIMessage(content=f"(default {role} reply)")
        return ChatResult(generations=[ChatGeneration(message=reply)])


class FakeStructured:
    def __init__(self, provider, schema):
        self.provider, self.schema = provider, schema

    def invoke(self, messages):
        role = role_of(messages)
        self.provider.calls.append((role, self.schema.__name__))
        queue = self.provider.structured[(role, self.schema.__name__)]
        if not queue:
            raise AssertionError(f"no scripted {self.schema.__name__} for {role}")
        item = queue.popleft()
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, self.schema) else self.schema.model_validate(item)


class FakeProvider:
    def __init__(self):
        self.chat = defaultdict(deque)
        self.structured = defaultdict(deque)
        self.calls = []
        self.bound_tools = []
        self.seen_messages = defaultdict(list)

    def get_llm(self, model=None, temperature=0.0):
        return FakeChatModel(provider=self)

    def get_structured_output_llm(self, schema, model=None, temperature=0.0):
        return FakeStructured(self, schema)

    def say(self, role, *messages):
        self.chat[role].extend(messages)

    def structure(self, role, schema_name, *items):
        self.structured[(role, schema_name)].extend(items)


def tool_call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])
