"""Shared test doubles."""
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from llm.provider import LLMProvider


class ApiError(Exception):
    """A provider error that carries an HTTP status in `code`, like the Gemini SDK's errors."""

    def __init__(self, code: int, message: str = ""):
        super().__init__(message or f"{code} error")
        self.code = code


class FakeLLM(LLMProvider):
    """Returns a canned result and records what it was asked."""

    def __init__(self, result=None):
        self.result = result
        self.system = self.prompt = ""
        self.thinking = None
        self.calls = 0

    def generate_text(self, system, prompt, thinking=None):
        return ""

    def generate_structured(self, system, prompt, schema, thinking=None):
        self.system, self.prompt, self.thinking = system, prompt, thinking
        self.calls += 1
        return self.result


class ScriptedChatModel(BaseChatModel):
    """A chat model that plays back a fixed script of AIMessages, so agent behaviour can be tested
    deterministically: the test decides which tools the 'model' calls and when it stops."""

    script: list
    cursor: int = 0
    repeat_last: bool = False        # keep returning the last message forever (to test limits)
    seen: list = []                  # messages received on each call, for assertions

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):    # the agent binds tool schemas; the script ignores them
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        if self.cursor >= len(self.script):
            if not self.repeat_last:
                raise AssertionError("script exhausted: the agent called the model more often than scripted")
            last = self.script[-1]
            self.cursor += 1     # a real model returns a NEW message each time (new ids); LangGraph de-duplicates same ids
            msg = AIMessage(content=last.content, tool_calls=[
                {**tc, "id": f"{tc['id']}-r{self.cursor}"} for tc in (last.tool_calls or [])])
        else:
            msg = self.script[self.cursor]
            self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name: str, call_id: str = "c1", **args) -> AIMessage:
    """An AIMessage in which the model asks to run one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def say(text: str) -> AIMessage:
    return AIMessage(content=text)
