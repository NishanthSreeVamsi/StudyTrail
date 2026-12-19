"""Running an agent and reading what it did. Shared by the top-level tutor and by the specialists it delegates to.

The loop itself is LangGraph's; this file only streams it and turns its messages into a readable trace."""
import logging
from dataclasses import dataclass

from langchain.agents.middleware import ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphRecursionError

try:                                  # httpx is a dependency of the Gemini SDK
    import httpx
    _TIMEOUTS: tuple = (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.TransportError)
except ImportError:                   # pragma: no cover
    _TIMEOUTS = (TimeoutError, ConnectionError)

LIMIT_MESSAGE_PREFIX = "Model call limits exceeded"
# Written by ToolCallLimitMiddleware when the OVERALL tool limit blocks a call (a per-tool block says "Do not call 'x'").
TOOL_LIMIT_MESSAGE = "Tool call limit exceeded. Do not make additional tool calls."
RETRY_DELAY_S = 1.0                   # tests set this to 0
log = logging.getLogger("ai_exam_tutor.agent")


def _chain(exc: BaseException):
    """The exception and what caused it (adapters wrap the SDK's error), at most five deep."""
    for _ in range(5):
        if exc is None:
            return
        yield exc
        exc = exc.__cause__ or exc.__context__


def status_of(exc: BaseException) -> int | None:
    """The HTTP status carried by an exception or its cause: the `code`, `status_code` or response status attribute."""
    for e in _chain(exc):
        for value in (getattr(e, "code", None), getattr(e, "status_code", None),
                      getattr(getattr(e, "response", None), "status_code", None)):
            if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
                return value
    return None


def _daily_quota(exc: BaseException) -> bool:
    return any("PerDay" in str(e) or "per day" in str(e).lower() for e in _chain(exc))


def is_transient(exc: BaseException) -> bool:
    """Worth ONE retry: a 5xx, a per-minute 429 (not the daily quota), or a timeout/connection error.
    Never a 400/401/403 or a spent daily quota: those cannot succeed on a second try and only burn quota."""
    code = status_of(exc)
    if code is not None:
        return code >= 500 or (code == 429 and not _daily_quota(exc))
    return any(isinstance(e, _TIMEOUTS) for e in _chain(exc))


def model_retry() -> ModelRetryMiddleware:
    """The ONLY retry layer for the agent's own chat model (the adapter's built-in retries are switched off)."""
    return ModelRetryMiddleware(max_retries=1, retry_on=is_transient, on_failure="error",
                                initial_delay=RETRY_DELAY_S)


def per_tool_limits(per_tool: dict, tool_names) -> list:
    """One ToolCallLimitMiddleware per limited tool that this agent actually has (blocked calls come back as
    a message to the model, they do not end the run)."""
    return [ToolCallLimitMiddleware(tool_name=name, run_limit=limit, exit_behavior="continue")
            for name, limit in per_tool.items() if name in tool_names]


@dataclass
class TraceStep:
    kind: str            # "tool_call" | "tool_result" | "answer"
    name: str = ""
    detail: str = ""
    agent: str = ""      # "" = the top-level tutor; otherwise the specialist that did it


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


def message_steps(m, agent: str = "") -> list[TraceStep]:
    """The trace steps one framework message stands for (used live while streaming, and for the summary)."""
    if isinstance(m, AIMessage):
        text = _text(m.content)
        if text.startswith(LIMIT_MESSAGE_PREFIX):          # written by the middleware, not by the model
            return [TraceStep("answer", detail=text[:200], agent=agent)]
        steps = [TraceStep("tool_call", tc["name"], str(tc["args"]), agent) for tc in (m.tool_calls or [])]
        if not m.tool_calls:
            steps.append(TraceStep("answer", detail=text[:200], agent=agent))
        return steps
    if isinstance(m, ToolMessage):
        return [TraceStep("tool_result", m.name or "", str(m.content)[:200], agent)]
    return []


def summarize(messages: list) -> tuple[int, int, str]:
    """(model calls, tool calls, final answer) from the framework's message list."""
    model_calls, tool_calls, final = 0, 0, ""
    for m in messages:
        if isinstance(m, AIMessage):
            text = _text(m.content)
            if text.startswith(LIMIT_MESSAGE_PREFIX):
                final = text
                continue
            model_calls += 1
            tool_calls += len(m.tool_calls or [])
            if not m.tool_calls:
                final = text
    return model_calls, tool_calls, final


def friendly_error(exc: Exception) -> str:
    code = status_of(exc)                  # classified by status code, not by searching the message text
    if code == 429:
        return ("The model's quota or rate limit was reached. Wait a little, or pick another model in the sidebar "
                "(free-tier quotas are per model per day).")
    if code in (401, 403) or (code == 400 and "API_KEY_INVALID" in str(exc)):   # Gemini reports a bad key as 400
        return "Gemini rejected the API key. Check the GOOGLE_API_KEY setting."
    return f"The tutor stopped because of an error ({type(exc).__name__}). Try again or rephrase the request."


def stream_messages(agent, request: str, recursion_limit: int, on_step=None, agent_name: str = ""):
    """Run `agent` on one request, streaming its updates. Returns (messages, stopped, failure).

    stopped is "completed", "recursion_limit" or "error"; `failure` is a user-readable reason when not completed."""
    messages, seen = [], set()
    stopped, failure = "completed", ""
    try:
        for update in agent.stream({"messages": [("user", request)]}, stream_mode="updates",
                                   config={"recursion_limit": recursion_limit}):
            for node_update in update.values():
                for m in (node_update.get("messages", []) if isinstance(node_update, dict) else []):
                    if getattr(m, "id", None) in seen:         # LangGraph can repeat a message id
                        continue
                    seen.add(getattr(m, "id", None))
                    messages.append(m)
                    for step in message_steps(m, agent_name):
                        if on_step:
                            on_step(step)
    except GraphRecursionError:
        stopped, failure = "recursion_limit", "The request needed more steps than allowed, so it was stopped."
    except Exception as exc:        # a model/API failure must end the request cleanly, not crash the page
        stopped, failure = "error", friendly_error(exc)
        # the user sees only the friendly text; keep the real cause (type, status, start of the message) for diagnosis
        log.warning("agent stopped by %s (status %s): %.300s", type(exc).__name__, status_of(exc), exc)
    return messages, stopped, failure
