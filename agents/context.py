"""Everything a tool needs, held in one object so tools stay small and testable.

Tools can run in parallel (the model may ask for several at once, and specialists run inside a tool), so every counter
and budget that more than one tool touches is changed under `ctx._lock` and RESERVED before the work starts."""
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import config
from llm.provider import LLMProvider
from schemas.models import ParsedDocument


class _Counted(LLMProvider):
    """Wraps a provider so every generator/verifier call is counted on the context (quota use is the real cost)."""

    def __init__(self, inner: LLMProvider, ctx: "TutorContext"):
        self._inner, self._ctx = inner, ctx

    def generate_text(self, system, prompt, thinking=None):
        self._ctx.count_llm_call()
        return self._inner.generate_text(system, prompt, thinking)

    def generate_structured(self, system, prompt, schema, thinking=None):
        self._ctx.count_llm_call()
        return self._inner.generate_structured(system, prompt, schema, thinking)


def _size(obj) -> int:
    """How much valid material an artifact holds: items in a list, points in a summary."""
    if isinstance(obj, list):
        return len(obj)
    sections = getattr(obj, "sections", None)
    return sum(len(s.points) for s in sections) if sections is not None else 1


@dataclass
class TutorContext:
    doc: ParsedDocument
    domain: str
    topic: str = ""
    allow_general: bool = False
    # Builds the LLM used INSIDE the generators (structured outputs). Separate from the agent's own
    # chat model, so tests can inject a fake and the two can use different models/thinking levels.
    provider_factory: Callable[[], LLMProvider] | None = None
    reviewer_factory: Callable[[], LLMProvider] | None = None   # builds the verifier's model; see `reviewer`
    artifacts: dict[str, Any] = field(default_factory=dict)   # id -> flashcards / quiz / summary / solution
    meta: dict[str, dict] = field(default_factory=dict)       # artifact id -> how it was asked for (count, focus, owner)
    # Team mode: specialists run inside tool calls (maybe on another thread), so their steps are collected here
    # and shown by the main thread, which is the only one allowed to touch the Streamlit page.
    trace: list = field(default_factory=list)
    pending: list = field(default_factory=list)               # steps not yet shown live
    sub_model_calls: int = 0                                  # chat-model calls actually used inside specialists
    sub_tool_calls: int = 0
    team_reserved: int = 0                                    # model calls promised to running/finished specialists
    llm_calls: int = 0                                        # generator + verifier calls (each one spends quota)
    verifications: int = 0                                    # model-based reviews so far in this request
    _counter: int = 0
    _owners: int = 0
    _provider: LLMProvider | None = None
    _reviewer: LLMProvider | None = None
    _lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)

    # ------------------------------------------------------------------ trace
    def record(self, step, live: bool = True) -> None:
        self.trace.append(step)
        if live:
            self.pending.append(step)

    def flush(self, on_step) -> None:
        """Show steps recorded since the last flush (called from the main thread)."""
        while self.pending:
            step = self.pending.pop(0)
            if on_step:
                on_step(step)

    def reset_request(self) -> None:
        """Start of a request: clear everything that is counted per request."""
        with self._lock:
            self.trace.clear()
            self.pending.clear()
            self.sub_model_calls = self.sub_tool_calls = self.team_reserved = 0
            self.llm_calls = self.verifications = 0

    # ------------------------------------------------------------------ models
    def count_llm_call(self) -> None:
        with self._lock:
            self.llm_calls += 1

    @property
    def provider(self) -> LLMProvider:
        with self._lock:
            if self._provider is None:
                if self.provider_factory is None:
                    from llm.gemini_provider import GeminiProvider
                    inner = GeminiProvider()
                else:
                    inner = self.provider_factory()
                self._provider = _Counted(inner, self)
            return self._provider

    @property
    def reviewer(self) -> LLMProvider:
        """The model that checks generated material: reviewer_factory, else REVIEWER_MODEL, else the generators' own
        provider. REVIEWER_MODEL applies in the app too, whatever provider_factory is."""
        with self._lock:
            if self._reviewer is None:
                if self.reviewer_factory is not None:
                    self._reviewer = _Counted(self.reviewer_factory(), self)
                elif config.REVIEWER_MODEL:
                    from llm.gemini_provider import GeminiProvider
                    self._reviewer = _Counted(GeminiProvider(model=config.REVIEWER_MODEL), self)
                else:
                    return self.provider
            return self._reviewer

    # ------------------------------------------------------------------ budgets (reserve BEFORE doing the work)
    def reserve_verification(self, limit: int) -> bool:
        with self._lock:
            if self.verifications >= limit:
                return False
            self.verifications += 1
            return True

    def reserve_team(self, wanted: int, budget: int) -> int:
        """Promise a specialist up to `wanted` model calls without ever exceeding the team budget. Returns the number
        granted (0 = none left)."""
        with self._lock:
            granted = max(0, min(wanted, budget - self.team_reserved))
            self.team_reserved += granted
            return granted

    def settle_team(self, granted: int, used_model: int, used_tools: int) -> None:
        """A specialist finished: give back the calls it did not use and record the ones it did."""
        with self._lock:
            self.team_reserved -= max(0, granted - used_model)
            self.sub_model_calls += used_model
            self.sub_tool_calls += used_tools

    # ------------------------------------------------------------------ artifacts
    def new_owner(self, role: str) -> str:
        with self._lock:
            self._owners += 1
            return f"{role}#{self._owners}"

    def artifacts_of(self, owner: str) -> list[str]:
        with self._lock:
            return [a for a, m in self.meta.items() if owner and m.get("owner") == owner]

    def store_revision(self, kind: str, obj: Any, replaces: str = "", **meta) -> tuple[str, bool]:
        """Keep a full result for the UI and give the model a short handle instead of the whole object.

        `replaces` names an earlier result of the same kind. A revision supersedes it only if it holds at least as much
        valid material; otherwise the original is kept. Returns (artifact id, kept_original)."""
        with self._lock:
            old = self.artifacts.get(replaces) if replaces and replaces.split("-")[0] == kind else None
            if old is not None and _size(obj) < _size(old):
                return replaces, True
            self._counter += 1
            artifact_id = f"{kind}-{self._counter}"
            if old is not None:
                del self.artifacts[replaces]
                self.meta.pop(replaces, None)
            self.artifacts[artifact_id] = obj
            self.meta[artifact_id] = meta
            return artifact_id, False

    def store(self, kind: str, obj: Any, replaces: str = "", **meta) -> str:
        return self.store_revision(kind, obj, replaces, **meta)[0]


@dataclass
class AgentLimits:
    """Hard bounds on one request. The free Gemini tier allows ~20 calls per model per day, and every
    generator tool spends one of them on top of the agent's own model calls, so keep these small."""
    max_model_calls: int = 8
    max_tool_calls: int = 10
    model: str = config.GEMINI_MODEL
    thinking: str = "minimal"        # the agent only routes; the generators do the heavy reasoning
    # Team mode (specialists). Each specialist gets its own small budget; team_budget caps the model calls of ALL
    # specialists together for one request (a hard cap: a specialist is given what is left, or refused).
    specialist_model_calls: int = 6
    specialist_tool_calls: int = 6
    team_budget: int = 14
    # Per-tool caps per request: one generate call plus one revision, a few exercises, the verifier rounds.
    per_tool: dict = field(default_factory=lambda: {
        "generate_flashcards": 2, "generate_quiz": 2, "generate_summary": 2, "solve_exercise": 3,
        "verify_artifact": config.MAX_VERIFY_ROUNDS, "ask_study_material_specialist": 2})

    def recursion_for(self, model_calls: int) -> int:
        # A last-resort backstop, NOT the real limit (the call-limit middleware is). LangGraph counts graph
        # steps, and every middleware hook is a step: one model -> tool loop costs about 5 steps, plus one for each
        # per-tool limit middleware.
        return (6 + len(self.per_tool)) * model_calls + 10

    @property
    def specialist_recursion_limit(self) -> int:
        return self.recursion_for(self.specialist_model_calls)

    @property
    def recursion_limit(self) -> int:
        return self.recursion_for(self.max_model_calls)
