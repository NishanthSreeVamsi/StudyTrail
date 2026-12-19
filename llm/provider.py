"""Provider-neutral LLM interface so the tutor never imports a vendor SDK."""
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

from errors import TutorError

T = TypeVar("T", bound=BaseModel)


class LLMError(TutorError):
    """kind: auth | rate_limit | invalid_output | unavailable | other. Message is user-safe."""

    def __init__(self, message: str, kind: str = "other"):
        super().__init__(message)
        self.kind = kind


class LLMProvider(ABC):
    @abstractmethod
    def generate_text(self, system: str, prompt: str, thinking: str | None = None) -> str: ...

    @abstractmethod
    def generate_structured(self, system: str, prompt: str, schema: type[T],
                            thinking: str | None = None) -> T:
        """Return an instance of `schema`, or raise LLMError.

        `thinking` is a hint ("minimal" | "low" | "medium" | "high") for how much hidden
        reasoning to spend; providers that lack the concept ignore it."""
