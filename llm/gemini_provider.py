"""Gemini implementation of LLMProvider (google-genai SDK)."""
import os

from google import genai
from google.genai import errors, types
from pydantic import ValidationError

import config
from llm.provider import LLMError, LLMProvider, T

THINKING_LEVELS = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}

# Retries come from the SDK (types.HttpRetryOptions), not from a loop of our own. Only server errors are retried: the
# SDK retries by status code and cannot tell a spent DAILY quota from a per-minute limit, and retrying a spent daily
# quota only delays the clear message. A 429 therefore fails at once with advice to wait or pick another model.
RETRY_STATUS_CODES = [500, 502, 503, 504]
RETRY_ATTEMPTS = 3            # total tries, including the first


def http_options() -> types.HttpOptions:
    return types.HttpOptions(
        timeout=int(config.LLM_TIMEOUT_S * 1000),
        retry_options=types.HttpRetryOptions(attempts=RETRY_ATTEMPTS, initial_delay=2.0, max_delay=6.0,
                                             http_status_codes=RETRY_STATUS_CODES))


def _is_daily_quota(exc: errors.APIError) -> bool:
    text = str(exc)
    return "PerDay" in text or "per day" in text.lower()


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None):
        key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError(
                "No Gemini API key found. Set the GOOGLE_API_KEY environment variable.", "auth"
            )
        self.model = model or config.GEMINI_MODEL
        self.client = genai.Client(api_key=key, http_options=http_options())

    # ------------------------------------------------------------ low level
    def _generate_once(self, cfg: types.GenerateContentConfig, prompt: str, has_thinking: bool):
        try:
            return self.client.models.generate_content(
                model=self.model, contents=prompt, config=cfg)
        except errors.APIError as exc:
            # Only a 400 that is about the thinking setting justifies dropping it. Any other 400
            # (bad key, bad request) must surface as itself.
            if has_thinking and getattr(exc, "code", None) == 400 and "thinking" in str(exc).lower():
                cfg.thinking_config = None
                return self.client.models.generate_content(
                    model=self.model, contents=prompt, config=cfg)
            raise

    def _generate(self, system: str, prompt: str, schema, thinking: str | None):
        cfg = types.GenerateContentConfig(system_instruction=system)
        if schema is not None:
            cfg.response_mime_type = "application/json"
            cfg.response_schema = schema
        level = THINKING_LEVELS.get(thinking or "")
        if level is not None:
            cfg.thinking_config = types.ThinkingConfig(thinking_level=level)
        return self._generate_once(cfg, prompt, level is not None)

    def _translate(self, exc: errors.APIError) -> LLMError:
        code = getattr(exc, "code", None)
        text = str(exc)
        if code in (401, 403) or "API_KEY_INVALID" in text or "API key not valid" in text:
            return LLMError("Gemini rejected the API key.", "auth")
        if code == 429:
            if _is_daily_quota(exc):
                return LLMError(
                    f"Daily Gemini free-tier quota for {self.model} is used up. Try another model "
                    "(sidebar, or GEMINI_GENERATION_MODEL) or retry after the quota resets.",
                    "rate_limit")
            return LLMError("Gemini rate limit reached. Wait a moment and retry.", "rate_limit")
        if code and code >= 500:
            return LLMError("Gemini is temporarily unavailable.", "unavailable")
        return LLMError(f"Gemini request failed ({code}).", "other")

    def _call(self, system: str, prompt: str, schema: type[T] | None,
              thinking: str | None = None) -> str:
        try:
            resp = self._generate(system, prompt, schema, thinking)
        except errors.APIError as exc:
            raise self._translate(exc) from exc
        except Exception as exc:  # network, timeout, etc.
            raise LLMError(f"Could not reach Gemini ({type(exc).__name__}).", "unavailable") from exc
        finish = getattr(resp.candidates[0], "finish_reason", None) if resp.candidates else None
        if finish is not None and getattr(finish, "name", str(finish)) == "MAX_TOKENS":
            raise LLMError("Gemini's answer was cut off. Ask for fewer items or a shorter output.",
                           "invalid_output")
        if not resp.text:
            raise LLMError("Gemini returned an empty response.", "invalid_output")
        return resp.text

    # ------------------------------------------------------------ interface
    def generate_text(self, system: str, prompt: str, thinking: str | None = None) -> str:
        return self._call(system, prompt, None, thinking)

    def generate_structured(self, system: str, prompt: str, schema: type[T],
                            thinking: str | None = None) -> T:
        last: Exception | None = None
        for _ in range(2):  # one retry on malformed JSON (truncation is not retried: same result)
            raw = self._call(system, prompt, schema, thinking)
            try:
                return schema.model_validate_json(raw)
            except ValidationError as exc:
                last = exc
        raise LLMError("Gemini returned output that did not match the expected format.",
                       "invalid_output") from last
