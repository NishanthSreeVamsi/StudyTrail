"""Central configuration for StudyTrail."""
import os
import shutil

# Tesseract: env override first, then PATH (Linux servers), then the usual Windows install folder.
TESSERACT_CMD = (os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
                 or r"C:\Program Files\Tesseract-OCR\tesseract.exe")
OCR_LANGUAGE = os.environ.get("OCR_LANGUAGE", "eng")
OCR_DPI = 300
OCR_TIMEOUT_S = 60

# Page classification thresholds
MIN_TEXT_CHARS = 50           # fewer extracted characters than this => no usable text layer
SCANNED_IMAGE_COVERAGE = 0.5  # fraction of page area covered by images => image-based page
STAMP_TEXT_MAX_CHARS = 400    # a mostly-image page with less text than this is OCR'd (stamps, watermarks)
GARBAGE_TEXT_RATIO = 0.2      # text layers this garbled ((cid:..), U+FFFD) are ignored and OCR'd
VECTOR_MIN_DRAWINGS = 20      # text-less, image-less page with this many vector shapes may be outlined text

# Ingestion limits and guards
MAX_PAGES = int(os.environ.get("MAX_PAGES", "40"))               # one chapter, not a whole book; OCR is slow and prompts get truncated
MIN_DOCUMENT_CHARS = 200      # below this total, there is nothing to build learning material from
MIN_OCR_CHARS = 20            # an OCR'd page with fewer characters than this is flagged as unread

# OCR quality warnings
OCR_LOW_CONFIDENCE = 80
OCR_FRAGMENT_MIN_LINES = 10
OCR_FRAGMENT_RATIO = 0.5      # share of lines with <= 2 words

# LLM
GEMINI_MODEL = os.environ.get("GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite")
MAX_PROMPT_CHARS = 300_000
SOLVER_CONTEXT_CHARS = 40_000
LLM_TIMEOUT_S = 120

# Hidden-reasoning level per task. Reasoning costs time; calculation-heavy tasks keep more.
_THINKING_VALUES = ("minimal", "low", "medium", "high")


def _thinking(name: str, default: str) -> str:
    value = os.environ.get(name, default).strip().lower()
    if value not in _THINKING_VALUES:
        raise ValueError(f"{name} must be one of {_THINKING_VALUES}, got {value!r}")
    return value


THINKING_GENERATORS = _thinking("THINKING_GENERATORS", "minimal")  # flashcards, summary, overview
THINKING_QUIZ = _thinking("THINKING_QUIZ", "low")                  # answer keys need some reasoning
THINKING_SOLVER = _thinking("THINKING_SOLVER", "medium")
THINKING_REVIEWER = _thinking("THINKING_REVIEWER", "low")          # the model-based verifier
REVIEWER_MODEL = os.environ.get("REVIEWER_MODEL", "")              # empty = same model as the generators
MAX_VERIFY_ROUNDS = 2                                              # verifier calls per request
