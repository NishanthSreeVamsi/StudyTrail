"""Checks on LLM output. Kept separate from generation so a verifier can reuse them later.

Two layers: `check_*` functions are pure and only REPORT findings; `apply_*` functions repair the
item in place and return the findings they acted on."""
import logging
import re
from collections import Counter
from dataclasses import dataclass

from schemas.models import MCQ, Flashcard, SourceLabel

log = logging.getLogger("ai_exam_tutor.grounding")


@dataclass(frozen=True)
class Finding:
    code: str        # stable machine-readable id, e.g. "invalid_page"
    message: str


class PageSet(set):
    """The pages the model was shown, plus `offset`: how far the book's own printed page numbers are from the PDF's
    (printed = pdf page + offset; 0 when the book prints none, or they cannot be read reliably)."""
    offset: int = 0


# A page number printed at the top or bottom of a page: alone, or beside an upper-case running title.
_ALONE = re.compile(r"^\d{1,4}$")
_BESIDE_TITLE = re.compile(r"^(?:(\d{1,4})\s+[A-Z][A-Z .&'-]{2,}|[A-Z][A-Z .&'-]{2,}\s+(\d{1,4}))$")
_MIN_VOTES = 3


def printed_offset(doc) -> int:
    """The constant gap between printed page numbers and PDF page numbers, if at least three pages agree on it.

    A textbook prints its own page numbers inside each page's text ("114" on PDF page 2), and a model may cite those
    instead of the [Page N] markers. Reading the numbers back lets grounding repair such a citation, not discard it."""
    votes: Counter = Counter()
    for page in doc.pages:
        lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        for ln in lines[:2] + lines[-2:]:
            beside = _BESIDE_TITLE.match(ln)
            if _ALONE.match(ln) or beside:
                number = int(ln) if _ALONE.match(ln) else int(beside.group(1) or beside.group(2))
                votes[number - page.page_number] += 1
                break
    if not votes:
        return 0
    offset, count = votes.most_common(1)[0]
    return offset if count >= _MIN_VOTES and offset != 0 else 0


# ---------------------------------------------------------------- pages / grounding
def _remap_printed(pages, valid_pages: set[int]) -> tuple[list[int], list[int]]:
    """Pages cited as printed numbers become PDF pages. Only a page that is NOT a valid PDF page is remapped, so a
    correct citation is never changed. Returns (pages, the ones that were remapped)."""
    offset = getattr(valid_pages, "offset", 0)
    out, remapped = [], []
    for p in pages:
        if p not in valid_pages and offset and (p - offset) in valid_pages:
            out.append(p - offset)
            remapped.append(p)
        else:
            out.append(p)
    return out, remapped


def check_pages(item, valid_pages: set[int]) -> list[Finding]:
    findings = []
    pages, remapped = _remap_printed(item.pages, valid_pages)
    if remapped:
        findings.append(Finding("printed_page_remapped", f"cited the book's printed page numbers {remapped}"))
    bad = sorted(set(pages) - valid_pages)
    if bad:
        findings.append(Finding("invalid_page", f"cites pages not shown to the model: {bad}"))
    if item.source == SourceLabel.FROM_PDF and not (set(pages) & valid_pages):
        findings.append(Finding("unsupported_from_pdf", "labelled from_pdf but cites no valid page"))
    return findings


def apply_grounding(item, valid_pages: set[int]) -> list[Finding]:
    """Drop page numbers outside `valid_pages` (the pages actually shown to the model). A 'from PDF'
    claim left with no valid page is downgraded to 'uncertain' instead of being shown as sourced.
    Printed page numbers the model cited by mistake are first mapped back to PDF pages when the book's numbering
    is known (see printed_offset)."""
    findings = check_pages(item, valid_pages)
    cited = list(item.pages)
    pages, _ = _remap_printed(item.pages, valid_pages)
    item.pages = sorted({p for p in pages if p in valid_pages})
    if item.source == SourceLabel.FROM_PDF and not item.pages:
        item.source = SourceLabel.UNCERTAIN
        # Recorded so a wrong guess about WHY citations fail can be checked against what the model actually cited.
        shown = sorted(valid_pages)
        log.warning("from_pdf item downgraded: cited %s, shown pages %s..%s, printed-page offset %s",
                    cited, shown[0] if shown else None, shown[-1] if shown else None,
                    getattr(valid_pages, "offset", 0))
    return findings


def apply_single_page(obj, valid_pages: set[int]) -> list[Finding]:
    """Same rule for objects with one optional `page` (key concepts, formulas)."""
    findings = []
    if obj.page is not None:
        (obj.page,), _ = _remap_printed([obj.page], valid_pages)
    if obj.page is not None and obj.page not in valid_pages:
        findings.append(Finding("invalid_page", f"cites page {obj.page}, which was not shown"))
        obj.page = None
    if getattr(obj, "source", None) == SourceLabel.FROM_PDF and obj.page is None:
        obj.source = SourceLabel.UNCERTAIN
    return findings


ground = apply_grounding  # backwards-compatible name


def valid_page_set(doc, max_chars: int | None = None) -> PageSet:
    """Pages the model was actually shown (respects the prompt budget), with the book's printed-page offset."""
    import config
    pages = PageSet(doc.prompt_pages(max_chars or config.MAX_PROMPT_CHARS))
    pages.offset = printed_offset(doc)
    return pages


# ---------------------------------------------------------------- flashcards
def _tokens(text: str) -> set[str]:
    # Latin, Devanagari and Telugu; vowel signs stay inside their word, the danda marks do not.
    return set(re.findall(r"[a-z0-9\u0900-\u0963\u0966-\u097f\u0c00-\u0c7f]+", text.lower()))


def similarity(a: str, b: str) -> float:
    """Jaccard overlap of word sets, 0..1."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def is_duplicate(a: str, b: str, threshold: float = 0.85) -> bool:
    return similarity(a, b) >= threshold


def dedupe_flashcards(cards: list[Flashcard]) -> list[Flashcard]:
    """Drop a card that is a near-copy of an earlier one: almost the same question, or a loosely
    similar question with the same answer (a paraphrase). Lexical only: it will not catch every
    paraphrase, and it keeps questions that differ by a key word ('worst' vs 'average' case)."""
    kept: list[Flashcard] = []
    for c in cards:
        dup = any(
            is_duplicate(c.question, k.question)
            or (similarity(c.answer, k.answer) >= 0.8 and similarity(c.question, k.question) >= 0.3)
            for k in kept)
        if not dup:
            kept.append(c)
    return kept


def dedupe_questions(questions: list[MCQ]) -> list[MCQ]:
    kept: list[MCQ] = []
    for q in questions:
        if not any(is_duplicate(q.question, k.question) for k in kept):
            kept.append(q)
    return kept


# ---------------------------------------------------------------- MCQs
# Options that stop making sense once options are shuffled.
_POSITIONAL_OPTION = re.compile(
    r"\b(all|none|both|neither)\b.{0,20}\b(above|these|the\s+(above|following))\b"
    r"|\b(a|b|c|d)\s+and\s+(a|b|c|d)\b|^\s*(option|choice)\s+[a-d]\b", re.I)
# Letter references in explanations, which are wrong after shuffling.
_LETTER_REF = re.compile(r"\b(option|choice|answer)\s*\(?[a-d]\)?\b|\(\s*[a-d]\s*\)", re.I)


def mcq_problems(q: MCQ) -> list[str]:
    """Empty list means the question is structurally valid."""
    problems = []
    if not q.question.strip():
        problems.append("empty question")
    if len(q.options) != 4:
        problems.append(f"{len(q.options)} options instead of 4")
    elif len({o.strip().lower() for o in q.options}) != 4 or any(not o.strip() for o in q.options):
        problems.append("duplicate or empty options")
    if any(_POSITIONAL_OPTION.search(o) for o in q.options):
        problems.append("option depends on other options (all/none/both of the above)")
    if not 0 <= q.correct_index < len(q.options):
        problems.append("correct_index out of range")
    if len(q.option_explanations) != len(q.options):
        problems.append("option_explanations do not match options")
    if not q.explanation.strip():
        problems.append("missing explanation")
    if any(_LETTER_REF.search(t) for t in [q.explanation, *q.option_explanations]):
        problems.append("explanation refers to options by letter")
    return problems
