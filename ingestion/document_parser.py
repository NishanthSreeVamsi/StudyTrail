"""Heuristic, text-only structure detection: sections, formulas and exercises, all page-aware.

Works on extracted text (embedded or OCR), so it is deliberately conservative: it is a
best-effort map of the chapter that the LLM stages refine, not a source of truth.
"""
import re
from collections import Counter

from schemas.models import Exercise, Formula, PageContent, ParsedDocument, Section

# "Chapter 3", "Chapter 3: Motion", "Chapter 3 Motion". A lowercase continuation ("Chapter 3
# discusses...", "Part 2 of the process") is prose, not a heading.
CHAPTER_RE = re.compile(
    r"^(?:chapter|unit|part)\s+(?:\d+|[IVXLC]+)(?:\s*[:.\-–]\s*\S.{0,70}|\s+(?-i:[A-Z]).{0,70})?$", re.I)
# "2.1 Title" or "2 Title" - no period after the number, so "1. Define x" is not a heading.
NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^?!;]{2,70})$")
# Exercise-list headings must be (nearly) the whole line, so "Problems with this approach" is not one.
ZONE_RE = re.compile(
    r"^(end[- ]of[- ]chapter\s+)?(exercises?|problems?|problem set|review questions|"
    r"practice (problems|questions)|chapter exercises|questions)\s*:?$", re.I)
LABELED_RE = re.compile(r"^(exercise|problem|question|q)\s*\.?\s*(\d+(?:\.\d+)*)\s*[.:)\-]?\s*(.*)$", re.I)
ITEM_RE = re.compile(r"^(\d+(?:\.\d+)*|\([a-z0-9]+\))[.)]\s+(.+)$")
MATH_CHARS = set("∑∫√≈≤≥≠±×÷∂∆∞π→⇒∝")
CODE_START_RE = re.compile(
    r"^(set|where|select|from|and|or|declare|insert|update|delete|if|else|while|return|for|def|"
    r"int|var|let|const|print|begin|end)\b", re.I)
# ALL-CAPS words that are code/notice keywords, not headings.
NOT_HEADINGS = {"BEGIN", "END", "COMMIT", "ROLLBACK", "SELECT", "FROM", "WHERE", "GO", "NOTE",
                "WARNING", "TIP", "CAUTION", "IMPORTANT", "NULL", "TRUE", "FALSE", "TABLE", "INDEX"}


def _is_caps_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    if not (3 <= len(line) <= 60 and len(letters) >= 5 and line.upper() == line):
        return False
    if any(c.isdigit() for c in line) or any(c in "=+;()@" for c in line):
        return False
    return line not in NOT_HEADINGS


def _heading(line: str, running_headers: set[str], in_zone: bool) -> tuple[str, int] | None:
    if line in running_headers:
        return None
    if CHAPTER_RE.match(line) and not line.endswith("."):
        return line, 1
    m = NUMBERED_RE.match(line)
    if m and not line.endswith((".", ":")):
        depth = m.group(1).count(".")
        # Inside an exercise list, "1 Calculate the speed" is an item; only "2.3 Title" is a heading.
        if depth > 0 or not in_zone:
            return line, depth + 1
    if _is_caps_heading(line):
        return line, 1
    return None


def _looks_like_formula(line: str) -> bool:
    if not (3 <= len(line) <= 120):
        return False
    if line.endswith((";", "{", "}")) or "@" in line or CODE_START_RE.match(line):
        return False  # code, not maths
    if not ("=" in line or any(c in MATH_CHARS for c in line)):
        return False
    prose_words = re.findall(r"[A-Za-z]{4,}", line)
    return (len(prose_words) <= 5 and not line.endswith(".")) or len(prose_words) <= 2


def _running_headers(lines: list[tuple[int, str]]) -> set[str]:
    """Short lines repeated on 3+ pages are page headers/footers, not section headings."""
    pages_by_line: dict[str, set[int]] = {}
    for page, line in lines:
        if len(line) < 80:
            pages_by_line.setdefault(line, set()).add(page)
    return {l for l, ps in pages_by_line.items() if len(ps) >= 3}


def parse_document(pages: list[PageContent]) -> ParsedDocument:
    lines: list[tuple[int, str]] = []
    for p in pages:
        for raw in p.text.splitlines():
            if raw.strip():
                lines.append((p.page_number, raw.strip()))
    repeated = _running_headers(lines)

    sections: list[Section] = []
    formulas: list[Formula] = []
    exercises: list[Exercise] = []

    cur_title, cur_level, cur_start = "Beginning of document", 1, lines[0][0] if lines else 1
    cur_lines: list[str] = []
    prev_page = cur_start        # page of the last line seen: where the open section currently ends
    in_zone = False
    cur_ex: Exercise | None = None

    def close_section():
        text = "\n".join(cur_lines).strip()
        if text or sections:
            sections.append(Section(title=cur_title, level=cur_level,
                                    start_page=cur_start, end_page=max(prev_page, cur_start), text=text))

    for page, line in lines:
        head = _heading(line, repeated, in_zone)

        if ZONE_RE.match(line):
            in_zone = True
            cur_ex = None
            head = (line, 1)  # "Exercises" starts its own section
        elif head and not LABELED_RE.match(line):
            in_zone = False
            cur_ex = None

        if head:
            close_section()
            cur_title, cur_level = head
            cur_start, cur_lines = page, []
            prev_page = page
            continue
        prev_page = page
        cur_lines.append(line)

        labeled = LABELED_RE.match(line)
        item = ITEM_RE.match(line) if in_zone else None
        if labeled:
            cur_ex = Exercise(label=f"{labeled.group(1).title()} {labeled.group(2)}",
                              text=labeled.group(3).strip(), page=page)
            exercises.append(cur_ex)
        elif item:
            cur_ex = Exercise(label=item.group(1), text=item.group(2).strip(), page=page)
            exercises.append(cur_ex)
        elif cur_ex is not None and not _looks_like_formula(line):
            cur_ex.text = f"{cur_ex.text} {line}".strip()
        elif cur_ex is not None:
            cur_ex.text = f"{cur_ex.text}\n{line}".strip()

        if _looks_like_formula(line) and not labeled:
            formulas.append(Formula(text=line, page=page))

    close_section()
    return ParsedDocument(pages=pages, sections=sections, formulas=formulas, exercises=exercises)
