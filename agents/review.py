"""Deterministic quality review of a generated artifact. No model call: it checks facts we can count.

This is the feedback signal for the generate -> review -> revise loop. The specialist reads the verdict and decides
whether one targeted regeneration is worth it."""
import re
import unicodedata

from schemas.models import ParsedDocument, SourceLabel

MIN_KEPT_RATIO = 0.8          # fewer than this share of the requested items surviving validation is a problem
MAX_OUTSIDE_SHARE = 0.3       # more than this share of items from outside the chapter is a problem
MAX_LISTED = 5


def clean_line(text, limit: int = 120) -> str:
    """Text taken from the PDF (a heading) made safe to show to a model: one line, no control characters, no angle
    brackets or backticks, capped. It is still DATA; callers that put it in a prompt must also fence it."""
    text = "".join(" " if unicodedata.category(ch)[0] == "C" else ch for ch in str(text or ""))
    return " ".join(re.sub(r"[<>`]", " ", text).split())[:limit]


def _items(obj):
    """(kind-specific list of items that carry .pages and .source) for flashcards, quiz and summary."""
    if isinstance(obj, list):
        return obj
    return getattr(obj, "sections", [])


def review(obj, doc: ParsedDocument, requested: int | None = None) -> dict:
    items = _items(obj)
    cited = sorted({p for it in items for p in getattr(it, "pages", [])})
    issues: list[str] = []
    if not items:
        return {"ok": False, "items": 0, "issues": ["nothing was produced"], "uncovered_sections": [],
                "pages_cited": [], "revision_can_help": True}
    if requested and len(items) < MIN_KEPT_RATIO * requested:
        issues.append(f"only {len(items)} of {requested} requested items passed validation")
    outside = [it for it in items if getattr(it, "source", SourceLabel.FROM_PDF) != SourceLabel.FROM_PDF]
    if len(outside) > MAX_OUTSIDE_SHARE * len(items):
        issues.append(f"{len(outside)} of {len(items)} items are not directly from the chapter")
    uncovered = [clean_line(s.title) for s in doc.sections
                 if s.level <= 2 and not any(s.start_page <= p <= s.end_page for p in cited)]
    # Coverage only means something when the document has several sections and the artifact has at least one item per
    # section (found live: 8 cards on a 20-page chapter whose parser found 9 sections, 4 of them fragments, were
    # flagged and regenerated at the cost of a full extra call, although 8 items cannot span 9 sections).
    if len(doc.sections) >= 3 and len(items) >= max(5, len(doc.sections)) and len(uncovered) > len(doc.sections) / 2:
        issues.append(f"{len(uncovered)} of {len(doc.sections)} sections are not covered")
    if hasattr(obj, "key_formulas") and doc.formulas and not obj.key_formulas:
        issues.append("the chapter has formulas but the summary lists none")
    # No item cites any valid page: the problem is the citations themselves (found live: a book's printed page
    # numbers), so another generation would fail the same way and only cost another full call.
    revision_can_help = bool(cited)
    if not cited:
        issues.insert(0, "no item cites a valid page, so regenerating will not fix this")
    return {"ok": not issues, "items": len(items), "pages_cited": cited, "issues": issues,
            "uncovered_sections": uncovered[:MAX_LISTED], "revision_can_help": revision_can_help}
