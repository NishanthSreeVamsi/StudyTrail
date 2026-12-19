"""In-memory page retrieval: keyword overlap, no vector database."""
import math
import re

from ingestion.document_parser import ZONE_RE
from schemas.models import ParsedDocument

STOPWORDS = set(
    "a an the of in on at to for from by with and or is are was were be been it its this that these "
    "those as if then than find calculate compute what which how why when where who whom does do "
    "did will would can could should given assume show determine write explain".split()
)


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1}


def _zone_pages(doc: ParsedDocument) -> set[int]:
    """Pages inside exercise-list sections: they echo the question and teach nothing."""
    pages: set[int] = set()
    for s in doc.sections:
        if ZONE_RE.match(s.title):
            pages.update(range(s.start_page, s.end_page + 1))
    return pages


def rank_pages(doc: ParsedDocument, query: str, exclude: set[int] | None = None) -> list[tuple[float, int]]:
    """(score, page number), best first, for pages sharing terms with the query. Works on pages, so
    it also works when a scan has no detectable headings. Length-normalised so long pages don't
    win just by being long; section titles that match the query boost their pages."""
    q = tokens(query)
    title_hits: dict[int, int] = {}
    for s in doc.sections:
        hit = len(q & tokens(s.title))
        if hit:
            for p in range(s.start_page, s.end_page + 1):
                title_hits[p] = max(title_hits.get(p, 0), hit)
    scored = []
    for page in doc.pages:
        if exclude and page.page_number in exclude:
            continue
        toks = tokens(page.text)
        overlap = len(q & toks)
        if not overlap:
            continue
        score = overlap / math.sqrt(max(len(toks), 1)) + 0.5 * title_hits.get(page.page_number, 0)
        scored.append((score, page.page_number))
    return sorted(scored, reverse=True)


def retrieve_context(doc: ParsedDocument, query: str, exercise_page: int | None = None,
                     max_chars: int = 40_000, top_pages: int = 8) -> tuple[str, list[int]]:
    """Return ([Page N]-marked context text, pages included).

    Small documents are included whole. Otherwise: the exercise's own page, then the best-matching
    pages, until the character budget is used. Pages with extraction warnings keep their warning
    markers in both paths."""
    total = sum(len(p.text) for p in doc.pages)
    if total <= max_chars:
        shown = doc.prompt_pages(max_chars)
        return doc.as_prompt_text(max_chars), shown

    order: list[int] = [exercise_page] if exercise_page is not None else []
    exclude = _zone_pages(doc) - set(order)
    order.extend(n for _, n in rank_pages(doc, query, exclude)[:top_pages])

    by_number = {p.page_number: p for p in doc.pages}
    chosen, used = [], 0
    for n in order:
        if n in chosen or n not in by_number:
            continue
        size = len(doc.render_page(by_number[n]))
        if used + size > max_chars:
            continue          # a big page must not block smaller relevant ones after it
        chosen.append(n)
        used += size
    chosen.sort()
    return "\n".join(doc.render_page(by_number[n]) for n in chosen), chosen


def exercises_on_page(doc: ParsedDocument, page: int):
    return [e for e in doc.exercises if e.page == page]
