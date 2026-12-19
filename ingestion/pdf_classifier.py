"""Classify each page as digital, scanned or blank so OCR runs only where needed."""
import re

import pymupdf

import config
from ingestion.pdf_loader import EmptyPDFError
from schemas.models import (
    DocumentClassification,
    DocumentType,
    PageClassification,
    PageType,
)

_CID_RE = re.compile(r"\(cid:\d+\)")


def garbage_ratio(text: str) -> float:
    """Share of the text layer that is unusable: '(cid:123)' glyph ids and U+FFFD replacement
    characters, which broken font maps produce."""
    if not text:
        return 0.0
    bad = sum(len(m) for m in _CID_RE.findall(text)) + text.count("�")
    return bad / len(text)


def _image_coverage(page: pymupdf.Page) -> float:
    page_area = page.rect.width * page.rect.height
    if page_area <= 0:
        return 0.0
    covered = 0.0
    for info in page.get_image_info():
        rect = pymupdf.Rect(info["bbox"]) & page.rect
        if not rect.is_empty:
            covered += rect.width * rect.height
    return min(covered / page_area, 1.0)


def classify_page(page: pymupdf.Page) -> PageClassification:
    text = page.get_text().strip()
    text_chars = len(text)
    coverage = _image_coverage(page)
    garbled = garbage_ratio(text) > config.GARBAGE_TEXT_RATIO
    mostly_image = coverage >= config.SCANNED_IMAGE_COVERAGE

    if garbled:
        page_type = PageType.SCANNED          # text layer is unusable; read the page by OCR
    elif text_chars >= config.STAMP_TEXT_MAX_CHARS:
        page_type = PageType.DIGITAL
    elif mostly_image:
        # Little text over a page-sized image: a scan with a stamp/watermark, or an image page.
        page_type = PageType.SCANNED
    elif text_chars >= config.MIN_TEXT_CHARS:
        page_type = PageType.DIGITAL
    elif text_chars == 0 and coverage == 0:
        # Pages whose "text" is vector outlines have no text layer and no images.
        many_drawings = len(page.get_drawings()) >= config.VECTOR_MIN_DRAWINGS
        page_type = PageType.SCANNED if many_drawings else PageType.BLANK
    else:
        # Little text and little image (e.g. a short title page): the text we have is all there is.
        page_type = PageType.DIGITAL
    return PageClassification(
        page_number=page.number + 1,
        page_type=page_type,
        text_chars=text_chars,
        image_coverage=round(coverage, 3),
    )


def classify_document(doc: pymupdf.Document) -> DocumentClassification:
    pages: list[PageClassification] = []
    for page in doc:
        try:
            pages.append(classify_page(page))
        except Exception as exc:  # a damaged page must not abort the whole upload
            pages.append(PageClassification(
                page_number=page.number + 1, page_type=PageType.BLANK, text_chars=0,
                image_coverage=0.0, error=f"{type(exc).__name__}: {exc}"[:200]))
    kinds = {p.page_type for p in pages if p.page_type != PageType.BLANK}
    if not kinds:
        raise EmptyPDFError("The PDF has no readable content (all pages are blank or unreadable).")
    if kinds == {PageType.DIGITAL}:
        doc_type = DocumentType.DIGITAL
    elif kinds == {PageType.SCANNED}:
        doc_type = DocumentType.SCANNED
    else:
        doc_type = DocumentType.MIXED
    return DocumentClassification(document_type=doc_type, pages=pages)
