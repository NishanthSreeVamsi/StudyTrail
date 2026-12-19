"""Extract page-numbered text: embedded text for digital pages, OCR only for scanned ones."""
import pymupdf

import config
from ingestion.ocr_engine import check_tesseract, ocr_page, quality_warnings
from ingestion.pdf_classifier import classify_document
from ingestion.pdf_loader import NoReadableTextError
from schemas.models import (
    DocumentClassification,
    ExtractionMethod,
    PageContent,
    PageType,
)


def _failed(page_number: int, exc: Exception) -> PageContent:
    return PageContent(page_number=page_number, text="", method=ExtractionMethod.NONE,
                       warnings=[f"Page could not be read ({type(exc).__name__})"])


def extract_document(
    doc: pymupdf.Document, classification: DocumentClassification | None = None
) -> list[PageContent]:
    """One PageContent per page. A bad page becomes an empty page with a warning; it never
    aborts the document. Raises OCRUnavailableError up front if OCR is needed but missing, and
    NoReadableTextError if the whole document yields almost no text."""
    classification = classification or classify_document(doc)
    if classification.scanned_pages:
        check_tesseract()

    pages: list[PageContent] = []
    for info in classification.pages:
        n = info.page_number
        try:
            page = doc[n - 1]
            if info.page_type == PageType.DIGITAL:
                pages.append(PageContent(page_number=n, text=page.get_text().strip(),
                                         method=ExtractionMethod.EMBEDDED))
            elif info.page_type == PageType.SCANNED:
                text, conf = ocr_page(page)
                pages.append(PageContent(page_number=n, text=text, method=ExtractionMethod.OCR,
                                         ocr_confidence=conf, warnings=quality_warnings(text, conf)))
            else:
                warnings = [f"Page could not be inspected: {info.error}"] if info.error else []
                pages.append(PageContent(page_number=n, text="", method=ExtractionMethod.NONE,
                                         warnings=warnings))
        except Exception as exc:
            pages.append(_failed(n, exc))

    if sum(len(p.text.strip()) for p in pages) < config.MIN_DOCUMENT_CHARS:
        raise NoReadableTextError(
            "Almost no text could be read from this PDF (it may be handwritten, drawings only, "
            "or a poor scan). Try a clearer or typed copy.")
    return pages
