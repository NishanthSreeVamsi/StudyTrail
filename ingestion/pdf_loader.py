"""Open a PDF safely and turn common failures into clear, typed errors."""
from pathlib import Path

import pymupdf

import config
from errors import TutorError


class PDFError(TutorError):
    """Base class; the message is safe to show to the user."""


class EmptyPDFError(PDFError):
    pass


class CorruptedPDFError(PDFError):
    pass


class PasswordProtectedError(PDFError):
    pass


class UnsupportedPDFError(PDFError):
    pass


class NoReadableTextError(PDFError):
    """The file opened, but no usable text could be extracted (e.g. handwriting or blank scans)."""


class OCRUnavailableError(PDFError):
    """Scanned pages need OCR but Tesseract is missing or misconfigured."""


def load_pdf(source: bytes | str | Path) -> pymupdf.Document:
    """Return an open PyMuPDF document, or raise a PDFError subclass."""
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    if not data:
        raise EmptyPDFError("The uploaded file is empty.")
    if b"%PDF" not in data[:1024]:
        raise UnsupportedPDFError("This file is not a PDF.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise CorruptedPDFError("The PDF is corrupted and cannot be opened.") from exc
    if doc.needs_pass:
        doc.close()
        raise PasswordProtectedError("The PDF is password-protected. Please upload an unlocked copy.")
    if doc.page_count == 0:
        doc.close()
        raise EmptyPDFError("The PDF contains no pages.")
    if doc.page_count > config.MAX_PAGES:
        count = doc.page_count
        doc.close()
        raise UnsupportedPDFError(
            f"This PDF has {count} pages; the limit is {config.MAX_PAGES}. "
            "Upload a single chapter (split the book first).")
    return doc
