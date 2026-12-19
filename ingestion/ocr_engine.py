"""Tesseract OCR for scanned pages."""
import functools

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import Output

import config
from ingestion.pdf_loader import OCRUnavailableError

pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD


def check_tesseract() -> None:
    """Raise OCRUnavailableError (a user-safe message) if Tesseract cannot run."""
    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        raise OCRUnavailableError(
            "This PDF has scanned pages, but Tesseract OCR was not found. Install it "
            "(see README) or set TESSERACT_CMD."
        ) from exc


def quality_warnings(text: str, confidence: float | None) -> list[str]:
    """Flag OCR output that is probably unreliable even if Tesseract is 'confident'."""
    warnings = []
    if len(text.strip()) < config.MIN_OCR_CHARS:
        warnings.append("Almost no text was recognised (handwriting, drawing or blank scan?)")
        return warnings
    if confidence is not None and confidence < config.OCR_LOW_CONFIDENCE:
        warnings.append(f"Low OCR confidence ({confidence:.0f}%)")
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) >= config.OCR_FRAGMENT_MIN_LINES:
        short = sum(1 for l in lines if len(l.split()) <= 2) / len(lines)
        if short > config.OCR_FRAGMENT_RATIO:
            warnings.append("Text looks fragmented (diagram, table or figure?); order and "
                            "completeness may be unreliable")
    return warnings


@functools.lru_cache(maxsize=1)
def _ocr_language() -> str:
    """OCR_LANGUAGE plus Telugu and Hindi when their Tesseract data is installed (English-only otherwise)."""
    langs = config.OCR_LANGUAGE.split("+")
    try:
        installed = set(pytesseract.get_languages())
    except Exception:
        return config.OCR_LANGUAGE
    langs += [l for l in ("tel", "hin") if l in installed and l not in langs]
    return "+".join(langs)


def ocr_page(page: pymupdf.Page) -> tuple[str, float | None]:
    """Render the page and OCR it. Returns (text, mean word confidence 0-100 or None)."""
    pix = page.get_pixmap(dpi=config.OCR_DPI, colorspace=pymupdf.csGRAY)
    image = Image.frombytes("L", (pix.width, pix.height), pix.samples)  # no PNG round trip
    data = pytesseract.image_to_data(
        image, lang=_ocr_language(), output_type=Output.DICT, timeout=config.OCR_TIMEOUT_S)

    # Rebuild text line by line from word boxes, collecting confidences as we go.
    lines: dict[tuple[int, int, int], list[str]] = {}
    confs: list[float] = []
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        conf = float(data["conf"][i])
        if conf >= 0:
            confs.append(conf)
    text = "\n".join(" ".join(words) for words in lines.values())
    return text, (sum(confs) / len(confs) if confs else None)
