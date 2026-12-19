"""Regression tests for failure modes found in code review."""
import shutil

import pymupdf
import pytest

import config
from ingestion import ocr_engine, text_extractor
from ingestion.document_parser import parse_document
from ingestion.pdf_classifier import classify_document, garbage_ratio
from ingestion.pdf_loader import (
    NoReadableTextError, OCRUnavailableError, UnsupportedPDFError, load_pdf,
)
from ingestion.text_extractor import extract_document
from schemas.models import ExtractionMethod, PageContent, PageType

needs_tesseract = pytest.mark.skipif(
    not shutil.which("tesseract") and not __import__("os").path.exists(config.TESSERACT_CMD),
    reason="Tesseract not installed")

BODY = "Photosynthesis converts light energy into chemical energy stored in glucose. " * 3


def _scan_with_stamp(stamp="Downloaded from example-library.com on 2026-01-01 by user 12345"):
    tmp = pymupdf.open()
    p = tmp.new_page()
    p.insert_textbox(pymupdf.Rect(72, 72, 523, 700), BODY, fontsize=12)
    png = p.get_pixmap(dpi=150).tobytes("png")
    d = pymupdf.open()
    page = d.new_page()
    page.insert_image(page.rect, stream=png)
    page.insert_text((72, 20), stamp, fontsize=8)   # invisible-to-OCR-need text layer: just a stamp
    return d


# ---- classifier ----
def test_scan_with_text_stamp_is_still_scanned():
    d = _scan_with_stamp()
    page = d[0]
    assert 50 <= len(page.get_text().strip()) < config.STAMP_TEXT_MAX_CHARS
    assert classify_document(d).pages[0].page_type == PageType.SCANNED


def test_vector_only_page_is_not_dropped_as_blank():
    d = pymupdf.open()
    page = d.new_page()
    for i in range(30):                      # e.g. text converted to outlines
        page.draw_rect(pymupdf.Rect(50 + i * 10, 100, 55 + i * 10, 140), fill=(0, 0, 0))
    d.new_page().insert_text((72, 72), BODY[:120], fontsize=11)
    assert classify_document(d).pages[0].page_type == PageType.SCANNED


def test_page_with_only_a_border_is_blank():
    d = pymupdf.open()
    d.new_page().draw_rect(pymupdf.Rect(30, 30, 560, 800))
    d.new_page().insert_text((72, 72), BODY[:120], fontsize=11)
    assert classify_document(d).pages[0].page_type == PageType.BLANK


def test_garbage_ratio():
    assert garbage_ratio("normal text") == 0
    assert garbage_ratio("(cid:12)(cid:45)(cid:7)(cid:88) a") > config.GARBAGE_TEXT_RATIO
    assert garbage_ratio("\ufffd" * 10 + "abc") > config.GARBAGE_TEXT_RATIO


# ---- extraction failure paths ----
def test_missing_tesseract_gives_clear_error(scanned_pdf, monkeypatch):
    monkeypatch.setattr(ocr_engine.pytesseract.pytesseract, "tesseract_cmd", r"C:\nope\tesseract.exe")
    with pytest.raises(OCRUnavailableError):
        extract_document(load_pdf(scanned_pdf))


def test_one_bad_page_does_not_abort_document(mixed_pdf, monkeypatch):
    monkeypatch.setattr(text_extractor, "check_tesseract", lambda: None)
    monkeypatch.setattr(text_extractor, "ocr_page", lambda page: (_ for _ in ()).throw(RuntimeError("boom")))
    # page 1 digital has ~170 chars; lower the floor so the document still counts as readable
    monkeypatch.setattr(config, "MIN_DOCUMENT_CHARS", 50)
    pages = extract_document(load_pdf(mixed_pdf))
    assert pages[0].method == ExtractionMethod.EMBEDDED
    assert pages[1].method == ExtractionMethod.NONE and "could not be read" in pages[1].warnings[0]


@needs_tesseract
def test_blank_scan_reports_no_readable_text():
    d = pymupdf.open()
    white = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 600, 800), False)
    white.clear_with(255)
    page = d.new_page()
    page.insert_image(page.rect, stream=white.tobytes("png"))
    with pytest.raises(NoReadableTextError):
        extract_document(load_pdf(d.tobytes()))


def test_page_limit(digital_pdf, monkeypatch):
    monkeypatch.setattr(config, "MAX_PAGES", 1)
    with pytest.raises(UnsupportedPDFError):
        load_pdf(digital_pdf)


# ---- parser ----
def _parse(*page_texts):
    return parse_document([PageContent(page_number=i + 1, text=t, method=ExtractionMethod.EMBEDDED)
                           for i, t in enumerate(page_texts)])


def test_section_ends_on_its_last_page_not_the_next_headings_page():
    doc = _parse("2.1 Alpha\nText about alpha.", "2.2 Beta\nText about beta.")
    alpha = next(s for s in doc.sections if s.title.startswith("2.1"))
    assert (alpha.start_page, alpha.end_page) == (1, 1)


def test_prose_is_not_a_chapter_heading():
    doc = _parse("Chapter 3 discusses the main ideas of motion in detail here.\nPart 2 of the process is slow.")
    assert [s.title for s in doc.sections] == ["Beginning of document"]


def test_code_keywords_are_not_headings():
    doc = _parse("Some intro text.\nBEGIN\nSELECT 1\nCOMMIT\nWARNING\nmore text")
    assert [s.title for s in doc.sections] == ["Beginning of document"]


def test_real_headings_with_colons_and_abbreviations():
    doc = _parse("2.1 Introduction: Basics\ntext\n3.2 The U.S. Economy\ntext")
    assert [s.title for s in doc.sections] == ["2.1 Introduction: Basics", "3.2 The U.S. Economy"]


def test_running_header_is_not_a_heading():
    doc = _parse(*[f"DATABASE FUNDAMENTALS\nbody text of page {i}" for i in range(4)])
    assert [s.title for s in doc.sections] == ["Beginning of document"]


def test_zone_requires_exact_heading_and_numbered_steps_are_not_exercises():
    doc = _parse("Problems with this approach\n1. First do this step.\n2. Then do that step.")
    assert doc.exercises == []
    # A dotless "2 Find ..." inside an exercise list must not be taken as a section heading
    # (which would end the zone); it continues the previous item instead.
    doc2 = _parse("Exercises\n1. Calculate the speed of the car.\n2 Find the time taken.\n3. Now this one.")
    assert [e.label for e in doc2.exercises] == ["1", "3"]
    assert "Find the time taken" in doc2.exercises[0].text


def test_code_is_not_a_formula():
    doc = _parse("SET @x = 5;\nWHERE a = b\nv = d / t")
    assert [f.text for f in doc.formulas] == ["v = d / t"]
