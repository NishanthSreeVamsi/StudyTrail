from ingestion.pdf_loader import load_pdf
from schemas.models import PageContent
from ingestion.text_extractor import extract_document
from schemas.models import ExtractionMethod


def test_digital_uses_embedded_text(digital_pdf):
    pages = extract_document(load_pdf(digital_pdf))
    assert all(p.method == ExtractionMethod.EMBEDDED for p in pages)
    assert "Photosynthesis" in pages[0].text


def test_scanned_uses_ocr(scanned_pdf):
    pages = extract_document(load_pdf(scanned_pdf))
    assert all(p.method == ExtractionMethod.OCR for p in pages)
    assert "chloroplasts" in pages[0].text
    assert pages[0].ocr_confidence and pages[0].ocr_confidence > 80


def test_quality_warnings():
    from ingestion.ocr_engine import quality_warnings
    prose = "\n".join(["This is a normal line of running prose text here."] * 20)
    diagram = "\n".join(["PK", "CustomerId", "FirstName", "LastName", "PK FK1", "City", "State",
                         "Zip", "Phone", "Email", "Notes", "Status"] * 2)
    assert quality_warnings(prose, 95) == []
    assert len(quality_warnings(diagram, 89)) == 1 and "fragmented" in quality_warnings(diagram, 89)[0]
    assert "Low OCR confidence" in quality_warnings(prose, 50)[0]
    assert quality_warnings("Short but real text here.\nCity", 90) == []  # too few lines to judge
    assert "Almost no text" in quality_warnings("", None)[0]


def test_prompt_text_includes_warning():
    from schemas.models import ParsedDocument
    p = PageContent(page_number=3, text="x", method=ExtractionMethod.OCR, warnings=["Text looks fragmented"])
    doc = ParsedDocument(pages=[p], sections=[], formulas=[], exercises=[])
    assert "[Page 3] (extraction warning: Text looks fragmented)" in doc.as_prompt_text()


def test_mixed_uses_both_and_keeps_page_numbers(mixed_pdf):
    pages = extract_document(load_pdf(mixed_pdf))
    assert [(p.page_number, p.method) for p in pages] == [
        (1, ExtractionMethod.EMBEDDED),
        (2, ExtractionMethod.OCR),
    ]
    assert "glucose" in pages[1].text
