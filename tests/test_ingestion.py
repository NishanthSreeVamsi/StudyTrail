import pytest

from ingestion.pdf_classifier import classify_document
from ingestion.pdf_loader import (
    CorruptedPDFError,
    EmptyPDFError,
    PasswordProtectedError,
    UnsupportedPDFError,
    load_pdf,
)
from schemas.models import DocumentType, PageType


def test_digital(digital_pdf):
    result = classify_document(load_pdf(digital_pdf))
    assert result.document_type == DocumentType.DIGITAL
    assert [p.page_number for p in result.pages] == [1, 2]
    assert result.scanned_pages == []


def test_scanned(scanned_pdf):
    result = classify_document(load_pdf(scanned_pdf))
    assert result.document_type == DocumentType.SCANNED
    assert result.scanned_pages == [1, 2]


def test_mixed(mixed_pdf):
    result = classify_document(load_pdf(mixed_pdf))
    assert result.document_type == DocumentType.MIXED
    assert [p.page_type for p in result.pages] == [PageType.DIGITAL, PageType.SCANNED]
    assert result.scanned_pages == [2]


def test_blank_pdf_rejected(blank_pdf):
    with pytest.raises(EmptyPDFError):
        classify_document(load_pdf(blank_pdf))


def test_empty_bytes():
    with pytest.raises(EmptyPDFError):
        load_pdf(b"")


def test_not_a_pdf():
    with pytest.raises(UnsupportedPDFError):
        load_pdf(b"hello world, definitely not a pdf")


def test_corrupted():
    with pytest.raises(CorruptedPDFError):
        load_pdf(b"%PDF-1.7\n this is garbage \x00\x01\x02 no objects")


def test_password_protected(encrypted_pdf):
    with pytest.raises(PasswordProtectedError):
        load_pdf(encrypted_pdf)
