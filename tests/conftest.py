"""Generate small PDFs on the fly so tests need no fixture files."""
import pymupdf
import pytest

@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch):
    """The agent's one retry waits RETRY_DELAY_S between attempts; tests do not need to wait."""
    from agents import runtime
    monkeypatch.setattr(runtime, "RETRY_DELAY_S", 0.0)


PARAGRAPH = (
    "Photosynthesis converts light energy into chemical energy stored in glucose. "
    "It occurs in the chloroplasts of plant cells and requires water and carbon dioxide."
)


def _digital_page(doc, text=PARAGRAPH):
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 523, 400), text, fontsize=12)
    return page


def _scanned_page(doc, text=PARAGRAPH):
    """Render a text page to an image and place it as the only content (no text layer)."""
    tmp = pymupdf.open()
    _digital_page(tmp, text)
    png = tmp.load_page(0).get_pixmap(dpi=200).tobytes("png")
    page = doc.new_page()
    page.insert_image(page.rect, stream=png)
    return page


def _to_bytes(doc, **kwargs):
    return doc.tobytes(**kwargs)


@pytest.fixture
def digital_pdf():
    doc = pymupdf.open()
    _digital_page(doc)
    _digital_page(doc)
    return _to_bytes(doc)


@pytest.fixture
def scanned_pdf():
    doc = pymupdf.open()
    _scanned_page(doc)
    _scanned_page(doc)
    return _to_bytes(doc)


@pytest.fixture
def mixed_pdf():
    doc = pymupdf.open()
    _digital_page(doc)
    _scanned_page(doc)
    return _to_bytes(doc)


@pytest.fixture
def blank_pdf():
    doc = pymupdf.open()
    doc.new_page()
    return _to_bytes(doc)


@pytest.fixture
def encrypted_pdf():
    doc = pymupdf.open()
    _digital_page(doc)
    return _to_bytes(
        doc, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner"
    )
