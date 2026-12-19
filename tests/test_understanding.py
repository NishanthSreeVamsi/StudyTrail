import pytest
from pydantic import BaseModel

from ingestion.document_parser import parse_document
from llm.provider import LLMError, LLMProvider
from schemas.models import ChapterOverview, ExtractionMethod, PageContent
from tutor.chapter_overview import describe_chapter

PAGE1 = """CHAPTER 3: Kinematics
3.1 Velocity and Speed
Velocity is the rate of change of displacement.
v = d / t
3.2 Acceleration
Acceleration is the rate of change of velocity.
a = (v - u) / t"""

PAGE2 = """Summary of the chapter follows.
Exercises
1. A car travels 100 m in 5 s. Find its average velocity.
2. A body accelerates from rest at 2 m/s^2 for 4 s.
Find the final velocity.
Problem 3: Derive v = u + at."""


@pytest.fixture
def pages():
    return [PageContent(page_number=n, text=t, method=ExtractionMethod.EMBEDDED)
            for n, t in [(1, PAGE1), (2, PAGE2)]]


def test_sections_with_pages(pages):
    doc = parse_document(pages)
    titles = [s.title for s in doc.sections]
    assert "3.1 Velocity and Speed" in titles and "3.2 Acceleration" in titles
    s32 = next(s for s in doc.sections if s.title.startswith("3.2"))
    assert s32.start_page == 1 and s32.end_page == 2
    assert s32.level == 2


def test_formulas(pages):
    doc = parse_document(pages)
    texts = [f.text for f in doc.formulas]
    assert "v = d / t" in texts
    assert all(f.page == 1 for f in doc.formulas if f.text.startswith(("v =", "a =")))


def test_exercises_multiline_and_labeled(pages):
    doc = parse_document(pages)
    assert [e.label for e in doc.exercises] == ["1", "2", "Problem 3"]
    assert doc.exercises[1].text.endswith("Find the final velocity.")
    assert all(e.page == 2 for e in doc.exercises)


def test_no_headings_gives_single_section():
    doc = parse_document([PageContent(page_number=1, text="just some prose text here that goes on.",
                                      method=ExtractionMethod.EMBEDDED)])
    assert len(doc.sections) == 1


def test_prompt_text_has_page_markers_and_truncates(pages):
    doc = parse_document(pages)
    assert "[Page 2]" in doc.as_prompt_text()
    assert "truncated" in doc.as_prompt_text(max_chars=len(PAGE1) + 5)


class FakeLLM(LLMProvider):
    def __init__(self):
        self.prompt = ""

    def generate_text(self, system, prompt):
        return ""

    def generate_structured(self, system, prompt, schema, thinking=None):
        self.prompt = prompt
        return ChapterOverview(title="Kinematics", description="d", main_topics=["Velocity"],
                               key_concepts=[])


def test_describe_chapter_sends_domain_and_pages(pages):
    llm = FakeLLM()
    out = describe_chapter(parse_document(pages), llm, "Physics", "Motion")
    assert out.title == "Kinematics"
    assert "Domain: Physics" in llm.prompt and "[Page 1]" in llm.prompt


def test_gemini_requires_key(monkeypatch):
    from llm.gemini_provider import GeminiProvider
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError) as e:
        GeminiProvider()
    assert e.value.kind == "auth"
