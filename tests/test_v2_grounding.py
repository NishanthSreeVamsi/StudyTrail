"""2.0 work found by the first live test on a real textbook chapter: printed page numbers cited instead of PDF pages,
and a revision that could not help. Offline tests with fakes."""
import logging

import pytest

from agents.context import TutorContext
from agents.orchestrator import SYSTEM_PROMPT, build_agent, run_request
from agents.review import review
from agents.tools import build_tools
from ingestion.document_parser import parse_document
from schemas.models import (
    CardType, ExtractionMethod, Flashcard, FlashcardSet, PageContent, ReviewFinding, ReviewOutput, SourceLabel,
)
from tests.fakes import FakeLLM, ScriptedChatModel, call, say
from tutor import orchestrator as plain
from utils.validation import PageSet, apply_grounding, apply_single_page, printed_offset, valid_page_set

BODY = "Trigonometry studies the relationships between the sides and angles of a right triangle. " * 3


def book(first_printed=113, n=6, numbered=True):
    """A textbook chapter whose pages print their own number: alone on even pages, beside the running title on odd."""
    pages = []
    for i in range(1, n + 1):
        printed = first_printed + i - 1
        if not numbered:
            text = f"1.{i} Section\n{BODY}"
        elif i % 2 == 0:
            text = f"{printed}\nMATHEMATICS\n{BODY}"
        else:
            text = f"1.{i} Section\n{BODY}\nINTRODUCTION TO TRIGONOMETRY {printed}"
        pages.append(PageContent(page_number=i, text=text, method=ExtractionMethod.EMBEDDED))
    return parse_document(pages)


_n = iter(range(1, 10_000))


def card(pages, source=SourceLabel.FROM_PDF):
    """Every card has its own question, so the generators' duplicate removal keeps them all."""
    n = next(_n)
    return Flashcard(question=f"alpha{n} beta{n} gamma{n}?", answer=f"delta{n} epsilon{n}",
                     card_type=CardType.FACT, pages=list(pages), source=source)


# ---------------------------------------------------------------- reading the book's numbering
def test_the_printed_page_offset_is_read_from_the_pages():
    assert printed_offset(book(first_printed=113)) == 112          # PDF page 2 prints 114


def test_no_offset_without_numbers_or_with_too_few_agreeing_pages():
    assert printed_offset(book(numbered=False)) == 0
    assert printed_offset(book(n=2)) == 0                          # two pages are not enough evidence
    assert printed_offset(book(first_printed=1)) == 0              # printed = pdf page: nothing to translate


def test_valid_page_set_carries_the_offset_and_still_behaves_as_a_set():
    pages = valid_page_set(book())
    assert isinstance(pages, PageSet) and pages == {1, 2, 3, 4, 5, 6} and pages.offset == 112


# ---------------------------------------------------------------- repairing citations
def test_printed_page_numbers_are_mapped_back_to_pdf_pages():
    c = card([114, 116])
    findings = apply_grounding(c, valid_page_set(book()))
    assert c.pages == [2, 4] and c.source == SourceLabel.FROM_PDF
    assert [f.code for f in findings] == ["printed_page_remapped"]


def test_a_correct_citation_is_never_changed():
    c = card([2, 3])
    apply_grounding(c, valid_page_set(book()))
    assert c.pages == [2, 3] and c.source == SourceLabel.FROM_PDF


def test_a_page_that_is_neither_valid_nor_printed_is_still_dropped_and_downgraded():
    c = card([500])
    apply_grounding(c, valid_page_set(book()))
    assert c.pages == [] and c.source == SourceLabel.UNCERTAIN


def test_single_page_objects_are_mapped_too():
    class Concept:
        page = 115
        source = SourceLabel.FROM_PDF
    c = Concept()
    apply_single_page(c, valid_page_set(book()))
    assert c.page == 3 and c.source == SourceLabel.FROM_PDF


def test_the_live_failure_end_to_end_cards_citing_printed_pages_stay_from_pdf():
    # What happened on the 20-page trigonometry chapter: every card cited printed numbers, was relabelled
    # Uncertain, and the review then failed with no cited pages.
    doc = book()
    cards = FlashcardSet(cards=[card([113 + i]) for i in range(1, 6)])
    result = plain.run("flashcards", doc, FakeLLM(cards), "Maths", count=5)
    assert all(c.source == SourceLabel.FROM_PDF and c.pages for c in result.cards)
    assert review(result.cards, doc, requested=5)["pages_cited"]


def test_a_downgrade_logs_what_the_model_cited(caplog):
    with caplog.at_level(logging.WARNING, logger="ai_exam_tutor.grounding"):
        apply_grounding(card([500, 501]), valid_page_set(book(numbered=False)))
    assert "cited [500, 501]" in caplog.text and "shown pages 1..6" in caplog.text


# ---------------------------------------------------------------- the review guard
def test_review_says_a_revision_cannot_help_when_no_item_cites_a_page():
    doc = book()
    verdict = review([card([], SourceLabel.UNCERTAIN) for _ in range(5)], doc, requested=5)
    assert verdict["ok"] is False and verdict["revision_can_help"] is False
    assert "regenerating will not fix this" in verdict["issues"][0]


def test_review_allows_a_revision_when_the_problem_is_coverage():
    verdict = review([card([1]) for _ in range(6)], book(), requested=6)
    assert verdict["revision_can_help"] is True and verdict["pages_cited"] == [1]


def test_the_agent_is_told_not_to_regenerate_when_a_revision_cannot_help():
    assert "revision_can_help=false" in SYSTEM_PROMPT and "do NOT regenerate" in SYSTEM_PROMPT


# ---------------------------------------------------------------- verify -> one bounded revision
def test_the_verifier_hint_drives_one_revision_that_replaces_the_draft():
    doc = book()
    first = FlashcardSet(cards=[card([1 + i % 6]) for i in range(5)])
    reviewer = FakeLLM(ReviewOutput(
        item_results=[{"item_id": f"F{i}", "status": "ok"} for i in range(2, 6)],
        findings=[ReviewFinding(item_id="F1", type="unsupported", page=1, fix_hint="x")]))
    ctx = TutorContext(doc=doc, domain="Maths", provider_factory=lambda: FakeLLM(first),
                       reviewer_factory=lambda: reviewer)
    hint = "avoid problems of type: unsupported"
    script = [call("generate_flashcards", "c1", count=5),
              call("verify_artifact", "c2", artifact_id="flashcards-1"),
              call("generate_flashcards", "c3", count=5, focus=hint, replaces="flashcards-1"),
              say("Revised once: flashcards-2.")]
    run = run_request(build_agent(ctx, chat_model=ScriptedChatModel(script=script, seen=[])), "make and verify", ctx)
    verify_result = next(s for s in run.trace if s.kind == "tool_result" and s.name == "verify_artifact")
    assert '"verdict": "revise"' in verify_result.detail
    assert list(run.artifacts) == ["flashcards-2"] and ctx.meta["flashcards-2"]["focus"] == hint
    assert reviewer.calls == 1 and run.stopped_reason == "completed"       # verified once, revised once


def test_the_code_built_hint_is_exactly_what_the_agent_passes_on():
    doc = book()
    reviewer = FakeLLM(ReviewOutput(item_results=[{"item_id": "F1", "status": "flagged"}],
                                    findings=[ReviewFinding(item_id="F1", type="unsupported", page=1, fix_hint="x")]))
    ctx = TutorContext(doc=doc, domain="Maths", provider_factory=lambda: FakeLLM(None),
                       reviewer_factory=lambda: reviewer)
    ctx.store("flashcards", [card([1])], requested=1)
    out = next(t for t in build_tools(ctx) if t.name == "verify_artifact").invoke({"artifact_id": "flashcards-1"})
    assert out["revise_focus"] == "avoid problems of type: unsupported"
