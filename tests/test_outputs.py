import pytest

from ingestion.document_parser import parse_document
from llm.provider import LLMError
from tests.fakes import FakeLLM
from schemas.models import (
    MCQ, CardType, ExtractionMethod, Flashcard, FlashcardSet, PageContent, Quiz,
    SourceLabel, Summary, SummaryLevel, SummarySection,
)
from tutor import orchestrator
from tutor.flashcard_generator import generate_flashcards
from tutor.quiz_generator import generate_quiz
from tutor.summary_generator import generate_summary
from utils.citations import format_pages, source_badge
from utils.validation import dedupe_flashcards, mcq_problems


@pytest.fixture
def doc():
    pages = [PageContent(page_number=n, text=f"Text of page {n}.", method=ExtractionMethod.EMBEDDED)
             for n in (1, 2, 3)]
    return parse_document(pages)


def card(q, a="ans", pages=(1,), source=SourceLabel.FROM_PDF):
    return Flashcard(question=q, answer=a, card_type=CardType.FACT, pages=list(pages), source=source)


def mcq(**kw):
    base = dict(question="Q?", options=["a", "b", "c", "d"], correct_index=2, explanation="e",
                option_explanations=["no a", "no b", "yes c", "no d"], pages=[1],
                source=SourceLabel.FROM_PDF)
    base.update(kw)
    return MCQ(**base)


# ---- flashcards ----
def test_flashcards_ground_dedupe_and_limit(doc):
    cards = [
        card("What is velocity?", pages=(1, 99)),               # page 99 does not exist
        card("What is velocity", pages=(2,)),                   # near-duplicate
        card("Define acceleration", pages=(99,)),               # no valid page -> uncertain
        card("Explain Newton's law", pages=(3,), source=SourceLabel.GENERAL_KNOWLEDGE),
    ]
    out = generate_flashcards(doc, FakeLLM(FlashcardSet(cards=cards)), "Physics", count=3,
                              allow_general=True)
    assert len(out.cards) == 3
    assert out.cards[0].pages == [1]
    assert out.cards[1].source == SourceLabel.UNCERTAIN and out.cards[1].pages == []
    assert out.cards[2].source == SourceLabel.GENERAL_KNOWLEDGE


def test_dedupe_keeps_different_questions():
    assert len(dedupe_flashcards([card("What is mass?", "Amount of matter"),
                                  card("What is force?", "A push or pull")])) == 2
    # reviewer's case: differing only by a key word is NOT a duplicate
    worst = card("What is the time complexity of quicksort in the worst case?", "O(n^2)")
    avg = card("What is the time complexity of quicksort in the average case?", "O(n log n)")
    assert len(dedupe_flashcards([worst, avg])) == 2
    # a paraphrase with the same answer is
    same = [card("What is a primary key?", "A column that uniquely identifies each row"),
            card("Define primary key.", "A column that uniquely identifies each row.")]
    assert len(dedupe_flashcards(same)) == 1


# ---- quiz ----
def test_mcq_problems():
    assert mcq_problems(mcq()) == []
    assert mcq_problems(mcq(options=["a", "b", "c"], option_explanations=["1", "2", "3"]))
    assert mcq_problems(mcq(correct_index=4))
    assert mcq_problems(mcq(options=["a", "a", "c", "d"]))
    assert mcq_problems(mcq(option_explanations=["x"]))


def test_quiz_drops_invalid_and_keeps_key_after_shuffle(doc):
    good = [mcq(question=f"Q{i}") for i in range(4)]
    bad = mcq(correct_index=9)
    out = generate_quiz(doc, FakeLLM(Quiz(questions=[bad] + good)), "Physics", count=3, seed=1)
    assert len(out.questions) == 3
    for q in out.questions:
        assert q.options[q.correct_index] == "c"
        assert q.option_explanations[q.correct_index] == "yes c"


def test_quiz_all_invalid_raises(doc):
    with pytest.raises(LLMError):
        generate_quiz(doc, FakeLLM(Quiz(questions=[mcq(correct_index=9)])), "Physics")


# ---- summary ----
def test_summary_level_and_page_grounding(doc):
    s = Summary(level=SummaryLevel.QUICK, title="T", key_formulas=[],
                sections=[SummarySection(heading="H", points=["p"], pages=[2, 50],
                                         source=SourceLabel.FROM_PDF)])
    llm = FakeLLM(s)
    out = generate_summary(doc, llm, "Physics", level=SummaryLevel.EXAM)
    assert out.level == SummaryLevel.EXAM
    assert out.sections[0].pages == [2]
    assert "Exam-preparation" in llm.prompt


# ---- orchestrator & citations ----
def test_orchestrator_routes_and_rejects_unknown(doc):
    out = orchestrator.run("flashcards", doc, FakeLLM(FlashcardSet(cards=[card("Q one")])),
                           "Physics", count=5)
    assert len(out.cards) == 1
    with pytest.raises(ValueError):
        orchestrator.run("nope", doc, FakeLLM(None), "Physics")


def test_format_pages_and_badges():
    assert format_pages([4]) == "p. 4"
    assert format_pages([3, 4, 5, 9]) == "pp. 3-5, 9"
    assert format_pages([]) == ""
    assert source_badge(SourceLabel.FROM_PDF, [4]) == "From PDF · p. 4"
    assert "not from the uploaded PDF" in source_badge(SourceLabel.GENERAL_KNOWLEDGE, [])
    assert source_badge(SourceLabel.UNCERTAIN, []).startswith("Uncertain")
