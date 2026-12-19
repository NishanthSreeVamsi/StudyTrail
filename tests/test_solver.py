import pytest

from ingestion.document_parser import parse_document
from tests.fakes import FakeLLM
from schemas.models import (
    ConceptUsed, ExerciseSolution, ExerciseType, ExtractionMethod, PageContent,
    SectionReference, SolutionStep, SourceLabel,
)
from tutor import orchestrator
from tutor.exercise_solver import solve_exercise
from tutor.retrieval import _zone_pages, exercises_on_page, rank_pages, retrieve_context

P1 = """CHAPTER 3: Motion
3.1 Velocity
Velocity is displacement divided by time.
v = d / t"""
P2 = """3.2 Photosynthesis in leaves
Chloroplasts absorb light energy to make glucose."""
P3 = """Exercises
1. A car travels 100 m in 5 s. Find its average velocity."""


@pytest.fixture
def doc():
    return parse_document([PageContent(page_number=i + 1, text=t, method=ExtractionMethod.EMBEDDED)
                           for i, t in enumerate([P1, P2, P3])])


def solution(**kw):
    base = dict(
        exercise_type=ExerciseType.MATH, question="q", understood=True,
        concepts=[ConceptUsed(name="velocity", explanation="d/t", pages=[1, 77], source=SourceLabel.FROM_PDF)],
        steps=[SolutionStep(number=1, description="v = d/t", calculation="100 m / 5 s = 20 m/s",
                            pages=[1], source=SourceLabel.FROM_PDF)],
        final_answer="20 m/s",
        references=[SectionReference(section_title="3.1 Velocity", pages=[1]),
                    SectionReference(section_title="ghost", pages=[88])],
    )
    base.update(kw)
    return ExerciseSolution(**base)


def test_retrieval_ranks_relevant_page_and_skips_exercise_lists(doc):
    ranked = rank_pages(doc, "Find the average velocity of the car", exclude=_zone_pages(doc))
    assert [p for _, p in ranked][0] == 1
    assert 3 not in [p for _, p in ranked]   # the exercise page only echoes the question


def test_small_doc_included_whole(doc):
    text, pages = retrieve_context(doc, "velocity", 3, max_chars=40_000)
    assert pages == [1, 2, 3]


def test_large_doc_retrieves_exercise_page_and_relevant_section(doc):
    text, pages = retrieve_context(doc, "average velocity of the car", 3, max_chars=200)
    assert 3 in pages and 1 in pages and 2 not in pages
    assert "[Page 1]" in text and "Chloroplasts" not in text


def test_exercises_on_page(doc):
    assert [e.label for e in exercises_on_page(doc, 3)] == ["1"]


def test_solution_is_grounded(doc):
    llm = FakeLLM(solution())
    out = solve_exercise(doc, llm, "Physics", exercise_text="Find velocity", page=3)
    assert out.concepts[0].pages == [1]                      # invented page 77 removed
    assert [r.section_title for r in out.references] == ["3.1 Velocity"]  # ghost page dropped
    assert out.uses_external_knowledge is False
    assert "Find velocity" in llm.prompt and "Exercise appears on page: 3" in llm.prompt


def test_external_knowledge_flag_derived_from_labels(doc):
    sol = solution(steps=[SolutionStep(number=1, description="use g=9.8", pages=[],
                                       source=SourceLabel.GENERAL_KNOWLEDGE)])
    out = solve_exercise(doc, FakeLLM(sol), "Physics", exercise_text="x")
    assert out.uses_external_knowledge is True


def test_not_understood_clears_answer_and_asks_user(doc):
    sol = solution(understood=False, clarification_needed=None)
    out = solve_exercise(doc, FakeLLM(sol), "Physics", exercise_text="Find th? vel## of ?")
    assert out.steps == [] and out.final_answer is None
    assert out.clarification_needed


def test_empty_text_rejected(doc):
    with pytest.raises(ValueError):
        solve_exercise(doc, FakeLLM(solution()), "Physics", exercise_text="   ")


def test_orchestrator_routes_exercise(doc):
    out = orchestrator.run("exercise", doc, FakeLLM(solution()), "Physics", exercise_text="q", page=3)
    assert out.final_answer == "20 m/s"
