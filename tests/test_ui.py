"""Streamlit flow tests (AppTest) with the generators mocked: no network, no API key."""
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-not-real")


def _click(at, label):
    at.button[[b.label for b in at.button].index(label)].click().run()


def _quiz_script():
    import streamlit as st
    from unittest.mock import patch
    import ui_outputs
    from schemas.models import MCQ, Quiz

    def make(prefix):
        return Quiz(questions=[
            MCQ(question=f"{prefix}{i}", options=["a", "b", "c", "d"], correct_index=1,
                explanation="e", option_explanations=["1", "2", "3", "4"], pages=[1], source="from_pdf")
            for i in range(3)])

    calls = st.session_state.setdefault("n", {"gen": 0})

    def fake(output, *a, **k):
        calls["gen"] += 1
        return make(f"G{calls['gen']}-Q")

    with patch.object(ui_outputs.orchestrator, "run", fake):
        ui_outputs.render_quiz(None, st.session_state.get("dom", "Physics"), "")


def test_quiz_scoring_and_retry():
    at = AppTest.from_function(_quiz_script).run(timeout=30)
    _click(at, "Generate quiz")
    for i in range(3):
        at.radio[i].set_value(1 if i < 2 else 0).run()
    _click(at, "Submit answers")
    assert "Score: 2/3" in at.subheader[0].value
    _click(at, "Retry quiz")
    assert [r.value for r in at.radio] == [None, None, None]


def test_regenerated_quiz_does_not_inherit_old_answers():
    at = AppTest.from_function(_quiz_script).run(timeout=30)
    _click(at, "Generate quiz")
    at.radio[0].set_value(2).run()
    _click(at, "Generate quiz")
    assert [r.value for r in at.radio] == [None, None, None]


def test_quiz_marked_stale_when_domain_changes():
    at = AppTest.from_function(_quiz_script).run(timeout=30)
    _click(at, "Generate quiz")
    assert len(at.radio) == 3
    at.session_state["dom"] = "Biology"
    at.run()
    assert len(at.radio) == 0
    assert any("different domain" in i.value for i in at.info)


def _cards_script():
    import streamlit as st
    from unittest.mock import patch
    import ui_outputs
    from schemas.models import CardType, Flashcard, FlashcardSet, SourceLabel
    cards = [Flashcard(question="Q1?", answer="A1", card_type=CardType.FACT, pages=[2], source=SourceLabel.FROM_PDF),
             Flashcard(question="Q2?", answer="A2", card_type=CardType.FACT, pages=[], source=SourceLabel.UNCERTAIN)]
    with patch.object(ui_outputs.orchestrator, "run", lambda *a, **k: FlashcardSet(cards=cards)):
        ui_outputs.render_flashcards(None, "Physics", "")


def test_flashcard_marking_keeps_labels_stable_and_flags_ungrounded_cards():
    at = AppTest.from_function(_cards_script).run(timeout=30)
    _click(at, "Generate flashcards")
    labels = [e.label for e in at.expander]
    assert labels == ["1. Q1?", "⚠️ 2. Q2?"]
    _click(at, "Known")
    assert [e.label for e in at.expander] == labels          # label unchanged => expander stays open
    assert any("known: 1" in m.value for m in at.markdown)


def _solver_script():
    import streamlit as st
    from unittest.mock import patch
    import ui_outputs
    from ingestion.document_parser import parse_document
    from schemas.models import (ExerciseSolution, ExerciseType, ExtractionMethod, PageContent,
                                SolutionStep, SourceLabel)
    doc = parse_document([PageContent(
        page_number=1, method=ExtractionMethod.EMBEDDED,
        text="3.1 Velocity\nv = d / t\nExercises\n1. A car travels 100 m in 5 s. Find velocity.\n"
             "2. A car travels 200 m in 5 s. Find velocity.")])
    sol = ExerciseSolution(
        exercise_type=ExerciseType.MATH, question="q", understood=True, final_answer="20 m/s",
        steps=[SolutionStep(number=1, description="use g", pages=[], source=SourceLabel.GENERAL_KNOWLEDGE)])
    with patch.object(ui_outputs.orchestrator, "run", lambda *a, **k: sol):
        ui_outputs.render_exercise_solver(doc, "Physics", "")


def test_solution_hidden_when_question_changes_and_unsupported_answer_is_flagged():
    at = AppTest.from_function(_solver_script).run(timeout=30)
    _click(at, "Solve step by step")
    assert any("Answer" in s.value for s in at.success)
    assert any("not supported by the PDF" in w.value for w in at.warning)
    assert any("Answer grounding" in c.value for c in at.caption)
    at.selectbox[0].set_value(1).run()                       # pick the other exercise
    assert not at.success
    assert any("different question" in i.value for i in at.info)


def test_full_app_loads_without_upload():
    from pathlib import Path
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=30)
    assert not at.exception
    assert at.sidebar.checkbox[0].label.startswith("Allow outside knowledge")
    assert at.sidebar.checkbox[0].value is False
