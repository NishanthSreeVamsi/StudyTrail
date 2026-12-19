"""Tutor tab tests: the real Streamlit page, a scripted agent model and fake generators."""
import pytest
from streamlit.testing.v1 import AppTest


def _click(at, label):
    at.button[[b.label for b in at.button].index(label)].click().run()


def _tutor_script():
    import streamlit as st
    from unittest.mock import patch

    import ui_agent
    from ingestion.document_parser import parse_document
    from schemas.models import CardType, ExtractionMethod, Flashcard, FlashcardSet, PageContent, SourceLabel
    from tests.fakes import ApiError, FakeLLM, ScriptedChatModel, call, say

    doc = parse_document([PageContent(page_number=1, method=ExtractionMethod.EMBEDDED,
                                      text="Chapter 1\nVelocity is displacement over time: v = d / t. " * 6)])
    cards = FlashcardSet(cards=[Flashcard(question=f"Q{i}?", answer="A", card_type=CardType.FACT, pages=[1],
                                          source=SourceLabel.FROM_PDF) for i in range(5)])
    mode = st.session_state.get("mode", "ok")
    if mode == "boom":
        class Boom(ScriptedChatModel):
            def _generate(self, *a, **k):
                raise ApiError(429, "RESOURCE_EXHAUSTED quota")
        model = Boom(script=[])
    else:
        model = ScriptedChatModel(script=[call("generate_flashcards", count=5), say("Made flashcards-1 for you.")])
    with patch.object(ui_agent, "_chat_model", lambda limits: model), \
            patch.object(ui_agent, "GeminiProvider", lambda model=None: FakeLLM(cards)):
        ui_agent.render_tutor(doc, st.session_state.get("dom", "Physics"), "")


def _ask(at, text="make 5 flashcards"):
    at.text_area[0].set_value(text).run()
    _click(at, "Ask the tutor")


def test_button_is_disabled_until_there_is_a_request():
    at = AppTest.from_function(_tutor_script).run(timeout=30)
    assert at.button[[b.label for b in at.button].index("Ask the tutor")].disabled


def test_example_button_fills_the_request_box():
    at = AppTest.from_function(_tutor_script).run(timeout=30)
    _click(at, "Make 8 flashcards and a 5-question quiz")
    assert at.text_area[0].value == "Make 8 flashcards and a 5-question quiz"


def test_request_shows_answer_metrics_trace_and_results():
    at = AppTest.from_function(_tutor_script).run(timeout=30)
    _ask(at)
    assert not at.exception
    assert any("Made flashcards-1" in m.value for m in at.markdown)
    # model calls (2 by the agent + 1 by the generator = 3, the real quota use), tool calls, results made
    assert [m.value for m in at.metric] == ["3", "1", "1"]
    assert "1 by the generators" in at.metric[0].help
    assert any("flashcards-1" in m.value for m in at.markdown)       # the artifact heading
    assert [e.label for e in at.expander if e.label.startswith("What the tutor did")]
    assert len([e for e in at.expander if e.label[:2] in ("1.", "2.", "3.", "4.", "5.")]) == 5   # the 5 cards


def test_open_in_tab_hands_the_result_to_the_flashcards_tab():
    at = AppTest.from_function(_tutor_script).run(timeout=30)
    _ask(at)
    _click(at, "Open in the Flashcards tab")
    assert len(at.session_state["cards"]["data"]) == 5
    assert at.session_state["card_status"] == {}


def test_model_failure_is_shown_as_a_clear_stop_not_a_crash():
    at = AppTest.from_function(_tutor_script)
    at.session_state["mode"] = "boom"
    at.run(timeout=30)
    _ask(at)
    assert not at.exception
    assert any("stopped because of an error" in w.value for w in at.warning)
    assert any("quota" in m.value.lower() for m in at.markdown)


def test_result_is_hidden_when_the_domain_changes():
    at = AppTest.from_function(_tutor_script).run(timeout=30)
    _ask(at)
    at.session_state["dom"] = "Biology"
    at.run()
    assert not at.metric
    assert any("different domain" in i.value for i in at.info)
