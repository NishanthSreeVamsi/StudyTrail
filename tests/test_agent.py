"""Agent tests with a scripted model: they check the tools and the loop around them, not Gemini."""
import json

import pytest

from agents.context import AgentLimits, TutorContext
from agents.orchestrator import build_agent, run_request
from agents.tools import build_tools
from ingestion.document_parser import parse_document
from schemas.models import (
    CardType, ExerciseSolution, ExerciseType, ExtractionMethod, Flashcard, FlashcardSet, MCQ, PageContent, Quiz,
    SolutionStep, SourceLabel,
)
from tests.fakes import ApiError, FakeLLM, ScriptedChatModel, call, say

PAGES = [
    "CHAPTER 2: Motion\n2.1 Velocity\nVelocity is displacement divided by time: v = d / t.",
    "2.2 Photosynthesis in leaves\nChloroplasts absorb light energy to make glucose.",
    "Exercises\n1. A car travels 150 m in 6 s. Find its velocity.",
]


@pytest.fixture
def doc():
    return parse_document([PageContent(page_number=i + 1, text=t, method=ExtractionMethod.EMBEDDED,
                                       warnings=["Text looks fragmented"] if i == 1 else [])
                           for i, t in enumerate(PAGES)])


def make_ctx(doc, result=None):
    return TutorContext(doc=doc, domain="Physics", provider_factory=lambda: FakeLLM(result))


def tool_by_name(ctx, name):
    return next(t for t in build_tools(ctx) if t.name == name)


# ----------------------------------------------------------------- tools on their own
def test_overview_reports_structure_and_unreliable_pages(doc):
    out = tool_by_name(make_ctx(doc), "get_document_overview").invoke({})
    assert out["pages"] == 3 and out["exercises"] == 1
    assert out["unreliable_pages"] == [2]
    assert any("Velocity" in s["title"] for s in out["sections"])


def test_search_and_read_pages(doc):
    ctx = make_ctx(doc)
    hits = tool_by_name(ctx, "search_pages").invoke({"query": "photosynthesis glucose"})["matches"]
    assert hits[0]["page"] == 2
    page = tool_by_name(ctx, "read_pages").invoke({"start_page": 2})
    assert "Chloroplasts" in page["text"] and "extraction warning" in page["text"]


def test_read_pages_rejects_bad_ranges_with_an_error_observation(doc):
    read = tool_by_name(make_ctx(doc), "read_pages")
    assert "error" in read.invoke({"start_page": 9})
    assert "error" in read.invoke({"start_page": 3, "end_page": 1})
    assert "error" in read.invoke({"start_page": 1, "end_page": 99})


def test_generator_tool_stores_artifact_and_returns_small_handle(doc):
    cards = FlashcardSet(cards=[Flashcard(question=f"Q{i}?", answer="A", card_type=CardType.FACT, pages=[1],
                                          source=SourceLabel.FROM_PDF) for i in range(6)])
    ctx = make_ctx(doc, cards)
    out = tool_by_name(ctx, "generate_flashcards").invoke({"count": 6})
    assert out["artifact_id"] == "flashcards-1" and out["count"] == 6
    assert len(out["preview"]) == 3                      # the model sees a preview, not the whole set
    assert len(ctx.artifacts["flashcards-1"]) == 6        # the UI gets the full object


def test_generator_tool_turns_expected_failures_into_error_observations(doc):
    quiz = Quiz(questions=[MCQ(question="Q", options=["a", "b", "c", "d"], correct_index=9, explanation="e",
                               option_explanations=["1", "2", "3", "4"], pages=[1], source=SourceLabel.FROM_PDF)])
    out = tool_by_name(make_ctx(doc, quiz), "generate_quiz").invoke({"count": 5})
    assert "error" in out and "valid quiz questions" in out["error"]


def test_solver_tool_reports_clarification_instead_of_an_answer(doc):
    sol = ExerciseSolution(exercise_type=ExerciseType.MATH, question="q", understood=False,
                           clarification_needed="the figure is missing")
    out = tool_by_name(make_ctx(doc, sol), "solve_exercise").invoke({"exercise_text": "Find x in the figure"})
    assert out["understood"] is False and out["clarification_needed"] == "the figure is missing"
    assert "final_answer" not in out


# ----------------------------------------------------------------- the agent loop
def test_agent_chains_tools_then_answers_and_traces_it(doc):
    ctx = make_ctx(doc)
    model = ScriptedChatModel(script=[
        call("search_pages", query="photosynthesis"),
        call("read_pages", "c2", start_page=2),
        say("Photosynthesis converts light into glucose (p. 2)."),
    ])
    run = run_request(build_agent(ctx, chat_model=model), "What is photosynthesis?", ctx)
    assert run.final_text.startswith("Photosynthesis converts")
    assert [s.name for s in run.trace if s.kind == "tool_call"] == ["search_pages", "read_pages"]
    assert (run.model_calls, run.tool_calls, run.stopped_reason) == (3, 2, "completed")
    # the model saw the real tool result on its last turn: that is what makes it an agent loop
    last_turn = json.dumps([m.content for m in model.seen[-1]], default=str)
    assert "Chloroplasts absorb light" in last_turn


def test_agent_generates_material_and_returns_artifacts(doc):
    cards = FlashcardSet(cards=[Flashcard(question=f"Q{i}?", answer="A", card_type=CardType.FACT, pages=[1],
                                          source=SourceLabel.FROM_PDF) for i in range(5)])
    ctx = make_ctx(doc, cards)
    model = ScriptedChatModel(script=[call("generate_flashcards", count=5), say("Made flashcards-1.")])
    run = run_request(build_agent(ctx, chat_model=model), "make 5 flashcards", ctx)
    assert "flashcards-1" in run.artifacts and len(run.artifacts["flashcards-1"]) == 5


def test_agent_recovers_from_a_tool_error(doc):
    ctx = make_ctx(doc)
    model = ScriptedChatModel(script=[
        call("read_pages", start_page=50),                    # bad page: tool returns an error observation
        call("read_pages", "c2", start_page=1),               # the 'model' corrects itself
        say("Page 1 defines velocity."),
    ])
    run = run_request(build_agent(ctx, chat_model=model), "what is on the first page?", ctx)
    assert run.stopped_reason == "completed" and run.tool_calls == 2
    assert "error" in [s for s in run.trace if s.kind == "tool_result"][0].detail


def test_model_call_limit_stops_a_looping_agent(doc):
    ctx = make_ctx(doc)
    model = ScriptedChatModel(script=[call("get_document_overview")], repeat_last=True)
    limits = AgentLimits(max_model_calls=3, max_tool_calls=50)
    run = run_request(build_agent(ctx, limits, model), "do something forever", ctx, limits)
    assert run.model_calls == 3
    assert run.stopped_reason == "model_call_limit"
    assert "limit" in run.final_text.lower()


def test_tool_call_limit_blocks_extra_tool_calls_without_crashing(doc):
    ctx = make_ctx(doc)
    model = ScriptedChatModel(script=[call("get_document_overview", f"c{i}") for i in range(4)] + [say("done")])
    limits = AgentLimits(max_model_calls=10, max_tool_calls=2)
    run = run_request(build_agent(ctx, limits, model), "overview please", ctx, limits)
    blocked = [s for s in run.trace if s.kind == "tool_result" and "limit" in s.detail.lower()]
    assert blocked, "calls beyond the tool limit must come back as a limit message"
    assert run.final_text == "done"


def test_steps_are_reported_live_while_the_agent_works(doc):
    ctx = make_ctx(doc)
    model = ScriptedChatModel(script=[call("get_document_overview"), say("done")])
    seen = []
    run_request(build_agent(ctx, chat_model=model), "overview", ctx, on_step=seen.append)
    assert [(s.kind, s.name) for s in seen] == [("tool_call", "get_document_overview"),
                                                 ("tool_result", "get_document_overview"), ("answer", "")]


def test_model_failure_ends_the_request_cleanly_with_a_friendly_message(doc):
    class Exploding(ScriptedChatModel):
        def _generate(self, *a, **k):
            raise ApiError(429, "RESOURCE_EXHAUSTED: quota exceeded")
    ctx = make_ctx(doc)
    run = run_request(build_agent(ctx, chat_model=Exploding(script=[])), "hi", ctx)
    assert run.stopped_reason == "error" and "quota" in run.final_text.lower()


def test_recursion_backstop_is_looser_than_the_middleware_limits():
    # each model->tool loop costs ~5 graph steps with the middleware, so the backstop must exceed that
    assert AgentLimits(max_model_calls=8).recursion_limit > 5 * 8
