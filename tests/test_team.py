"""Specialist team tests: scripted model (coordinator and specialists share one script, in call order)."""
import pytest

from agents.context import AgentLimits, TutorContext
from agents.orchestrator import build_agent, run_request
from agents.review import review
from agents.tools import build_tools
from ingestion.document_parser import parse_document
from schemas.models import (
    CardType, ExerciseSolution, ExerciseType, ExtractionMethod, Flashcard, FlashcardSet, PageContent, SourceLabel,
)
from tests.fakes import ApiError, FakeLLM, ScriptedChatModel, call, say

PAGES = [
    "CHAPTER 1: Mechanics\n1.1 Velocity\n" + "Velocity is displacement divided by time: v = d / t. " * 3,
    "1.2 Forces\n" + "Force equals mass times acceleration: F = m a. " * 3,
    "1.3 Energy\n" + "Kinetic energy is half mass times speed squared. " * 3,
    "1.4 Waves\n" + "Waves carry energy without carrying matter. " * 3,
]


@pytest.fixture
def doc():
    return parse_document([PageContent(page_number=i + 1, text=t, method=ExtractionMethod.EMBEDDED)
                           for i, t in enumerate(PAGES)])


def cards(pages, n=5, source=SourceLabel.FROM_PDF):
    return FlashcardSet(cards=[Flashcard(question=f"Q{i}?", answer="A", card_type=CardType.FACT,
                                         pages=[pages[i % len(pages)]], source=source) for i in range(n)])


def team(doc, script, result, **limits):
    ctx = TutorContext(doc=doc, domain="Physics", provider_factory=lambda: FakeLLM(result))
    model = ScriptedChatModel(script=script, seen=[])
    lim = AgentLimits(**limits)
    return ctx, lim, build_agent(ctx, lim, model, mode="team")


# ----------------------------------------------------------------------------- the review check
def test_review_flags_narrow_coverage_and_names_the_gaps(doc):
    verdict = review(cards([1]).cards, doc, requested=5)
    assert not verdict["ok"] and verdict["uncovered_sections"]
    assert any("not covered" in i for i in verdict["issues"])


def test_review_does_not_demand_coverage_the_item_count_cannot_give(doc):
    # fewer items than sections: narrow citations are no reason to regenerate (found live on a 9-section parse)
    many = parse_document([PageContent(page_number=i + 1, text=f"{i + 1}.1 Topic {i}\n" + "Some text here. " * 5,
                                       method=ExtractionMethod.EMBEDDED) for i in range(9)])
    assert not any("not covered" in i for i in review(cards([1], n=8).cards, many, requested=8)["issues"])


def test_review_accepts_wide_coverage(doc):
    assert review(cards([1, 2, 3, 4], n=8).cards, doc, requested=8)["ok"]


def test_review_flags_dropped_and_outside_items(doc):
    verdict = review(cards([1, 2, 3, 4], n=5, source=SourceLabel.GENERAL_KNOWLEDGE).cards, doc, requested=10)
    assert any("of 10 requested" in i for i in verdict["issues"])
    assert any("not directly from the chapter" in i for i in verdict["issues"])


def test_review_tool_rejects_unknown_ids_without_raising(doc):
    ctx = TutorContext(doc=doc, domain="Physics")
    out = next(t for t in build_tools(ctx) if t.name == "review_artifact").invoke({"artifact_id": "quiz-9"})
    assert "error" in out


# ----------------------------------------------------------------------------- delegation
def test_coordinator_delegates_and_specialist_revises_once(doc):
    script = [
        call("ask_study_material_specialist", task="Make 5 flashcards"),             # coordinator
        call("generate_flashcards", count=5),                                        # specialist
        call("review_artifact", artifact_id="flashcards-1"),
        call("generate_flashcards", count=5, focus="Forces, Energy, Waves", replaces="flashcards-1"),
        call("review_artifact", artifact_id="flashcards-2"),
        say("Revised once; flashcards-2 covers more sections."),
        say("Done: flashcards-2."),                                                   # coordinator
    ]
    ctx, lim, agent = team(doc, script, cards([1]))
    steps = []
    run = run_request(agent, "make 5 flashcards", ctx, lim, on_step=steps.append, mode="team")
    assert run.stopped_reason == "completed" and run.final_text == "Done: flashcards-2."
    assert list(run.artifacts) == ["flashcards-2"]                  # the revision replaced the first draft
    assert ctx.meta["flashcards-2"]["focus"] == "Forces, Energy, Waves"
    assert run.model_calls == 7 and run.specialist_model_calls == 5
    who = [(s.agent, s.name) for s in run.trace if s.kind == "tool_call"]
    assert who == [("", "ask_study_material_specialist"), ("study_material", "generate_flashcards"),
                   ("study_material", "review_artifact"), ("study_material", "generate_flashcards"),
                   ("study_material", "review_artifact")]
    assert steps == run.trace                                       # everything was also shown live, in order


def test_coordinator_solves_exercises_and_answers_questions_itself(doc):
    sol = ExerciseSolution(exercise_type=ExerciseType.MATH, question="q", understood=False,
                           clarification_needed="the figure is missing")
    script = [call("solve_exercise", exercise_text="Find x in the figure", page=1),
              say("I could not solve it: the figure is missing. Can you describe it?")]
    ctx, lim, agent = team(doc, script, sol)
    run = run_request(agent, "solve the first exercise", ctx, lim, mode="team")
    assert "figure is missing" in run.final_text and run.specialist_model_calls == 0     # no delegation


def test_team_has_exactly_the_coordinator_tools_plus_one_specialist(doc):
    ctx = TutorContext(doc=doc, domain="Physics")
    agent = build_agent(ctx, AgentLimits(), ScriptedChatModel(script=[]), mode="team")
    names = set(agent.nodes["tools"].bound.tools_by_name)
    assert names == {"get_document_overview", "list_exercises", "search_pages", "read_pages", "solve_exercise",
                     "ask_study_material_specialist"}


def test_team_budget_stops_further_delegation(doc):
    script = [call("ask_study_material_specialist", task="5 flashcards", call_id="a"),
              call("generate_flashcards", count=5), say("Made flashcards-1."),
              call("ask_study_material_specialist", task="a quiz", call_id="b"),
              say("Made flashcards-1. The team budget ran out for the rest.")]
    ctx, lim, agent = team(doc, script, cards([1, 2, 3, 4]), team_budget=2)
    run = run_request(agent, "flashcards and a quiz", ctx, lim, mode="team")
    refused = [s for s in run.trace if s.kind == "tool_result" and "budget" in s.detail]
    assert refused and run.specialist_model_calls == 2              # the second delegation never started a model call


def test_specialist_failure_comes_back_as_an_observation_not_a_crash(doc):
    class Boom(ScriptedChatModel):
        def _generate(self, messages, *a, **k):
            if self.cursor == 0:
                return super()._generate(messages, *a, **k)      # the coordinator's one scripted delegation
            raise ApiError(429, "RESOURCE_EXHAUSTED quota")

    ctx = TutorContext(doc=doc, domain="Physics")
    lim = AgentLimits()
    agent = build_agent(ctx, lim, Boom(script=[call("ask_study_material_specialist", task="q")], seen=[]), mode="team")
    run = run_request(agent, "q", ctx, lim, mode="team")
    # The specialist's failure is reported to the coordinator, whose next call fails too: a clear stop, no crash.
    assert run.stopped_reason == "error" and "quota" in run.final_text.lower()
    assert any("quota" in s.detail.lower() for s in run.trace if s.kind == "tool_result")


def test_empty_specialist_report_is_replaced_by_a_clear_note(doc):
    script = [call("ask_study_material_specialist", task="5 flashcards"), call("generate_flashcards", count=5),
              say(""), say("Made flashcards-1.")]
    ctx, lim, agent = team(doc, script, cards([1, 2, 3, 4]))
    run = run_request(agent, "5 flashcards", ctx, lim, mode="team")
    result = next(s for s in run.trace if s.kind == "tool_result" and s.agent == "" and "specialist" in s.detail)
    assert "wrote no report" in result.detail and run.artifacts


def test_unknown_mode_is_rejected(doc):
    with pytest.raises(ValueError):
        build_agent(TutorContext(doc=doc, domain="Physics"), AgentLimits(), ScriptedChatModel(script=[]), mode="swarm")
