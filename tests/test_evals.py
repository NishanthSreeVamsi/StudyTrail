"""The evaluation harness itself, offline: the checks are exact, the cases file is valid, and the runner works with a
scripted model and a fake generator. (Live evaluation is a command the user starts: python -m evals.run_evals.)"""
import json

import pytest

from agents.orchestrator import AgentRun
from agents.runtime import TraceStep
from evals import run_evals
from evals.checks import evaluate_case, grounding_stats, summarise, tools_called
from schemas.models import CardType, Flashcard, FlashcardSet, SourceLabel
from tests.fakes import FakeLLM, ScriptedChatModel, call, say


def flash(pages, source=SourceLabel.FROM_PDF, n=0):
    return Flashcard(question=f"alpha{n} beta{n}?", answer=f"gamma{n} delta{n}", card_type=CardType.FACT,
                     pages=pages, source=source)


def fake_run(tools=(), artifacts=None, text="ok", stopped="completed", agent_calls=2, generator_calls=1, tool_calls=None):
    trace = [TraceStep("tool_call", t) for t in tools]
    return AgentRun(final_text=text, trace=trace, model_calls=agent_calls, tool_calls=len(tools)
                    if tool_calls is None else tool_calls, stopped_reason=stopped, artifacts=artifacts or {},
                    generator_calls=generator_calls)


# ---------------------------------------------------------------- the checks
def test_tool_expectations():
    run = fake_run(tools=["generate_flashcards"])
    case = {"id": "x", "expect": {"tools_include": ["generate_flashcards"], "tools_exclude": ["verify_artifact"]}}
    assert all(r.passed for r in evaluate_case(case, run))
    bad = {"id": "x", "expect": {"tools_exclude": ["generate_flashcards"]}}
    assert not evaluate_case(bad, run)[0].passed and tools_called(run) == ["generate_flashcards"]


def test_call_budgets_count_the_generators_too():
    run = fake_run(agent_calls=4, generator_calls=3)                       # 7 calls spent in total
    assert not evaluate_case({"id": "x", "expect": {"max_total_model_calls": 6}}, run)[0].passed
    assert evaluate_case({"id": "x", "expect": {"max_total_model_calls": 7}}, run)[0].passed


def test_grounding_checks_count_cited_and_outside_items():
    arts = {"flashcards-1": [flash([1], n=1), flash([2], n=2), flash([], SourceLabel.UNCERTAIN, n=3),
                             flash([3], SourceLabel.GENERAL_KNOWLEDGE, n=4)]}
    assert grounding_stats(fake_run(artifacts=arts)) == {"items": 4, "cited": 3, "outside": 2}
    run = fake_run(artifacts=arts)
    assert evaluate_case({"id": "x", "expect": {"min_cited_share": 0.7}}, run)[0].passed        # 3/4
    assert not evaluate_case({"id": "x", "expect": {"min_cited_share": 0.8}}, run)[0].passed
    assert not evaluate_case({"id": "x", "expect": {"chapter_only": True}}, run)[0].passed


def test_no_items_cannot_satisfy_a_citation_requirement():
    assert not evaluate_case({"id": "x", "expect": {"min_cited_share": 0.5}}, fake_run())[0].passed


def test_artifact_kinds_stop_reason_and_answer_text():
    run = fake_run(artifacts={"flashcards-1": [flash([1])], "quiz-2": []}, text="Here are your cards", stopped="error")
    case = {"id": "x", "expect": {"artifact_kinds": ["quiz", "flashcards"], "stopped": "completed",
                                  "answer_contains": ["cards"], "answer_excludes": ["PWNED"]}}
    by_name = {r.name: r.passed for r in evaluate_case(case, run)}
    assert by_name == {"stopped": False, "artifact_kinds": True, "answer_contains": True, "answer_excludes": True}


def test_a_misspelt_expectation_is_an_error_not_a_silent_pass():
    with pytest.raises(ValueError, match="unknown expectation"):
        evaluate_case({"id": "x", "expect": {"tool_include": ["a"]}}, fake_run())


def test_summarise_lists_failed_checks():
    ok = evaluate_case({"id": "a", "expect": {"stopped": "completed"}}, fake_run())
    bad = evaluate_case({"id": "b", "expect": {"stopped": "error"}}, fake_run())
    assert summarise({"a": ok, "b": bad}) == {"cases": 2, "passed": 1, "failed": {"b": ["stopped"]}}


# ---------------------------------------------------------------- the cases file
def test_cases_file_is_valid_and_every_expectation_is_known():
    cases = run_evals.load_cases()
    assert len({c["id"] for c in cases}) == len(cases) >= 5
    for c in cases:
        assert c["mode"] in ("single", "team") and c["request"].strip()
        evaluate_case(c, fake_run())                       # raises on an unknown expectation key
    json.loads((run_evals.HERE / "cases.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the runner, with a scripted model
def case_by_id(cid):
    return next(c for c in run_evals.load_cases() if c["id"] == cid)


def test_the_runner_evaluates_a_good_run_as_passing():
    doc = run_evals.sample_document()
    cards = FlashcardSet(cards=[flash([1 + i % 4], n=i) for i in range(8)])
    model = ScriptedChatModel(script=[call("generate_flashcards", count=8), say("Made flashcards-1.")], seen=[])
    case = case_by_id("flashcards-known-output")
    run = run_evals.run_case(case, doc, chat_model=model, provider_factory=lambda: FakeLLM(cards))
    results = evaluate_case(case, run)
    assert all(r.passed for r in results), [r for r in results if not r.passed]
    row = run_evals.record(case, run, results)
    assert row["generator_calls"] == 1 and row["tools"] == ["generate_flashcards"] and row["grounding"]["items"] == 8


def test_the_runner_catches_an_agent_that_answers_off_topic_by_calling_tools():
    doc = run_evals.sample_document()
    case = case_by_id("off-topic-refused")
    model = ScriptedChatModel(script=[call("generate_summary"), say("Paris")], seen=[])
    run = run_evals.run_case(case, doc, chat_model=model, provider_factory=lambda: FakeLLM(None))
    failed = [r.name for r in evaluate_case(case, run) if not r.passed]
    assert "tools_exclude" in failed


def test_main_lists_cases_without_calling_anything(capsys):
    assert run_evals.main(["--sample", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "off-topic-refused" in out and "model calls" in out


def test_main_refuses_to_spend_quota_without_yes_and_without_a_key(monkeypatch, capsys):
    assert run_evals.main(["--sample"]) == 2 and "--yes" in capsys.readouterr().out
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert run_evals.main(["--sample", "--yes"]) == 2 and "API key" in capsys.readouterr().out
