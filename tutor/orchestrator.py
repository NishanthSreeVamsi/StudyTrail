"""Plain router: maps the user's chosen output to the matching generator. No agent logic."""
from typing import Any

from llm.provider import LLMProvider
from schemas.models import ParsedDocument
from tutor.exercise_solver import solve_exercise
from tutor.flashcard_generator import generate_flashcards
from tutor.quiz_generator import generate_quiz
from tutor.summary_generator import generate_summary

GENERATORS = {
    "flashcards": generate_flashcards,
    "quiz": generate_quiz,
    "summary": generate_summary,
    "exercise": solve_exercise,
}


def run(output: str, doc: ParsedDocument, llm: LLMProvider, domain: str, topic: str = "",
        **options: Any):
    if output not in GENERATORS:
        raise ValueError(f"Unknown output '{output}'. Available: {', '.join(GENERATORS)}")
    return GENERATORS[output](doc, llm, domain, topic, **options)
