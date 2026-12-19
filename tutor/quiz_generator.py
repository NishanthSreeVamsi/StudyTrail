import random

import config
from llm.provider import LLMError, LLMProvider
from schemas.models import MCQ, ParsedDocument, Quiz, SourceLabel
from tutor.common import context_block, grounding_rules
from utils.validation import apply_grounding, dedupe_questions, mcq_problems, valid_page_set

DIFFICULTY = {
    "easy": "recall of definitions and basic facts",
    "medium": "understanding and applying concepts; plausible distractors based on common confusions",
    "hard": "multi-step reasoning, comparisons, calculations and subtle distinctions",
}


def _shuffle(q: MCQ, rng: random.Random) -> MCQ:
    """Models tend to put the answer in the same slot; shuffle and keep the key consistent."""
    order = list(range(len(q.options)))
    rng.shuffle(order)
    q.options = [q.options[i] for i in order]
    q.option_explanations = [q.option_explanations[i] for i in order]
    q.correct_index = order.index(q.correct_index)
    return q


def generate_quiz(doc: ParsedDocument, llm: LLMProvider, domain: str, topic: str = "",
                  count: int = 10, difficulty: str = "medium", seed: int | None = None,
                  allow_general: bool = False, thinking: str | None = None) -> Quiz:
    if difficulty not in DIFFICULTY:
        raise ValueError(f"difficulty must be one of {sorted(DIFFICULTY)}")
    prompt = (
        f"{context_block(doc, domain, topic)}\n\n"
        f"Task: write {count + 2} multiple-choice questions at {difficulty} difficulty "
        f"({DIFFICULTY[difficulty]}). Each has exactly four options and exactly one correct answer "
        "(correct_index is 0-based: 0 is the first option). `explanation` says why the correct answer "
        "is right. `option_explanations` has four entries in option order: why each option is correct "
        "or incorrect. Distractors must be plausible but clearly wrong according to the chapter. "
        "Options will be shuffled, so NEVER use 'all of the above', 'none of the above' or 'both X and Y', "
        "and NEVER refer to options by letter or position in any explanation. "
        "Cover different parts of the chapter and do not repeat a question."
    )
    result = llm.generate_structured(
        grounding_rules(allow_general), prompt, Quiz,
        thinking=thinking or config.THINKING_QUIZ)
    valid = valid_page_set(doc)
    rng = random.Random(seed)
    questions = []
    for q in result.questions:
        if mcq_problems(q):
            continue
        if q.source == SourceLabel.GENERAL_KNOWLEDGE and not allow_general:
            continue
        apply_grounding(q, valid)
        if q.source == SourceLabel.UNCERTAIN:
            continue  # a student must not be marked wrong on a question the source cannot support
        questions.append(q)
    questions = [_shuffle(q, rng) for q in dedupe_questions(questions)]
    if not questions:
        raise LLMError("The model did not produce any valid quiz questions. Try again.",
                       "invalid_output")
    return Quiz(questions=questions[:count])
