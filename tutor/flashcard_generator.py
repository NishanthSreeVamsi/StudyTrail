import config
from llm.provider import LLMProvider
from schemas.models import FlashcardSet, ParsedDocument, SourceLabel
from tutor.common import context_block, grounding_rules
from utils.validation import apply_grounding, dedupe_flashcards, valid_page_set


def generate_flashcards(doc: ParsedDocument, llm: LLMProvider, domain: str, topic: str = "",
                        count: int = 15, allow_general: bool = False,
                        thinking: str | None = None, language: str = "English") -> FlashcardSet:
    prompt = (
        f"{context_block(doc, domain, topic)}\n\n"
        f"Task: create about {count + 5} flashcards (question on the front, answer on the back) "
        "covering the most important concepts and facts. Mix card types: definitions, explanations, "
        "comparisons and formulas (state what each symbol means and any units). Each card must test "
        "a different idea; do not repeat or rephrase a card. Keep answers concise but complete, "
        "using the chapter's terminology."
    )
    if language != "English":
        prompt += (f" Write every question and answer in simple {language} that a school student understands. "
                   "Keep formulas, symbols and units unchanged, and give a key technical term in English in "
                   "brackets the first time it appears. Page numbers and source labels stay as specified.")
    result = llm.generate_structured(
        grounding_rules(allow_general), prompt, FlashcardSet,
        thinking=thinking or config.THINKING_GENERATORS)
    valid = valid_page_set(doc)
    cards = []
    for card in result.cards:
        if card.source == SourceLabel.GENERAL_KNOWLEDGE and not allow_general:
            continue
        apply_grounding(card, valid)
        if card.question.strip() and card.answer.strip():
            cards.append(card)
    return FlashcardSet(cards=dedupe_flashcards(cards)[:count])
