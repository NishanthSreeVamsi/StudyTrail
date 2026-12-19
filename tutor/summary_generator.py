import config
from llm.provider import LLMProvider
from schemas.models import ParsedDocument, SourceLabel, Summary, SummaryLevel
from tutor.common import context_block, grounding_rules
from utils.validation import apply_grounding, apply_single_page, valid_page_set

LEVEL_INSTRUCTIONS = {
    SummaryLevel.QUICK: (
        "Quick revision summary: only the essential points and key definitions, as short bullets, "
        "in the order the chapter presents them. Aim for one page of reading."
    ),
    SummaryLevel.DETAILED: (
        "Detailed summary: structured coverage of the whole chapter. Follow the chapter's own "
        "section structure, one summary section per chapter section, covering every substantive "
        "idea, with explanations and examples where the chapter gives them."
    ),
    SummaryLevel.EXAM: (
        "Exam-preparation summary: important concepts, key formulas (in key_formulas, with what each "
        "means, its page and a source label), comparisons between related ideas, and likely "
        "examination topics (likely_exam_topics). Mark which parts are most testable."
    ),
}


def generate_summary(doc: ParsedDocument, llm: LLMProvider, domain: str, topic: str = "",
                     level: SummaryLevel = SummaryLevel.QUICK, allow_general: bool = False,
                     thinking: str | None = None) -> Summary:
    prompt = (
        f"{context_block(doc, domain, topic)}\n\n"
        f"Task: {LEVEL_INSTRUCTIONS[level]}\n"
        f"Set level to \"{level.value}\". Put any qualifications, exceptions or unclear source "
        "passages that the chapter itself contains in caveats instead of omitting them."
    )
    summary = llm.generate_structured(
        grounding_rules(allow_general), prompt, Summary,
        thinking=thinking or config.THINKING_GENERATORS)
    summary.level = level
    valid = valid_page_set(doc)
    sections = []
    for section in summary.sections:
        if section.source == SourceLabel.GENERAL_KNOWLEDGE and not allow_general:
            continue
        apply_grounding(section, valid)
        sections.append(section)
    summary.sections = sections
    summary.key_formulas = [f for f in summary.key_formulas
                            if allow_general or f.source != SourceLabel.GENERAL_KNOWLEDGE]
    for f in summary.key_formulas:
        apply_single_page(f, valid)
    return summary
