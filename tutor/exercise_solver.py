from typing import Optional

import config
from llm.provider import LLMProvider
from schemas.models import ExerciseSolution, ParsedDocument, SourceLabel
from tutor.common import fence, grounding_rules, topic_block
from tutor.retrieval import retrieve_context
from utils.validation import apply_grounding

# Solving legitimately needs outside knowledge (constants, standard methods), so it is allowed here
# but must be labelled.
SOLVER_RULES = grounding_rules(allow_general=True) + """

Exercise-solving rules:
- First decide whether the question is solvable as written. If it is illegible, truncated, or lacks
  data you need (a value, a figure you cannot see, a missing part), set understood=false, explain in
  clarification_needed what is missing, and do NOT guess or invent values.
- Solve step by step. Each step says what is done and why; put the formula substitution and arithmetic
  in `calculation`, keeping units on every quantity.
- For maths/science: state the formula used, show intermediate values, check units and sanity of the result.
- For programming: give working code, explain the approach, and show a sample input and its exact output.
- List the concepts and methods used, and the chapter sections they come from (references).
- Methods or facts that come from the chapter get source=from_pdf with page numbers. Anything you bring
  from outside the chapter gets source=general_knowledge, and is described in external_notes.
- Do not claim the chapter says something it does not."""


def _resolve_references(sol: ExerciseSolution, doc: ParsedDocument, shown: set[int]) -> None:
    """Keep only references that point at real sections: an exact title match, or, if the model
    paraphrased the title, the section that actually contains the cited page."""
    by_title = {s.title.lower().strip(): s for s in doc.sections}
    resolved = []
    for ref in sol.references:
        pages = sorted({p for p in ref.pages if p in shown})
        if not pages:
            continue
        section = by_title.get(ref.section_title.lower().strip())
        if section is None:
            section = next((s for s in doc.sections if s.start_page <= pages[0] <= s.end_page), None)
        if section is None:
            continue
        ref.section_title, ref.pages = section.title, pages
        resolved.append(ref)
    sol.references = resolved


def solve_exercise(doc: ParsedDocument, llm: LLMProvider, domain: str, topic: str = "",
                   exercise_text: str = "", page: Optional[int] = None,
                   thinking: str | None = None) -> ExerciseSolution:
    text = exercise_text.strip()
    if not text:
        raise ValueError("Exercise text is empty.")
    context, pages_used = retrieve_context(doc, text, page, config.SOLVER_CONTEXT_CHARS)
    prompt = (
        f"Domain: {domain}\n{topic_block(topic)}\n"
        f"Exercise appears on page: {page if page else 'unknown'}\n\n"
        f"Exercise (as confirmed by the student):\n{fence(text, 'exercise')}\n\n"
        f"Relevant chapter text (pages {pages_used}):\n{fence(context)}\n\n"
        "Solve the exercise following the rules."
    )
    sol = llm.generate_structured(SOLVER_RULES, prompt, ExerciseSolution,
                                  thinking=thinking or config.THINKING_SOLVER)

    shown = set(pages_used)   # validate against what the model saw, not the whole file
    for item in [*sol.concepts, *sol.steps]:
        apply_grounding(item, shown)
    _resolve_references(sol, doc, shown)

    # Derive this from the labels instead of trusting the model's own flag.
    sol.uses_external_knowledge = bool(sol.external_notes) or any(
        i.source == SourceLabel.GENERAL_KNOWLEDGE for i in [*sol.concepts, *sol.steps]
    )
    if not sol.understood:
        sol.steps, sol.final_answer, sol.code = [], None, None
        if not sol.clarification_needed:
            sol.clarification_needed = "The question could not be understood. Please check or retype it."
    return sol
