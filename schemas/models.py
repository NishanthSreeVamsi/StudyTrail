from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class PageType(str, Enum):
    DIGITAL = "digital"   # usable embedded text
    SCANNED = "scanned"   # image-based, needs OCR
    BLANK = "blank"       # no text and no meaningful image


class DocumentType(str, Enum):
    DIGITAL = "digital"
    SCANNED = "scanned"
    MIXED = "mixed"


class PageClassification(BaseModel):
    page_number: int       # 1-based, matches the PDF viewer
    page_type: PageType
    text_chars: int
    image_coverage: float  # 0.0 - 1.0
    error: str | None = None  # set if the page could not even be inspected


class ExtractionMethod(str, Enum):
    EMBEDDED = "embedded"
    OCR = "ocr"
    NONE = "none"


class PageContent(BaseModel):
    page_number: int
    text: str
    method: ExtractionMethod
    ocr_confidence: float | None = None  # mean Tesseract word confidence, 0-100
    warnings: list[str] = Field(default_factory=list)  # extraction-quality problems


class DocumentClassification(BaseModel):
    document_type: DocumentType
    pages: list[PageClassification]

    @property
    def scanned_pages(self) -> list[int]:
        return [p.page_number for p in self.pages if p.page_type == PageType.SCANNED]


# ---- Day 2: document understanding (heuristic structure) ----

class Section(BaseModel):
    title: str
    level: int            # 1 = top level
    start_page: int
    end_page: int
    text: str


class Formula(BaseModel):
    text: str
    page: int


class Exercise(BaseModel):
    label: str            # e.g. "Exercise 3.2" or "4"
    text: str
    page: int


class ParsedDocument(BaseModel):
    pages: list[PageContent]
    sections: list[Section]
    formulas: list[Formula]
    exercises: list[Exercise]

    def page_text(self, page_number: int) -> str:
        return next((p.text for p in self.pages if p.page_number == page_number), "")

    @staticmethod
    def render_page(p: PageContent) -> str:
        """One page as the LLM sees it: [Page N] marker, extraction warnings, text."""
        note = f" (extraction warning: {'; '.join(p.warnings)})" if p.warnings else ""
        return f"[Page {p.page_number}]{note}\n{p.text}\n"

    def prompt_pages(self, max_chars: int = 300_000) -> list[int]:
        """Page numbers that fit in the prompt budget, in order. Grounding must validate
        citations against THIS set, not against every page of the file."""
        shown, used = [], 0
        for p in self.pages:
            size = len(self.render_page(p))
            if used + size > max_chars:
                break
            shown.append(p.page_number)
            used += size
        return shown

    def is_truncated(self, max_chars: int = 300_000) -> bool:
        return len(self.prompt_pages(max_chars)) < len(self.pages)

    def as_prompt_text(self, max_chars: int = 300_000) -> str:
        """Document with [Page N] markers so the LLM can cite pages; truncated at the budget."""
        shown = set(self.prompt_pages(max_chars))
        out = [self.render_page(p) for p in self.pages if p.page_number in shown]
        if len(shown) < len(self.pages):
            first_missing = next(p.page_number for p in self.pages if p.page_number not in shown)
            out.append(f"[Document truncated before page {first_missing}]")
        return "\n".join(out)


# ---- Day 2: LLM structured output ----

class KeyConcept(BaseModel):
    term: str
    explanation: str = Field(description="One or two sentences, using the source's terminology")
    page: int | None = Field(default=None, description="Page where the concept is introduced")


class ChapterOverview(BaseModel):
    title: str
    description: str = Field(description="2-4 sentence description of what the chapter covers")
    main_topics: list[str]
    key_concepts: list[KeyConcept]
    unclear_content: list[str] = Field(
        default_factory=list,
        description="Passages that look illegible, garbled or incomplete, with page numbers",
    )


# ---- Day 3: learning outputs ----

class SourceLabel(str, Enum):
    FROM_PDF = "from_pdf"                      # supported by extracted document text
    GENERAL_KNOWLEDGE = "general_knowledge"    # added by the model, not in the document
    UNCERTAIN = "uncertain"                    # evidence missing, unclear or illegible


class CardType(str, Enum):
    DEFINITION = "definition"
    EXPLANATION = "explanation"
    COMPARISON = "comparison"
    FORMULA = "formula"
    FACT = "fact"


class Flashcard(BaseModel):
    question: str
    answer: str
    card_type: CardType
    pages: list[int] = Field(description="PDF page numbers that support this card")
    source: SourceLabel


class FlashcardSet(BaseModel):
    cards: list[Flashcard]


class MCQ(BaseModel):
    question: str
    options: list[str] = Field(description="Exactly four answer options")
    correct_index: int = Field(description="0-based index of the single correct option")
    explanation: str = Field(description="Why the correct answer is correct")
    option_explanations: list[str] = Field(
        description="Four strings, one per option in the same order: why it is correct or incorrect"
    )
    pages: list[int]
    source: SourceLabel


class Quiz(BaseModel):
    questions: list[MCQ]


class SummaryLevel(str, Enum):
    QUICK = "quick"
    DETAILED = "detailed"
    EXAM = "exam"


class SummarySection(BaseModel):
    heading: str
    points: list[str]
    pages: list[int]
    source: SourceLabel


class SummaryFormula(BaseModel):
    formula: str
    meaning: str
    page: int | None = None
    source: SourceLabel = SourceLabel.FROM_PDF


class Summary(BaseModel):
    level: SummaryLevel
    title: str
    sections: list[SummarySection]
    key_formulas: list[SummaryFormula] = Field(default_factory=list)
    likely_exam_topics: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(
        default_factory=list,
        description="Qualifications, exceptions or unclear passages stated in the chapter itself. "
                    "Never outside facts or comparisons with other sources",
    )


# ---- Phase 3: model-based verifier (what the model returns; code validates it and decides the verdict) ----

FindingType = Literal[
    "unsupported", "partially_supported", "dropped_qualification", "wrong_label", "wrong_answer",
    "ambiguous", "leaked_answer", "duplicate", "vague", "chapter_may_be_wrong", "uncertain",
]


class ItemResult(BaseModel):
    item_id: str
    status: Literal["ok", "flagged"]


class ReviewFinding(BaseModel):
    item_id: str
    type: FindingType
    page: int | None = Field(default=None, description="Page the evidence comes from; null if none")
    supported_on_page: int | None = Field(default=None, description="Page that really supports the claim, if different")
    evidence: str | None = Field(default=None, max_length=120, description="Short phrase from the chapter, or null")
    fix_hint: str = Field(max_length=200)


class NumericCheck(BaseModel):
    item_id: str
    expression: str = Field(max_length=120, description="Arithmetic only, e.g. 100/5")
    claimed_value: str = Field(max_length=40)
    unit: str | None = None


class ReviewOutput(BaseModel):
    item_results: list[ItemResult] = Field(default_factory=list)
    findings: list[ReviewFinding] = Field(default_factory=list)
    numeric_checks: list[NumericCheck] = Field(default_factory=list)
    uncovered_sections: list[str] = Field(default_factory=list)


# ---- Day 4: exercise solver ----

class ExerciseType(str, Enum):
    MATH = "math"
    PROGRAMMING = "programming"
    CONCEPTUAL = "conceptual"


class ConceptUsed(BaseModel):
    name: str
    explanation: str
    pages: list[int]
    source: SourceLabel


class SolutionStep(BaseModel):
    number: int
    description: str = Field(description="What is done in this step and why")
    calculation: str | None = Field(
        default=None, description="Formula substitution / arithmetic with units, if any"
    )
    pages: list[int]
    source: SourceLabel


class CodeSolution(BaseModel):
    language: str
    code: str
    approach: str
    sample_input: str | None = None
    sample_output: str | None = None


class SectionReference(BaseModel):
    section_title: str
    pages: list[int]


class ExerciseSolution(BaseModel):
    exercise_type: ExerciseType
    question: str = Field(description="The exercise as understood, restated")
    understood: bool = Field(
        description="False if the question is illegible, incomplete or missing data needed to solve it"
    )
    clarification_needed: str | None = Field(
        default=None, description="If understood is false: what the user should clarify or re-enter"
    )
    concepts: list[ConceptUsed] = Field(default_factory=list)
    steps: list[SolutionStep] = Field(default_factory=list)
    final_answer: str | None = None
    code: CodeSolution | None = None
    references: list[SectionReference] = Field(default_factory=list)
    uses_external_knowledge: bool = False
    external_notes: list[str] = Field(
        default_factory=list, description="What came from outside the document, and why it was needed"
    )

    @property
    def overall_source(self) -> "SourceLabel":
        """Weakest source among the steps: the final answer is only as grounded as its steps."""
        labels = {s.source for s in self.steps}
        if SourceLabel.UNCERTAIN in labels:
            return SourceLabel.UNCERTAIN
        # The model's own external_notes count too: it can label every step from_pdf and still admit,
        # in the notes, that it used a constant or method the chapter does not give.
        if SourceLabel.GENERAL_KNOWLEDGE in labels or not labels or self.external_notes:
            return SourceLabel.GENERAL_KNOWLEDGE
        return SourceLabel.FROM_PDF
