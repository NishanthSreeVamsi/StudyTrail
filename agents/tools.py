"""Agent tools: thin wrappers over the Phase 1 code.

Rules for every tool:
  * return a SMALL JSON-friendly dict (full objects go into ctx.artifacts and the model gets a handle);
  * never raise: expected failures come back as {"error": ...} so the model can adjust and retry;
  * do no new thinking, only call existing, tested functions.
"""
import functools
from typing import Literal

from langchain_core.tools import BaseTool, tool

import config
from agents.context import TutorContext
from agents.review import review
from agents.verifier import verify
from errors import TutorError
from tutor import orchestrator
from tutor.retrieval import rank_pages
from utils.citations import format_pages

MAX_READ_PAGES = 4
MAX_READ_CHARS = 6000


def _kept_note(kept_original: bool) -> dict:
    return {"kept_original": True, "note": "the revision had fewer valid items than the first draft, so the first "
                                           "draft was kept"} if kept_original else {}


def _safe(fn):
    """Turn expected failures into an error observation instead of crashing the agent loop."""
    @functools.wraps(fn)   # keeps the signature and docstring, which LangChain turns into the tool schema
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except TutorError as exc:
            return {"error": str(exc)}
        except ValueError as exc:
            return {"error": f"invalid request: {exc}"}
        except Exception as exc:          # a bug or a library error must not crash the agent loop
            return {"error": f"the tool failed unexpectedly ({type(exc).__name__})"}   # type only: no raw text
    return wrapper


def build_tools(ctx: TutorContext, owner: str = "") -> list[BaseTool]:
    """`owner` tags the artifacts these tools create (the delegation that made them; empty for the top-level agent)."""
    doc = ctx.doc

    @tool
    @_safe
    def get_document_overview() -> dict:
        """Describe the uploaded chapter: page count, detected sections with page ranges, number of
        exercises and formulas, and pages whose text may be unreliable. Call this first for broad requests."""
        return {
            "pages": len(doc.pages),
            "sections": [{"title": s.title, "pages": f"{s.start_page}-{s.end_page}"} for s in doc.sections[:40]],
            "exercises": len(doc.exercises),
            "formulas": len(doc.formulas),
            "unreliable_pages": [p.page_number for p in doc.pages if p.warnings],
            "truncated_for_generation": doc.is_truncated(),
        }

    @tool
    @_safe
    def list_exercises() -> dict:
        """List the exercises detected in the chapter with label, page and the start of their text."""
        items = [{"label": e.label, "page": e.page, "text": e.text[:140]} for e in doc.exercises[:40]]
        return {"exercises": items, "total": len(doc.exercises)}

    @tool
    @_safe
    def search_pages(query: str, top_k: int = 5) -> dict:
        """Find the pages most relevant to a topic or question by keyword overlap. Returns page numbers with a
        short snippet. Use read_pages afterwards to read them in full before answering from them."""
        top_k = max(1, min(int(top_k), 8))
        ranked = rank_pages(doc, query)[:top_k]
        by_page = {p.page_number: p for p in doc.pages}
        return {"matches": [{"page": n, "score": round(s, 3), "snippet": by_page[n].text[:160].replace("\n", " ")}
                            for s, n in ranked]} if ranked else {"matches": [], "note": "no page matched; try other words"}

    @tool
    @_safe
    def read_pages(start_page: int, end_page: int | None = None) -> dict:
        """Read the full text of pages start_page..end_page (at most 4 pages at a time). Pages with extraction
        warnings are marked. Answers about the document must be based on text read with this tool."""
        end_page = end_page or start_page
        if start_page > end_page or end_page - start_page + 1 > MAX_READ_PAGES:
            raise ValueError(f"read at most {MAX_READ_PAGES} pages at a time, with start_page <= end_page")
        wanted = [p for p in doc.pages if start_page <= p.page_number <= end_page]
        if not wanted:
            raise ValueError(f"no such pages; the document has pages 1-{len(doc.pages)}")
        text = "\n".join(doc.render_page(p) for p in wanted)
        return {"pages": format_pages([p.page_number for p in wanted]), "text": text[:MAX_READ_CHARS],
                "cut_off": len(text) > MAX_READ_CHARS}

    def topic_with(focus: str) -> str:
        focus = " ".join(focus.split())[:200]          # one short line; it goes into the generator's prompt
        return f"{ctx.topic}; focus especially on: {focus}" if focus and ctx.topic else (
            f"focus especially on: {focus}" if focus else ctx.topic)

    @tool
    @_safe
    def generate_flashcards(count: int = 10, focus: str = "", replaces: str = "") -> dict:
        """Create study flashcards from the chapter (5 to 30). Returns a handle for the result and a short preview.
        To REVISE an earlier result, pass focus (the topics or sections it missed) and replaces (its artifact id)."""
        n = max(5, min(int(count), 30))
        result = orchestrator.run("flashcards", doc, ctx.provider, ctx.domain, topic_with(focus),
                                  count=n, allow_general=ctx.allow_general)
        aid, kept = ctx.store_revision("flashcards", result.cards, replaces, requested=n, focus=focus, owner=owner)
        cards = ctx.artifacts[aid]
        return {"artifact_id": aid, "count": len(cards), "preview": [c.question for c in cards[:3]],
                **_kept_note(kept)}

    @tool
    @_safe
    def generate_quiz(count: int = 8, difficulty: Literal["easy", "medium", "hard"] = "medium",
                      focus: str = "", replaces: str = "") -> dict:
        """Create a multiple-choice quiz from the chapter (5 to 20 questions) at a difficulty level.
        To REVISE an earlier result, pass focus (the topics or sections it missed) and replaces (its artifact id)."""
        n = max(5, min(int(count), 20))
        result = orchestrator.run("quiz", doc, ctx.provider, ctx.domain, topic_with(focus),
                                  count=n, difficulty=difficulty, allow_general=ctx.allow_general)
        aid, kept = ctx.store_revision("quiz", result.questions, replaces, requested=n, focus=focus, owner=owner)
        questions = ctx.artifacts[aid]
        return {"artifact_id": aid, "count": len(questions), "difficulty": difficulty,
                "preview": [q.question for q in questions[:2]], **_kept_note(kept)}

    @tool
    @_safe
    def generate_summary(level: Literal["quick", "detailed", "exam"] = "quick", focus: str = "",
                         replaces: str = "") -> dict:
        """Summarise the chapter at one of three levels: quick revision, detailed, or exam preparation.
        To REVISE an earlier result, pass focus (the topics or sections it missed) and replaces (its artifact id)."""
        from schemas.models import SummaryLevel
        result = orchestrator.run("summary", doc, ctx.provider, ctx.domain, topic_with(focus),
                                  level=SummaryLevel(level), allow_general=ctx.allow_general)
        aid, kept = ctx.store_revision("summary", result, replaces, focus=focus, owner=owner)
        summary = ctx.artifacts[aid]
        return {"artifact_id": aid, "level": level, "title": summary.title,
                "sections": [s.heading for s in summary.sections[:8]], **_kept_note(kept)}

    @tool
    @_safe
    def review_artifact(artifact_id: str) -> dict:
        """Check a generated flashcard set, quiz or summary: how many items survived validation, which pages and
        sections it covers, how much comes from outside the chapter. Free (no model call). If ok is false, the
        issues say what to fix; revise at most once by regenerating with focus and replaces, but only when
        revision_can_help is true (false means no item cites a valid page, which regenerating cannot fix)."""
        obj = ctx.artifacts.get(artifact_id)
        if obj is None or artifact_id.split("-")[0] not in ("flashcards", "quiz", "summary"):
            raise ValueError(f"no reviewable artifact '{artifact_id}'; known: {', '.join(ctx.artifacts) or 'none'}")
        verdict = review(obj, doc, ctx.meta.get(artifact_id, {}).get("requested"))
        return {"artifact_id": artifact_id, **verdict}

    @tool
    @_safe
    def verify_artifact(artifact_id: str) -> dict:
        """Check a flashcard set, quiz or summary against the chapter with a second model call: is each item supported
        by its cited pages, are labels and quiz answer keys right, are numbers consistent. Use only when the user asks
        for the material to be verified. Returns a verdict (pass, revise, fail or unverified), flagged item ids and a
        revise_focus to pass to the generator with replaces. "unverified" means the check could not be completed:
        the material is NOT verified. At most two checks per request."""
        obj = ctx.artifacts.get(artifact_id)
        if obj is None or artifact_id.split("-")[0] not in ("flashcards", "quiz", "summary"):
            raise ValueError(f"no verifiable artifact '{artifact_id}'; known: {', '.join(ctx.artifacts) or 'none'}")
        if not ctx.reserve_verification(config.MAX_VERIFY_ROUNDS):          # atomic: parallel calls cannot both pass
            raise ValueError("verification limit for this request reached; report the last result as it is")
        meta = ctx.meta.get(artifact_id, {})
        request = f"{meta.get('requested', '')} items" + (f"; topic: {ctx.topic}" if ctx.topic else "")
        return {"artifact_id": artifact_id,
                **verify(obj, doc, ctx.reviewer, ctx.domain, request, ctx.allow_general)}

    @tool
    @_safe
    def solve_exercise(exercise_text: str, page: int | None = None) -> dict:
        """Solve one exercise step by step. Pass the exact exercise text (use list_exercises to find it) and its
        page if known. If the question is unclear the result says what is missing instead of guessing."""
        sol = orchestrator.run("exercise", doc, ctx.provider, ctx.domain, ctx.topic,
                               exercise_text=exercise_text, page=page)
        aid = ctx.store("solution", sol, owner=owner)
        out = {"artifact_id": aid, "understood": sol.understood, "grounding": sol.overall_source.value,
               "uses_outside_knowledge": sol.uses_external_knowledge}
        if sol.understood:
            out.update(final_answer=sol.final_answer, steps=len(sol.steps))
        else:
            out["clarification_needed"] = sol.clarification_needed
        return out

    return [get_document_overview, list_exercises, search_pages, read_pages,
            generate_flashcards, generate_quiz, generate_summary, solve_exercise, review_artifact, verify_artifact]
