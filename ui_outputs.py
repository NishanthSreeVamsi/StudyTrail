"""Streamlit renderers for the learning outputs. UI only; generation lives in tutor/."""
import streamlit as st

from errors import TutorError
from llm.gemini_provider import GeminiProvider
from schemas.models import SourceLabel, SummaryLevel
from tutor import orchestrator
from utils.citations import format_pages, source_badge
from utils.printable import build_pack_html
from utils.render import safe_md as md


def _generate(output: str, parsed, domain: str, topic: str, **options):
    try:
        with st.spinner("Generating with Gemini..."):
            llm = GeminiProvider(model=st.session_state.get("model"))
            if output != "exercise":
                options["allow_general"] = bool(st.session_state.get("allow_general"))
            return orchestrator.run(output, parsed, llm, domain, topic, **options)
    except TutorError as exc:
        st.error(str(exc))
        return None


def _sig(domain: str, topic: str) -> tuple:
    """What a result was generated for. If it no longer matches, the result is stale."""
    return (domain, topic, bool(st.session_state.get("allow_general")))


def _fresh(key: str, domain: str, topic: str):
    """Stored result for `key`, or None if absent or generated under different settings."""
    entry = st.session_state.get(key)
    if not entry:
        return None
    if entry["sig"] != _sig(domain, topic):
        st.info("These results were made with a different domain, topic or outside-knowledge "
                "setting. Generate again to refresh them.")
        return None
    return entry["data"]


def _store(key: str, data, domain: str, topic: str):
    st.session_state[key] = {"sig": _sig(domain, topic), "data": data}


# ---------------------------------------------------------------- flashcards
def _mark(i: int, value: str):
    st.session_state["card_status"][i] = value


def render_flashcards(parsed, domain: str, topic: str):
    count = st.slider("Number of cards", 5, 30, 15)
    language = st.selectbox("Card language", ["English", "Telugu", "Hindi"])
    if st.button("Generate flashcards"):
        result = _generate("flashcards", parsed, domain, topic, count=count, language=language)
        if result:
            _store("cards", result.cards, domain, topic)
            st.session_state["card_status"] = {}
    cards = _fresh("cards", domain, topic)
    if not cards:
        return
    status = st.session_state.setdefault("card_status", {})
    known = sum(1 for v in status.values() if v == "known")
    revise = sum(1 for v in status.values() if v == "revise")
    st.write(f"**{len(cards)} cards** · known: {known} · need revision: {revise}")
    for i, c in enumerate(cards):
        warn = "" if c.source == SourceLabel.FROM_PDF else "⚠️ "
        with st.expander(f"{warn}{i + 1}. {md(c.question)}"):   # stable label: state changes don't collapse it
            st.write(md(c.answer))
            st.caption(f"{c.card_type.value} · {source_badge(c.source, c.pages)}")
            cur = {"known": "Marked: known", "revise": "Marked: needs revision"}.get(status.get(i))
            if cur:
                st.caption(cur)
            a, b, _ = st.columns([1, 1, 4])
            a.button("Known", key=f"known{i}", on_click=_mark, args=(i, "known"))
            b.button("Needs revision", key=f"revise{i}", on_click=_mark, args=(i, "revise"))


# ---------------------------------------------------------------- quiz
def render_quiz(parsed, domain: str, topic: str):
    c1, c2 = st.columns(2)
    count = c1.slider("Questions", 5, 20, 10)
    difficulty = c2.select_slider("Difficulty", ["easy", "medium", "hard"], value="medium")
    if st.button("Generate quiz"):
        result = _generate("quiz", parsed, domain, topic, count=count, difficulty=difficulty)
        if result:
            _store("quiz", result.questions, domain, topic)
            st.session_state["quiz_gen"] = st.session_state.get("quiz_gen", 0) + 1  # never reset
            st.session_state["quiz_round"] = 0
            st.session_state["quiz_submitted"] = False
    quiz = _fresh("quiz", domain, topic)
    if not quiz:
        return
    key_base = f"q{st.session_state['quiz_gen']}_{st.session_state['quiz_round']}"
    submitted = st.session_state["quiz_submitted"]
    answers = {}
    for i, q in enumerate(quiz):
        st.markdown(f"**{i + 1}. {md(q.question)}**")
        answers[i] = st.radio("Answer", range(len(q.options)), index=None, key=f"{key_base}_{i}",
                              format_func=lambda k, q=q: f"{'ABCD'[k]}. {md(q.options[k])}",
                              disabled=submitted, label_visibility="collapsed")
        if submitted:
            ok = answers[i] == q.correct_index
            if ok:
                st.success("Correct")
            else:
                st.error(f"Incorrect. Correct answer: {'ABCD'[q.correct_index]}. "
                         f"{md(q.options[q.correct_index])}")
            st.write(md(q.explanation))
            for k, why in enumerate(q.option_explanations):
                st.caption(f"{'ABCD'[k]}: {md(why)}")
            st.caption(source_badge(q.source, q.pages))
    if not submitted:
        unanswered = sum(a is None for a in answers.values())
        if unanswered:
            st.caption(f"{unanswered} question(s) not answered yet; they will count as incorrect.")
        if st.button("Submit answers"):
            st.session_state["quiz_submitted"] = True
            st.rerun()
    else:
        score = sum(answers[i] == q.correct_index for i, q in enumerate(quiz))
        pct = round(100 * score / len(quiz))
        verdict = "Strong" if pct >= 80 else "Fair - review the explanations" if pct >= 50 else "Needs more study"
        st.subheader(f"Score: {score}/{len(quiz)} ({pct}%) · {verdict}")
        if st.button("Retry quiz"):
            st.session_state["quiz_round"] += 1
            st.session_state["quiz_submitted"] = False
            st.rerun()


# ---------------------------------------------------------------- summary
def render_summary(parsed, domain: str, topic: str):
    labels = {"Quick revision": SummaryLevel.QUICK, "Detailed summary": SummaryLevel.DETAILED,
              "Exam preparation": SummaryLevel.EXAM}
    choice = st.radio("Level", list(labels), horizontal=True)
    if st.button("Generate summary"):
        result = _generate("summary", parsed, domain, topic, level=labels[choice])
        if result:
            _store("summary", result, domain, topic)
    s = _fresh("summary", domain, topic)
    if s:
        show_summary(s)


def show_summary(s):
    """Display a Summary (also used by the Tutor tab)."""
    st.subheader(md(s.title))
    for sec in s.sections:
        st.markdown(f"#### {md(sec.heading)}")
        for point in sec.points:
            st.markdown(f"- {md(point)}")
        st.caption(source_badge(sec.source, sec.pages))
    if s.key_formulas:
        st.markdown("#### Key formulas")
        for f in s.key_formulas:
            st.markdown(f"- `{f.formula}` — {md(f.meaning)}")
            st.caption(source_badge(f.source, [f.page] if f.page else []))
    if s.likely_exam_topics:
        st.markdown("#### Likely exam topics")
        st.caption("Suggested by the model from the chapter's emphasis; not stated in the PDF.")
        for t in s.likely_exam_topics:
            st.markdown(f"- {md(t)}")
    if s.caveats:
        st.markdown("#### Noted in the chapter")
        for c in s.caveats:
            st.warning(md(c))


# ---------------------------------------------------------------- printable pack
def render_printable_pack(domain: str, topic: str, title: str):
    cards = _fresh("cards", domain, topic)
    quiz = _fresh("quiz", domain, topic)
    summary = _fresh("summary", domain, topic)
    st.write("Collects what you have already generated into one page to print or save as PDF. "
             "Generate flashcards, a quiz and a summary in their tabs first.")
    st.caption(f"Available now: flashcards {'yes' if cards else 'no'} · quiz {'yes' if quiz else 'no'} "
               f"· summary {'yes' if summary else 'no'}")
    key = st.checkbox("Include the answer key (separate page at the end)", value=True)
    if not (cards or quiz or summary):
        st.info("Nothing to print yet.")
        return
    html = build_pack_html(title, summary=summary, cards=cards, quiz=quiz, include_answer_key=key)
    st.download_button("Download printable pack (HTML)", html, file_name="studytrail-pack.html",
                       mime="text/html")
    st.caption("Open the downloaded file in a browser, then use Print or Save as PDF.")


# ---------------------------------------------------------------- exercise solver
def render_exercise_solver(parsed, domain: str, topic: str):
    ex = parsed.exercises
    mode = st.radio("Pick an exercise by", ["Detected list", "Page number"], horizontal=True)
    page, prefill, sel_key = None, "", "none"
    if mode == "Detected list":
        if not ex:
            st.info("No exercises were detected automatically. Switch to 'Page number' and edit the text.")
        else:
            i = st.selectbox("Exercise", range(len(ex)),
                             format_func=lambda k: f"{ex[k].label} (p. {ex[k].page}): {ex[k].text[:70]}")
            page, prefill, sel_key = ex[i].page, ex[i].text, f"list{i}"
    else:
        nums = [p.page_number for p in parsed.pages]
        page = st.number_input("Page", min_value=min(nums), max_value=max(nums), value=min(nums), step=1)
        on_page = [e for e in ex if e.page == page]
        sel_key = f"page{page}"
        if on_page:
            prefill = "\n\n".join(f"{e.label}. {e.text}" for e in on_page)
            st.caption(f"{len(on_page)} detected exercise(s) on this page; edit to keep just the one you want.")
        else:
            prefill = parsed.page_text(int(page))
            st.caption("No exercise detected on this page; the page text is shown. Trim it to the question.")

    if page is not None:
        pc = next(p for p in parsed.pages if p.page_number == page)
        if pc.warnings:
            st.warning(f"This page was read with problems: {'; '.join(pc.warnings)}. "
                       "Please check the question below carefully before solving.")
    text = st.text_area("Recognised question - confirm or correct it", prefill, height=150,
                        key=f"ex_text_{sel_key}")

    if st.button("Solve step by step", disabled=not text.strip()):
        result = _generate("exercise", parsed, domain, topic, exercise_text=text,
                           page=int(page) if page is not None else None)
        if result:
            st.session_state["solution"] = {"for": (sel_key, text.strip()), "data": result}
    entry = st.session_state.get("solution")
    if not entry:
        return
    if entry["for"] != (sel_key, text.strip()):
        st.info("The solution shown earlier was for a different question. Press 'Solve' to solve this one.")
        return
    show_solution(entry["data"])


def show_solution(sol):
    """Display an ExerciseSolution (also used by the Tutor tab)."""
    st.markdown(f"### Solution ({sol.exercise_type.value})")
    st.markdown(f"**Question as understood:** {md(sol.question)}")
    if not sol.understood:
        st.warning(f"I can't solve this reliably yet: {md(sol.clarification_needed)}")
        return
    if sol.overall_source != SourceLabel.FROM_PDF:
        st.warning("Parts of this solution are not supported by the PDF (outside knowledge or unclear "
                   "text). Check the steps marked below.")
    if sol.concepts:
        st.markdown("**Concepts and methods used**")
        for c in sol.concepts:
            st.markdown(f"- **{md(c.name)}**: {md(c.explanation)}  \n  _{source_badge(c.source, c.pages)}_")
    st.markdown("**Steps**")
    for s in sol.steps:
        flag = "" if s.source == SourceLabel.FROM_PDF else "⚠️ "
        st.markdown(f"{s.number}. {flag}{md(s.description)}")
        if s.calculation:
            st.code(s.calculation, language=None)
        st.caption(source_badge(s.source, s.pages))
    if sol.code:
        st.markdown("**Code**")
        st.write(md(sol.code.approach))
        st.code(sol.code.code, language=sol.code.language.lower())
        if sol.code.sample_input:
            st.markdown("Sample input")
            st.code(sol.code.sample_input, language=None)
        if sol.code.sample_output:
            st.markdown("Sample output")
            st.code(sol.code.sample_output, language=None)
    if sol.final_answer:
        st.success(f"**Answer:** {md(sol.final_answer)}")
        st.caption(f"Answer grounding: {source_badge(sol.overall_source, [])}")
    if sol.references:
        st.markdown("**Relevant sections:** " + "; ".join(
            f"{md(r.section_title)} ({format_pages(r.pages)})" for r in sol.references))
    if sol.uses_external_knowledge:
        st.info("Part of this solution uses knowledge from outside the uploaded PDF: "
                + "; ".join(md(n) for n in (sol.external_notes or ["see steps marked 'General knowledge'"])))
    st.caption("Numerical results are not independently verified. Check them before relying on them.")


# ---------------------------------------------------------------- shared with the Tutor (agent) tab
def show_flashcards(cards):
    """Read-only list of flashcards."""
    for i, c in enumerate(cards):
        warn = "" if c.source == SourceLabel.FROM_PDF else "⚠️ "
        with st.expander(f"{warn}{i + 1}. {md(c.question)}"):
            st.write(md(c.answer))
            st.caption(f"{c.card_type.value} · {source_badge(c.source, c.pages)}")


def show_quiz(questions):
    """Read-only quiz preview with the answers inside expanders. Use 'Open in Quiz tab' to take it."""
    for i, q in enumerate(questions):
        with st.expander(f"{i + 1}. {md(q.question)}"):
            for k, opt in enumerate(q.options):
                st.markdown(f"- **{'ABCD'[k]}.** {md(opt)}" + ("  ✅" if k == q.correct_index else ""))
            st.write(md(q.explanation))
            st.caption(source_badge(q.source, q.pages))


def adopt_artifact(kind: str, obj, domain: str, topic: str):
    """Hand an agent-made result to the matching Phase 1 tab so it can be used interactively there."""
    if kind == "flashcards":
        _store("cards", obj, domain, topic)
        st.session_state["card_status"] = {}
    elif kind == "quiz":
        _store("quiz", obj, domain, topic)
        st.session_state["quiz_gen"] = st.session_state.get("quiz_gen", 0) + 1
        st.session_state["quiz_round"] = 0
        st.session_state["quiz_submitted"] = False
    elif kind == "summary":
        _store("summary", obj, domain, topic)
