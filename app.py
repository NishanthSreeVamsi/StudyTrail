"""StudyTrail - Streamlit app."""
import hashlib
import os

import streamlit as st

import config
from errors import TutorError
from ingestion.document_parser import parse_document
from ingestion.pdf_classifier import classify_document
from ingestion.pdf_loader import load_pdf
from ingestion.text_extractor import extract_document
from llm.gemini_provider import GeminiProvider
from tutor.chapter_overview import describe_chapter
from ui_agent import render_tutor
from ui_outputs import (render_exercise_solver, render_flashcards, render_printable_pack,
                        render_quiz, render_summary)
from utils.render import safe_md as md

st.set_page_config(page_title="StudyTrail", layout="wide")
st.title("StudyTrail")
st.caption("AI that helps you find your way to learn and prepare. Upload a chapter.")

DOMAINS = ["Science", "Biology", "Physics", "Chemistry", "Mathematics", "Social Studies",
           "Computer Science", "Economics", "Business", "Other"]
KEEP_ACROSS_UPLOADS = {"model", "allow_general"}
with st.sidebar:
    st.header("Settings")
    MODELS = [config.GEMINI_MODEL, "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.1-flash-lite"]
    st.selectbox("Gemini model", list(dict.fromkeys(MODELS)), key="model",
                 help="Free-tier quotas are per model; switch if one hits its daily limit.")
    st.checkbox("Allow outside knowledge (labelled)", key="allow_general",
                help="Off: flashcards, quiz and summary use only the chapter. On: the model may add "
                     "clearly labelled general-knowledge items. The exercise solver always may.")
    has_key = bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
    (st.success if has_key else st.error)(
        "API key found" if has_key else "No GOOGLE_API_KEY set. See README.")

domain = st.selectbox("Domain", DOMAINS)
topic = st.text_input("Specific subject or topic (optional)")
uploaded = st.file_uploader("Upload one PDF", type=["pdf"])


@st.cache_data(show_spinner="Reading PDF (OCR runs only on scanned pages)...", max_entries=3)
def process(data: bytes):
    doc = load_pdf(data)
    try:
        classification = classify_document(doc)
        pages = extract_document(doc, classification)
    finally:
        doc.close()
    return classification, pages


if uploaded:
    data = uploaded.getvalue()
    try:
        classification, pages = process(data)
    except TutorError as exc:
        st.error(str(exc))
        st.stop()

    # New PDF => drop everything generated from the previous one (but keep settings).
    doc_id = hashlib.sha256(data).hexdigest()
    if st.session_state.get("doc_id") != doc_id:
        for key in list(st.session_state.keys()):
            if key not in KEEP_ACROSS_UPLOADS:
                del st.session_state[key]
        st.session_state["doc_id"] = doc_id
    if "parsed" not in st.session_state:       # parse once per upload, not on every widget click
        st.session_state["parsed"] = parse_document(pages)
    parsed = st.session_state["parsed"]

    st.success(f"{classification.document_type.value.title()} PDF - {len(pages)} pages, "
               f"{len(classification.scanned_pages)} OCR'd")

    flagged = [p for p in pages if p.warnings]
    if flagged:
        st.warning("Some pages may have been read unreliably: " + "; ".join(
            f"p. {p.page_number} ({', '.join(p.warnings)})" for p in flagged)
            + ". Content from them may be incomplete or wrong.")
    if parsed.is_truncated(config.MAX_PROMPT_CHARS):
        shown = len(parsed.prompt_pages(config.MAX_PROMPT_CHARS))
        st.warning(f"This document is too long to send in full: only the first {shown} of "
                   f"{len(pages)} pages are used for flashcards, quizzes and summaries. "
                   "Upload a shorter chapter for full coverage.")

    tabs = st.tabs(["Tutor (agent)", "Flashcards", "Quiz", "Summary", "Exercise solver",
                    "Printable pack", "Document details"])
    with tabs[0]:
        render_tutor(parsed, domain, topic)
    with tabs[1]:
        render_flashcards(parsed, domain, topic)
    with tabs[2]:
        render_quiz(parsed, domain, topic)
    with tabs[3]:
        render_summary(parsed, domain, topic)
    with tabs[4]:
        render_exercise_solver(parsed, domain, topic)
    with tabs[5]:
        render_printable_pack(domain, topic, topic.strip() or "StudyTrail study pack")
    with tabs[6]:
        st.dataframe(
            [{"page": p.page_number, "method": p.method.value, "characters": len(p.text),
              "ocr confidence": None if p.ocr_confidence is None else round(p.ocr_confidence, 1)}
             for p in pages],
            width="stretch",
        )
        st.write(f"**Detected structure:** {len(parsed.sections)} sections, "
                 f"{len(parsed.formulas)} formulas, {len(parsed.exercises)} exercises")
        st.dataframe([{"level": s.level, "title": s.title, "pages": f"{s.start_page}-{s.end_page}"}
                      for s in parsed.sections], width="stretch")
        if st.button("Describe this chapter (Gemini)"):
            try:
                with st.spinner("Asking Gemini..."):
                    overview = describe_chapter(
                        parsed, GeminiProvider(model=st.session_state.get("model")), domain, topic)
                st.session_state["overview"] = (overview, (domain, topic))
            except TutorError as exc:
                st.error(str(exc))
        stored = st.session_state.get("overview")
        if stored and stored[1] == (domain, topic):
            overview = stored[0]
            st.subheader(md(overview.title))
            st.write(md(overview.description))
            st.write("**Main topics:** " + md(", ".join(overview.main_topics)))
            for c in overview.key_concepts:
                st.markdown(f"- **{md(c.term)}**" + (f" (p. {c.page})" if c.page else "")
                            + f": {md(c.explanation)}")
            for u in overview.unclear_content:
                st.warning(f"Unclear content: {md(u)}")
        elif stored:
            st.info("The overview was made for a different domain or topic. Describe again to refresh it.")
        for p in pages:
            label = f"Page {p.page_number} ({p.method.value})" + ("  - check this page" if p.warnings else "")
            with st.expander(label):
                st.text(p.text or "(no text)")
