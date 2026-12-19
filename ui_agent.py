"""Tutor tab: free-text requests handled by the agent (Phase 2). UI only; the agent lives in agents/."""
import streamlit as st

import config
import ui_outputs as out
from agents.context import AgentLimits, TutorContext
from agents.orchestrator import TraceStep, build_agent, make_chat_model, run_request
from llm.gemini_provider import GeminiProvider
from utils.render import safe_md as md

EXAMPLES = [
    "Make 8 flashcards and a 5-question quiz",
    "What does the chapter say about acceleration?",
    "Solve the first exercise",
]
ICON = {"tool_call": "🔧", "tool_result": "↩️", "answer": "💬"}
MODES = {"Single agent": "single", "Specialist team": "team"}
NEXT_TAB ={"flashcards": "Flashcards", "quiz": "Quiz", "summary": "Summary"}


def _chat_model(limits: AgentLimits):
    return make_chat_model(limits)        # a separate function so tests can replace the real model


def _describe(step: TraceStep) -> str:
    label = {"tool_call": "calls", "tool_result": "got", "answer": "answers"}[step.kind]
    name = f" `{step.name}`" if step.name else ""
    who = f"**[{step.agent}]** " if step.agent else ""
    return f"{who}{ICON[step.kind]} {label}{name} {md(step.detail)}".strip()


def _set_request(text: str):
    st.session_state["tutor_request"] = text


def _run(parsed, domain: str, topic: str, request: str, max_calls: int, mode: str = "single"):
    model = st.session_state.get("model") or config.GEMINI_MODEL
    allow_general = bool(st.session_state.get("allow_general"))
    limits = AgentLimits(model=model, max_model_calls=max_calls, max_tool_calls=max_calls + 2)
    ctx = TutorContext(doc=parsed, domain=domain, topic=topic, allow_general=allow_general,
                       provider_factory=lambda: GeminiProvider(model=model))
    try:
        agent = build_agent(ctx, limits, _chat_model(limits), mode=mode)
    except Exception as exc:
        st.error(f"Could not start the tutor ({type(exc).__name__}). Is GOOGLE_API_KEY set?")
        return
    with st.status("The tutor is working...", expanded=True) as status:
        run = run_request(agent, request, ctx, limits, on_step=lambda s: status.write(_describe(s)), mode=mode)
        done = run.stopped_reason == "completed"
        status.update(label="Done" if done else f"Stopped early ({run.stopped_reason.replace('_', ' ')})",
                      state="complete" if done else "error", expanded=False)
    st.session_state["tutor_run"] = {"sig": (domain, topic, allow_general), "request": request, "run": run}


def render_tutor(parsed, domain: str, topic: str):
    st.caption("Describe what you need in your own words. The tutor decides which tools to use (search and read "
               "pages, generate flashcards, a quiz or a summary, solve an exercise) and you can watch each step. "
               "A request costs about 3-8 model calls plus one per generator it uses; the free tier allows roughly "
               "20 calls per model per day.")
    cols = st.columns(len(EXAMPLES))
    for i, (col, ex) in enumerate(zip(cols, EXAMPLES)):
        col.button(ex, key=f"tutor_ex_{i}", on_click=_set_request, args=(ex,), width="stretch")
    request = st.text_area("What should the tutor do?", key="tutor_request", height=90,
                           placeholder="e.g. Quiz me on the main ideas, then summarise for revision")
    c1, c2 = st.columns(2)
    mode_label = c1.radio("How should it work?", list(MODES), horizontal=True, key="tutor_mode",
                          help="Single agent: one agent with every tool (cheaper). Specialist team: a coordinator "
                               "answers questions and solves exercises itself and delegates flashcards, quizzes and summaries "
                               "to a study-material specialist that reviews its own output and revises once. "
                               "Costs more model calls.")
    max_calls = c2.number_input("Maximum model calls for the coordinator", min_value=3, max_value=15, value=8, step=1)
    if st.button("Ask the tutor", type="primary", disabled=not request.strip()):
        _run(parsed, domain, topic, request.strip(), int(max_calls), MODES[mode_label])

    entry = st.session_state.get("tutor_run")
    if not entry:
        return
    if entry["sig"] != (domain, topic, bool(st.session_state.get("allow_general"))):
        st.info("This result was made with a different domain, topic or outside-knowledge setting. Ask again to refresh it.")
        return
    run = entry["run"]
    st.markdown(f"**Request:** {md(entry['request'])}")
    if run.stopped_reason != "completed":
        st.warning({"model_call_limit": "The tutor reached its model-call limit and stopped.",
                    "tool_call_limit": "The tutor reached its tool-call limit.",
                    "recursion_limit": "The tutor needed more steps than allowed and stopped.",
                    "error": "The tutor stopped because of an error."}.get(run.stopped_reason, "The tutor stopped early."))
    st.markdown(md(run.final_text))
    m = st.columns(3)
    detail = f"{run.model_calls} by the agent" + (f" ({run.specialist_model_calls} inside specialists)"
                                                  if run.mode == "team" else "")
    m[0].metric("Model calls", run.total_model_calls,
                help=f"{detail} and {run.generator_calls} by the generators and the verifier. "
                     "Every one of them counts against the free-tier quota.")
    m[1].metric("Tool calls", run.tool_calls)
    m[2].metric("Results made", len(run.artifacts))
    with st.expander("What the tutor did (step by step)"):
        for s in run.trace:
            st.markdown(_describe(s))
    for aid, obj in run.artifacts.items():
        kind = aid.split("-")[0]
        st.markdown(f"### {kind.title()} (`{aid}`)")
        if kind == "flashcards":
            out.show_flashcards(obj)
        elif kind == "quiz":
            out.show_quiz(obj)
        elif kind == "summary":
            out.show_summary(obj)
        elif kind == "solution":
            out.show_solution(obj)
        if kind in NEXT_TAB:
            st.button(f"Open in the {NEXT_TAB[kind]} tab", key=f"adopt_{aid}",
                      on_click=out.adopt_artifact, args=(kind, obj, domain, topic),
                      help="Copies it to that tab, where you can use it interactively.")
