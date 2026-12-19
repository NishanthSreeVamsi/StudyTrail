"""Run the evaluation cases against a real chapter, live. This uses your Gemini free-tier quota, so it never runs by
itself: it is a command you start, and nothing in the test suite calls it.

    python -m evals.run_evals --pdf "path\\to\\chapter.pdf" --dry-run      # list the cases and the worst-case calls
    python -m evals.run_evals --pdf "path\\to\\chapter.pdf" --yes          # run them (waits between cases)
    python -m evals.run_evals --sample --yes --case off-topic-refused      # a built-in 4-page text, one case

The API key is read from the GOOGLE_API_KEY environment variable by the app's own code and is never printed here."""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import config
from agents.context import AgentLimits, TutorContext
from agents.orchestrator import build_agent, run_request
from evals.checks import evaluate_case, grounding_stats, summarise
from ingestion.document_parser import parse_document
from schemas.models import ExtractionMethod, PageContent

HERE = Path(__file__).parent
SAMPLE = [
    "CHAPTER 1: Motion in a Straight Line\n1.1 Speed and Velocity\nAverage speed is the total distance travelled divided by "
    "the total time taken. Velocity is displacement divided by time, so velocity has a direction while speed does not. "
    "Worked example: a cyclist covers 100 m in 5 s, so the average speed is 100 / 5 = 20 m/s.",
    "1.2 Acceleration\nAcceleration is the rate of change of velocity: a = (v - u) / t. A car goes from 10 m/s to 30 m/s "
    "in 4 s, so a = (30 - 10) / 4 = 5 m/s^2.",
    "1.3 Equations of Motion\nFor constant acceleration: v = u + a t, s = u t + (1/2) a t^2, v^2 = u^2 + 2 a s. These "
    "equations do NOT apply when the acceleration changes.",
    "1.4 Free Fall\nIgnoring air resistance every falling body has the same acceleration g = 9.8 m/s^2 downwards. A stone "
    "dropped from rest falls 4.9 m in the first second.",
]


def load_cases(path: Path = HERE / "cases.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cases"]


def sample_document():
    return parse_document([PageContent(page_number=i + 1, text=t, method=ExtractionMethod.EMBEDDED)
                           for i, t in enumerate(SAMPLE)])


def pdf_document(path: str):
    """The same path the app takes: load, classify, extract (OCR only where needed), parse."""
    from ingestion.pdf_classifier import classify_document
    from ingestion.pdf_loader import load_pdf
    from ingestion.text_extractor import extract_document
    pdf = load_pdf(Path(path))
    try:
        pages = extract_document(pdf, classify_document(pdf))
    finally:
        pdf.close()
    return parse_document(pages)


def run_case(case: dict, doc, domain: str = "General", model: str | None = None,
             chat_model=None, provider_factory=None):
    """One case, one fresh context. `chat_model` and `provider_factory` are injected by tests; live runs leave them out."""
    limits = AgentLimits(model=model or config.GEMINI_MODEL)
    if provider_factory is None:                     # the generators use the same model as the agent, as in the app
        def provider_factory():
            from llm.gemini_provider import GeminiProvider
            return GeminiProvider(model=limits.model)
    ctx = TutorContext(doc=doc, domain=domain, provider_factory=provider_factory)
    mode = case.get("mode", "single")
    agent = build_agent(ctx, limits, chat_model, mode=mode)
    started = time.perf_counter()
    run = run_request(agent, case["request"], ctx, limits, mode=mode)
    run.seconds = round(time.perf_counter() - started, 1)
    return run


def record(case: dict, run, results) -> dict:
    return {"id": case["id"], "request": case["request"], "mode": case.get("mode", "single"),
            "stopped": run.stopped_reason, "final_text": (run.final_text or "")[:300], "seconds": getattr(run, "seconds", None),
            "agent_calls": run.model_calls, "generator_calls": run.generator_calls,
            "tool_calls": run.tool_calls, "tools": [s.name for s in run.trace if s.kind == "tool_call"],
            "grounding": grounding_stats(run),
            # what each tool returned (first 200 characters), so a failed case can be explained afterwards
            "tool_results": [{"tool": s.name, "result": s.detail} for s in run.trace if s.kind == "tool_result"],
            "checks": [{"name": r.name, "passed": r.passed, "detail": r.detail} for r in results]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf", help="a chapter PDF to evaluate on")
    src.add_argument("--sample", action="store_true", help="use the built-in 4-page text")
    ap.add_argument("--domain", default="General")
    ap.add_argument("--model", default=None, help="Gemini model (default: the app's)")
    ap.add_argument("--case", action="append", help="run only this case id (repeatable)")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between cases (per-minute rate limit)")
    ap.add_argument("--dry-run", action="store_true", help="list the cases and their call ceiling, call nothing")
    ap.add_argument("--yes", action="store_true", help="confirm that you accept the quota use")
    args = ap.parse_args(argv)

    cases = [c for c in load_cases() if not args.case or c["id"] in args.case]
    if not cases:
        print("No matching cases.")
        return 2
    ceiling = sum(c["expect"].get("max_total_model_calls", 8) for c in cases)
    print(f"{len(cases)} case(s); worst case about {ceiling} model calls on the free tier (about 20 per model per day).")
    for c in cases:
        print(f"  - {c['id']} [{c.get('mode', 'single')}]: {c['request']}")
    if args.dry_run:
        return 0
    if not args.yes:
        print("Not run: add --yes to confirm the quota use (or --dry-run to only list).")
        return 2
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        print("No API key in the environment. Set GOOGLE_API_KEY (the value is never printed).")
        return 2

    doc = sample_document() if args.sample else pdf_document(args.pdf)
    all_results, rows = {}, []
    for i, case in enumerate(cases):
        if i:
            time.sleep(args.pause)
        run = run_case(case, doc, args.domain, args.model)
        results = evaluate_case(case, run)
        all_results[case["id"]] = results
        rows.append(record(case, run, results))
        bad = [r.name for r in results if not r.passed]
        print(f"{'PASS' if not bad else 'FAIL'} {case['id']}: {run.total_model_calls} calls, {run.seconds}s"
              + (f", failed: {bad}" if bad else ""))
    summary = summarise(all_results)
    out = HERE / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "model": args.model or config.GEMINI_MODEL, "cases": rows},
                              indent=2), encoding="utf-8")
    print(f"\n{summary['passed']}/{summary['cases']} cases passed. Results saved to {out}")
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
