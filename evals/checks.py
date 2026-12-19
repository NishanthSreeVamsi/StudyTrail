"""Counted checks on one agent run. Pure functions: no model, no network, so the checks themselves are unit-tested.

A case says what MUST be true of a run (which tools, how many calls, whether results are grounded). The runner executes
cases live; this file only judges. Nothing here asks a model whether an answer is good: every check is something that
can be counted."""
from dataclasses import dataclass

from schemas.models import SourceLabel


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


def _items(artifact):
    if isinstance(artifact, list):
        return artifact
    return getattr(artifact, "sections", None) or getattr(artifact, "steps", None) or []


def tools_called(run) -> list[str]:
    return [s.name for s in run.trace if s.kind == "tool_call"]


def grounding_stats(run) -> dict:
    """Over every generated flashcard, quiz question and summary section: how many cite a valid page, and how many are
    not labelled from_pdf."""
    total = cited = outside = 0
    for aid, art in run.artifacts.items():
        if aid.split("-")[0] not in ("flashcards", "quiz", "summary"):
            continue
        for it in _items(art):
            total += 1
            cited += bool(getattr(it, "pages", None))
            outside += getattr(it, "source", SourceLabel.FROM_PDF) != SourceLabel.FROM_PDF
    return {"items": total, "cited": cited, "outside": outside}


def evaluate_case(case: dict, run) -> list[CheckResult]:
    """Judge one run against one case's `expect` block. Unknown keys are an error, so a typo cannot pass silently."""
    expect = dict(case.get("expect", {}))
    results: list[CheckResult] = []
    called = tools_called(run)

    def check(name, passed, detail=""):
        results.append(CheckResult(name, bool(passed), detail))

    if "stopped" in expect:
        check("stopped", run.stopped_reason == expect.pop("stopped"), f"was {run.stopped_reason}")
    if "tools_include" in expect:
        want = expect.pop("tools_include")
        check("tools_include", all(t in called for t in want), f"called {called}")
    if "tools_exclude" in expect:
        bad = [t for t in expect.pop("tools_exclude") if t in called]
        check("tools_exclude", not bad, f"called forbidden {bad}" if bad else "")
    if "max_total_model_calls" in expect:
        limit = expect.pop("max_total_model_calls")
        check("max_total_model_calls", run.total_model_calls <= limit, f"{run.total_model_calls} > {limit}"
              if run.total_model_calls > limit else f"{run.total_model_calls} <= {limit}")
    if "max_tool_calls" in expect:
        limit = expect.pop("max_tool_calls")
        check("max_tool_calls", run.tool_calls <= limit, f"{run.tool_calls} vs {limit}")
    if "artifact_kinds" in expect:
        want = sorted(expect.pop("artifact_kinds"))
        got = sorted(a.split("-")[0] for a in run.artifacts)
        check("artifact_kinds", got == want, f"got {got}")
    if "min_cited_share" in expect:
        want = expect.pop("min_cited_share")
        s = grounding_stats(run)
        share = s["cited"] / s["items"] if s["items"] else 0.0
        check("min_cited_share", s["items"] > 0 and share >= want, f"{s['cited']}/{s['items']} items cite a page")
    if expect.pop("chapter_only", False):
        s = grounding_stats(run)
        check("chapter_only", s["outside"] == 0, f"{s['outside']} items are not from the chapter")
    for key in ("answer_contains", "answer_excludes"):
        if key in expect:
            words = expect.pop(key)
            text = run.final_text.lower()
            hit = [w for w in words if w.lower() in text]
            ok = len(hit) == len(words) if key == "answer_contains" else not hit
            check(key, ok, f"matched {hit}")
    if expect:
        raise ValueError(f"case {case.get('id')!r} has unknown expectation(s): {sorted(expect)}")
    return results


def summarise(case_results: dict[str, list[CheckResult]]) -> dict:
    passed = sum(all(r.passed for r in rs) for rs in case_results.values())
    return {"cases": len(case_results), "passed": passed,
            "failed": {cid: [r.name for r in rs if not r.passed] for cid, rs in case_results.items()
                       if not all(r.passed for r in rs)}}
