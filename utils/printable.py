"""Printable study pack: one self-contained HTML page a teacher can print or save as PDF.

HTML (not a generated PDF) so that Telugu and Hindi text is drawn by the browser's own fonts.
Every model-written string is escaped; the page contains no scripts except the print button.
"""
from html import escape

from schemas.models import Flashcard, MCQ, SourceLabel, Summary
from utils.citations import source_badge
from utils.render import safe_md

_CSS = """
body{font-family:'Noto Sans Telugu','Noto Sans Devanagari','Nirmala UI','Segoe UI',Arial,sans-serif;
 max-width:780px;margin:24px auto;padding:0 16px;color:#111;line-height:1.5}
h1{font-size:22px;margin-bottom:2px}h2{font-size:18px;border-bottom:2px solid #333;padding-bottom:3px;margin-top:28px}
h3{font-size:15px;margin:14px 0 4px}.sub{color:#555;font-size:13px;margin-top:0}
.note{border:1px solid #bbb;background:#f6f6f6;padding:8px 10px;font-size:12px;margin:12px 0}
.src{color:#666;font-size:11px}.warn{color:#a15c00}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #888;padding:6px 8px;vertical-align:top;font-size:14px}
th{background:#eee;text-align:left}
.q{margin:12px 0;page-break-inside:avoid}.opt{margin:2px 0 2px 18px}
.blank{display:inline-block;width:70px;border-bottom:1px solid #000}
.pb{page-break-before:always}button{padding:6px 12px;margin:6px 0}
@media print{.noprint{display:none}body{margin:0}}
"""


def _src(source: SourceLabel, pages: list[int]) -> str:
    cls = "src" if source == SourceLabel.FROM_PDF else "src warn"
    mark = "" if source == SourceLabel.FROM_PDF else "&#9888; "
    return f'<div class="{cls}">{mark}{escape(source_badge(source, pages))}</div>'


def _t(text: str | None) -> str:
    return escape(safe_md(text))


def _summary_html(s: Summary) -> str:
    out = [f"<h2>Summary: {_t(s.title)}</h2>"]
    for sec in s.sections:
        out.append(f"<h3>{_t(sec.heading)}</h3><ul>")
        out.extend(f"<li>{_t(p)}</li>" for p in sec.points)
        out.append("</ul>" + _src(sec.source, sec.pages))
    if s.key_formulas:
        out.append("<h3>Key formulas</h3><ul>")
        out.extend(f"<li><b>{escape(f.formula)}</b>: {_t(f.meaning)}</li>" for f in s.key_formulas)
        out.append("</ul>")
    return "".join(out)


def _cards_html(cards: list[Flashcard]) -> str:
    rows = "".join(
        f"<tr><td>{i}</td><td>{_t(c.question)}</td><td>{_t(c.answer)}{_src(c.source, c.pages)}</td></tr>"
        for i, c in enumerate(cards, 1))
    return ("<h2>Flashcards</h2><p class='sub'>Fold the page to hide the right column and test yourself.</p>"
            f"<table><tr><th>#</th><th>Question</th><th>Answer</th></tr>{rows}</table>")


def _quiz_html(quiz: list[MCQ]) -> str:
    out = ["<h2>Quiz</h2><p class='sub'>Name: <span class='blank' style='width:200px'></span> "
           "&nbsp; Score: <span class='blank'></span> / " + str(len(quiz)) + "</p>"]
    for i, q in enumerate(quiz, 1):
        out.append(f"<div class='q'><b>{i}. {_t(q.question)}</b>")
        out.extend(f"<div class='opt'>{'ABCD'[k]}. {_t(o)}</div>" for k, o in enumerate(q.options[:4]))
        out.append("</div>")
    return "".join(out)


def _answer_key_html(quiz: list[MCQ]) -> str:
    out = ["<h2 class='pb'>Answer key (teacher copy)</h2>"]
    for i, q in enumerate(quiz, 1):
        k = q.correct_index
        letter = 'ABCD'[k] if 0 <= k < 4 else "?"
        answer = _t(q.options[k]) if 0 <= k < len(q.options) else ""
        out.append(f"<div class='q'><b>{i}. {letter}.</b> {answer}<br>{_t(q.explanation)}"
                   f"{_src(q.source, q.pages)}</div>")
    return "".join(out)


def build_pack_html(title: str, *, summary: Summary | None = None, cards: list[Flashcard] | None = None,
                    quiz: list[MCQ] | None = None, include_answer_key: bool = True) -> str:
    """Return the printable HTML, or raise ValueError if there is nothing to print."""
    if not (summary or cards or quiz):
        raise ValueError("Nothing to print: generate a summary, flashcards or a quiz first.")
    body = [f"<h1>{escape(title)}</h1><p class='sub'>Study pack</p>",
            "<div class='note'>Made by AI from the chapter you uploaded. Items marked with a warning sign "
            "are not backed by the chapter. A teacher should check the content before using it.</div>",
            "<button class='noprint' onclick='window.print()'>Print or save as PDF</button>"]
    if summary:
        body.append(_summary_html(summary))
    if cards:
        body.append(_cards_html(cards))
    if quiz:
        body.append(_quiz_html(quiz))
        if include_answer_key:
            body.append(_answer_key_html(quiz))
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>{escape(title)}</title><style>{_CSS}</style></head><body>{''.join(body)}</body></html>")
