import pytest

from schemas.models import (CardType, Flashcard, MCQ, SourceLabel, Summary, SummaryLevel,
                            SummarySection)
from utils.printable import build_pack_html


def _card(q="క్లోరోఫిల్ అంటే ఏమిటి?", a="ఆకుపచ్చ వర్ణద్రవ్యం", source=SourceLabel.FROM_PDF):
    return Flashcard(question=q, answer=a, card_type=CardType.DEFINITION, pages=[1], source=source)


def _mcq():
    return MCQ(question="Where does photosynthesis happen?", options=["Root", "Chloroplast", "Xylem", "Stoma"],
               correct_index=1, explanation="It takes place in chloroplasts.",
               option_explanations=["a", "b", "c", "d"], pages=[1], source=SourceLabel.FROM_PDF)


def test_pack_has_all_parts_and_answer_key_after_quiz():
    summary = Summary(level=SummaryLevel.QUICK, title="Photosynthesis",
                      sections=[SummarySection(heading="Basics", points=["Plants make food"], pages=[1],
                                               source=SourceLabel.FROM_PDF)])
    html = build_pack_html("Class 7 Science", summary=summary, cards=[_card()], quiz=[_mcq()])
    assert "Flashcards" in html and "Quiz" in html and "Summary: Photosynthesis" in html
    assert "క్లోరోఫిల్" in html                                  # Telugu kept as is
    assert html.index("Answer key") > html.index("Where does photosynthesis happen?")
    assert "<b>1. B.</b> Chloroplast" in html


def test_answer_key_can_be_left_out():
    assert "Answer key" not in build_pack_html("T", quiz=[_mcq()], include_answer_key=False)


def test_model_text_is_escaped_and_images_removed():
    html = build_pack_html("T", cards=[_card(q="<script>alert(1)</script>", a="![x](http://evil/p.png)")])
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "evil" not in html
    assert html.count("<script") == 0


def test_non_pdf_items_are_marked():
    html = build_pack_html("T", cards=[_card(source=SourceLabel.GENERAL_KNOWLEDGE)])
    assert "not from the uploaded PDF" in html and "&#9888;" in html


def test_empty_pack_is_refused():
    with pytest.raises(ValueError):
        build_pack_html("T")
