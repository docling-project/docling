# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import pytest

from docling.models.stages.ocr.rapid_ocr_model import _order_rtl_boxes

ARABIC = ["أعلنت", "الشركة", "عن", "خدمة", "جديدة"]


def _row(texts_left_to_right: list[str], *, top: float = 0, jitter: float = 0):
    """One printed line that the detector split into word boxes, left to right."""
    boxes = []
    for i, text in enumerate(texts_left_to_right):
        x, y = 100 * i, top + (jitter if i % 2 else 0)
        quad = [[x, y], [x + 90, y], [x + 90, y + 40], [x, y + 40]]
        boxes.append((quad, text, 0.9))
    return boxes


def _texts(lines) -> list[str]:
    return [text for _, text, _ in lines]


@pytest.mark.parametrize(
    ("left_to_right", "reading_order"),
    [
        pytest.param(ARABIC[::-1], ARABIC, id="arabic"),
        pytest.param(["עולם", "שלום"], ["שלום", "עולם"], id="hebrew"),
        pytest.param(
            ["اليوم", "Visual", "Studio", "برنامج", "نستخدم"],
            ["نستخدم", "برنامج", "Visual", "Studio", "اليوم"],
            id="latin-phrase-in-arabic-line",
        ),
        pytest.param(
            ["جنيه", "850", "السعر"],
            ["السعر", "850", "جنيه"],
            id="number-in-arabic-line",
        ),
        pytest.param(
            ["القاهرة", "في", "2024", "عام", "افتتح"],
            ["افتتح", "عام", "2024", "في", "القاهرة"],
            id="year-in-arabic-line",
        ),
        pytest.param(
            ["؟", "Kubernetes", "تستخدم", "هل"],
            ["هل", "تستخدم", "Kubernetes", "؟"],
            id="question-mark-in-its-own-box",
        ),
        pytest.param(
            ["يوميا", "Visual", "Studio", "Code", "نستخدم"],
            ["نستخدم", "Visual", "Studio", "Code", "يوميا"],
            id="long-latin-name-between-arabic-words",
        ),
        pytest.param(
            ["The", "word", "جديدة", "خدمة", "means", "new", "service"],
            ["The", "word", "خدمة", "جديدة", "means", "new", "service"],
            id="arabic-phrase-in-latin-line",
        ),
    ],
)
def test_split_line_is_put_in_reading_order(left_to_right, reading_order):
    assert _texts(_order_rtl_boxes(_row(left_to_right))) == reading_order


def test_latin_line_in_arabic_region_stays_left_to_right():
    latin = _row(["The", "office", "opened", "with", "جديد", "فريق", "today"], top=60)

    assert _texts(_order_rtl_boxes(_row(ARABIC[::-1]) + latin)) == [
        *ARABIC,
        *["The", "office", "opened", "with", "فريق", "جديد", "today"],
    ]


def test_long_latin_word_does_not_turn_an_arabic_line():
    lines = _row(["Kubernetes", "على", "نعتمد"])

    assert _texts(_order_rtl_boxes(lines)) == ["نعتمد", "على", "Kubernetes"]


def test_rows_stay_separate_when_boxes_are_uneven():
    first, second = _row(ARABIC[::-1], jitter=12), _row(ARABIC[::-1], top=60, jitter=12)
    # RapidOCR sorts by the top edge, so an uneven row does not arrive left to right.
    lines = sorted(first + second, key=lambda line: line[0][0][1])

    assert _texts(_order_rtl_boxes(lines)) == ARABIC + ARABIC


def test_region_without_rtl_text_is_not_changed():
    lines = _row(["b", "a", "12"], jitter=12)[::-1]

    assert _order_rtl_boxes(lines) == lines
