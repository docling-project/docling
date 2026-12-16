# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for docling.utils.text_normalization."""

import pytest

from docling.utils.text_normalization import normalize_extracted_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # A ligature that ends a word keeps the following word boundary.
        ("sta\ufb00 meeting", "staff meeting"),
        ("turn o\ufb00 the light", "turn off the light"),
        ("the cli\ufb00 is high", "the cliff is high"),
        ("stu\ufb00 to do", "stuff to do"),
        # A word-initial ligature split by a spurious space is rejoined.
        ("\ufb01 eld", "field"),
        ("\ufb02 ow", "flow"),
        ("the \ufb01 eld", "the field"),
        # Ligatures without a following space simply expand.
        ("\ufb01eld \ufb02ow", "field flow"),
        ("sta\ufb00", "staff"),
    ],
)
def test_ligature_space_handling(raw: str, expected: str) -> None:
    assert normalize_extracted_text(raw) == expected
