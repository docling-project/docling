# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import pytest

from docling.utils.pdf_markdown_links import _apply_evidence, _MarkerEvidence


def test_verified_pdf_citation_and_footnote_get_distinct_anchors() -> None:
    markdown = (
        "Read the paper [7] for more details.\n\n"
        "A second result 2 merits attention.\n\n"
        "2 Supporting note with more information.\n\n"
        "[7] Author Example. A useful reference.\n"
    )
    evidence = {
        _MarkerEvidence("7", 4, True, "authorexampl", "thepaper", "formored"),
        _MarkerEvidence("2", 2, False, "supportingno", "ndresult", "meritsat"),
    }

    linked = _apply_evidence(markdown, evidence)

    assert linked == (
        "Read the paper [[7](#ref-7)] for more details.\n\n"
        "A second result [^note-2-2] merits attention.\n\n"
        "[^note-2-2]: Supporting note with more information.\n\n"
        '<a id="ref-7"></a>\n'
        "[7] Author Example. A useful reference.\n"
    )


@pytest.mark.parametrize(
    "markdown",
    [
        "Read the paper [7] for more details.\nRead the paper [7] for more details.\n[7] Author Example. A useful reference.\n",
        "Read the paper [7] for more details.\n[7] Author Example. A useful reference.\n[7] Author Example. Another reference.\n",
        "Read the paper [7] for more details.\n[7] A different author. A useful reference.\n",
        "Read the paper $[7]$ for more details.\n[7] Author Example. A useful reference.\n",
    ],
)
def test_ambiguous_or_protected_pdf_markers_are_unchanged(markdown: str) -> None:
    evidence = {
        _MarkerEvidence("7", 4, True, "authorexampl", "thepaper", "formored"),
    }

    assert _apply_evidence(markdown, evidence) == markdown


def test_mixed_reference_markers_use_consistent_paragraphs():
    source = (
        "- [3] Prior results.\n[4] Example book title.\n- [5] Other source material."
    )
    evidence = {
        _MarkerEvidence("4", 3, True, "examplebookt", "unlinked", "evidence"),
        _MarkerEvidence("5", 3, True, "othersourcem", "unlinked", "evidence"),
    }

    assert _apply_evidence(source, evidence) == (
        "[3] Prior results.\n\n[4] Example book title.\n\n[5] Other source material."
    )
    assert _apply_evidence(source, {next(iter(evidence))}) == source


@pytest.mark.parametrize(
    "source,before,after,expected",
    [
        (
            "The diagram. 6\n\n![](data:image/png;base64,AAA)",
            "ediagram",
            "abscissa",
            "The diagram. [^note-9-6]\n\n![](data:image/png;base64,AAA)",
        ),
        (r"Length $\alpha$. Next step.", "length\u03b1", "nextstep", None),
        (
            r"A length $\alpha$. Next step.",
            "alength\u03b1",
            "nextstep",
            r"A length $\alpha$.[^note-9-6] Next step.",
        ),
        ("The diagram. 6\nThe diagram. 6\n", "ediagram", "abscissa", None),
        ("The diagram. 60\n", "ediagram", "abscissa", None),
    ],
)
def test_note_context_near_figures_and_math(source, before, after, expected):
    markdown = source + "\n\n6 Supporting note with more information."
    evidence = {_MarkerEvidence("6", 9, False, "supportingno", before, after)}

    linked = _apply_evidence(markdown, evidence)

    assert linked == (
        markdown
        if expected is None
        else expected + "\n\n[^note-9-6]: Supporting note with more information."
    )
    assert _apply_evidence(linked, evidence) == linked
