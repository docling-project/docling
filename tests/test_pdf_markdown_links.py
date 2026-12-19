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
        _MarkerEvidence("7", 4, "citation", "authorexampl", "thepaper", "formored"),
        _MarkerEvidence("2", 2, "note", "supportingno", "ndresult", "meritsat"),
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
        _MarkerEvidence("7", 4, "citation", "authorexampl", "thepaper", "formored"),
    }

    assert _apply_evidence(markdown, evidence) == markdown


def test_mixed_reference_markers_use_consistent_bullets():
    source = (
        "- [3] Prior results.\n[4] Example book title.\n- [5] Other source material."
    )
    evidence = {
        _MarkerEvidence("4", 3, "citation", "examplebookt", "unlinked", "evidence"),
        _MarkerEvidence("5", 3, "citation", "othersourcem", "unlinked", "evidence"),
    }

    assert _apply_evidence(source, evidence) == (
        "- [3] Prior results.\n- [4] Example book title.\n- [5] Other source material."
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
    evidence = {_MarkerEvidence("6", 9, "note", "supportingno", before, after)}

    linked = _apply_evidence(markdown, evidence)

    assert linked == (
        markdown
        if expected is None
        else expected + "\n\n[^note-9-6]: Supporting note with more information."
    )
    assert _apply_evidence(linked, evidence) == linked


def test_verified_sections_in_prose_and_repeated_table_cells() -> None:
    markdown = (
        "See the data in Appendix B.\n\n"
        "| Topic | Section |\n| --- | --- |\n"
        "| Group one | 3.4 |\n| Group two | 3.4 |\n\n"
        "Other 3.4 values.\n\n"
        "### 3.4. Experimental design\n\n"
        "## Appendix B. Supplemental data\n"
    )
    evidence = {
        _MarkerEvidence(
            "Appendix B", 15, "section", "supplemental", "seethedatain", ""
        ),
        _MarkerEvidence("3.4", 7, "section", "experimental", "groupone", "grouptwo"),
        _MarkerEvidence("3.4", 7, "section", "experimental", "grouptwo", "other34v"),
    }

    linked = _apply_evidence(markdown, evidence)

    assert linked == (
        "See the data in [Appendix B](#section-appendix-b).\n\n"
        "| Topic | Section |\n| --- | --- |\n"
        "| Group one | [3.4](#section-3.4) |\n| Group two | [3.4](#section-3.4) |\n\n"
        "Other 3.4 values.\n\n"
        '<a id="section-3.4"></a>\n### 3.4. Experimental design\n\n'
        '<a id="section-appendix-b"></a>\n## Appendix B. Supplemental data\n'
    )
    assert _apply_evidence(linked, evidence) == linked


@pytest.mark.parametrize(
    "source,target",
    [
        ("3.4", "### 3.4. Other results"),
        ("3.4", "3.4. Experimental design"),
        ("3.4", "### 3.4. Experimental design\n### 3.4. Experimental design"),
        ("3.4", '<a id="section-3.4"></a>\n### 3.4. Experimental design'),
        ("3.4.5", "### 3.4. Experimental design"),
        ("`3.4`", "### 3.4. Experimental design"),
        ("$3.4$", "### 3.4. Experimental design"),
        ("[3.4](#other)", "### 3.4. Experimental design"),
    ],
)
def test_section_links_require_unique_unprotected_matches(
    source: str, target: str
) -> None:
    markdown = f"Read more in {source}.\n\n{target}"
    evidence = {_MarkerEvidence("3.4", 7, "section", "experimental", "admorein", "")}

    assert _apply_evidence(markdown, evidence) == markdown


def test_reference_titles_keep_pdf_italics_across_lines() -> None:
    markdown = (
        "Read the paper [7] for more details.\n\n"
        "[7] Author Example. In Journal of Research (JR), Science Series, 2025.\n"
        "[8] Author Example. In Journal of Research (JR), 2024."
    )
    evidence = {
        _MarkerEvidence(
            "7",
            4,
            "citation",
            "authorexampl",
            "thepaper",
            "formored",
            ("Journal of\r\nResearch (JR)", "Science Series"),
        )
    }

    result = _apply_evidence(markdown, evidence)

    assert result == (
        "Read the paper [[7](#ref-7)] for more details.\n\n"
        '<a id="ref-7"></a>\n'
        "[7] Author Example. In *Journal of Research (JR)*, *Science Series*, 2025.\n"
        "[8] Author Example. In Journal of Research (JR), 2024."
    )
    assert _apply_evidence(result, evidence) == result


@pytest.mark.parametrize(
    "body",
    [
        "Author Example. Researcher.",
        "Author Example. *Research*.",
        "Author Example. [Research](https://example.org).",
        "Author Example. Research in Research.",
        "Author Example. Research.\n[7] Author Example. Research.",
        "Other author. Research.",
    ],
)
def test_ambiguous_or_formatted_reference_titles_are_unchanged(body: str) -> None:
    markdown = f"[7] {body}"
    evidence = {
        _MarkerEvidence(
            "7", 4, "citation", "authorexampl", "thepaper", "formored", ("Research",)
        )
    }

    assert _apply_evidence(markdown, evidence) == markdown


def test_reference_list_is_compact_and_anchors_belong_to_items() -> None:
    markdown = (
        "Read the paper [1] for more details. Also see [3] for background.\n\n"
        "- Unrelated item\n\n"
        "- Another unrelated item\n\n"
        "## References\n\n"
        "- [1] Author Example. Journal of Research.\n\n"
        "- [2] Other Author. Other results.\n\n"
        "[3] Third Author. Final results.\n\n"
        "- [4] Last Author. Further results.\n\n"
        "## Appendix\n\n"
        "- [5] Unrelated numbered item."
    )
    evidence = {
        _MarkerEvidence(
            "1",
            4,
            "citation",
            "authorexampl",
            "thepaper",
            "formored",
            ("Journal of Research.",),
        ),
        _MarkerEvidence("3", 5, "citation", "thirdauthorf", "salsosee", "forbackg"),
    }
    expected = (
        "Read the paper [[1](#ref-1)] for more details. Also see [[3](#ref-3)] for background.\n\n"
        "- Unrelated item\n\n"
        "- Another unrelated item\n\n"
        "## References\n\n"
        '- <a id="ref-1"></a>[1] Author Example. *Journal of Research.*\n'
        "- [2] Other Author. Other results.\n"
        '- <a id="ref-3"></a>[3] Third Author. Final results.\n'
        "- [4] Last Author. Further results.\n\n"
        "## Appendix\n\n"
        "- [5] Unrelated numbered item."
    )

    linked = _apply_evidence(markdown, evidence)

    assert linked == expected
    assert _apply_evidence(linked, evidence) == linked


@pytest.mark.parametrize(
    "body,uri,expected",
    [
        (
            "Author Example. URL https://www. example.org/path/.",
            "https://www.example.org/path/",
            "Author Example. URL https://www.example.org/path/.",
        ),
        (
            "Author Example. URL https://example.org/ longpath/.",
            "https://example.org/long-path/",
            "Author Example. URL https://example.org/long-path/.",
        ),
        (
            "Author Example. URL https://example.org/ otherpath/.",
            "https://example.org/long-path/",
            "Author Example. URL https://example.org/ otherpath/.",
        ),
        (
            "Author Example. URL https://example.org/path/extra.",
            "https://example.org/path/",
            "Author Example. URL https://example.org/path/extra.",
        ),
        (
            "Author Example. URL https://www. examplehost.org/path/.",
            "https://www.example-host.org/path/",
            "Author Example. URL https://www. examplehost.org/path/.",
        ),
        (
            "Author Example. URL https://example.org/longpath/.",
            "https://example.org/long-path/",
            "Author Example. URL https://example.org/longpath/.",
        ),
        (
            "Author Example. URL https://www. example-host.org/path/.",
            "https://www.example-host.org/path/",
            "Author Example. URL https://www.example-host.org/path/.",
        ),
    ],
)
def test_reference_urls_require_matching_annotation(body, uri, expected):
    evidence = {
        _MarkerEvidence(
            "7",
            4,
            "citation",
            "authorexampl",
            "unlinked",
            "evidence",
            urls=(uri,),
        )
    }

    assert _apply_evidence(f"- [7] {body}", evidence) == f"- [7] {expected}"


def test_reference_spacing_uses_native_punctuation():
    evidence = {
        _MarkerEvidence(
            "7",
            4,
            "citation",
            "authorexampl",
            "unlinked",
            "evidence",
            native="Author Example. Journal, 66\r\n(6): 834\u2013881, 2020.",
        )
    }
    source = "- [7] Author Example. Journal, 66 (6): 834 881, 2020."

    assert _apply_evidence(source, evidence) == (
        "- [7] Author Example. Journal, 66(6): 834\u2013881, 2020."
    )


def test_conflicting_reference_urls_remain_unchanged():
    source = "- [7] Author Example. URL https://example.org/ longpath/."
    evidence = {
        _MarkerEvidence(
            "7",
            4,
            "citation",
            "authorexampl",
            "unlinked",
            "evidence",
            urls=("https://example.org/long-path/", "https://example.org/longpath/"),
        )
    }

    assert _apply_evidence(source, evidence) == source
