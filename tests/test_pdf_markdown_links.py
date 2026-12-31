# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
from contextlib import closing

import pytest

from docling.utils import pdf_markdown_links
from docling.utils.pdf_markdown_links import (
    _apply_evidence,
    _MarkerEvidence,
    _read_evidence,
)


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


def _citation_pdf(path, counts, url=None):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids ["
        + b" ".join(f"{6 + i} 0 R".encode() for i in range(len(counts)))
        + f"] /Count {len(counts)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
        b"<< /Type /Annot /Subtype /Link /Rect [106 199 112 209] "
        b"/Dest [6 0 R /XYZ 10 108 0] >>",
    ]
    stream = (
        b"BT /F1 10 Tf 10 200 Td (Read the paper [7] for more details.) Tj "
        b"0 -100 Td ([7] Author Example. URL https://example.org/ page.) Tj ET"
    )
    objects.append(
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
    )
    for count in counts:
        if isinstance(count, list):
            annotations = b" ".join(
                f"{6 + len(counts) + i} 0 R".encode() for i in count
            )
        else:
            annotations = b"4 0 R " * count
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 250] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R /Annots ["
            + annotations
            + (f"{6 + len(counts)} 0 R".encode() if url else b"")
            + b"] >>"
        )
    if url:
        objects.append(
            b"<< /Type /Annot /Subtype /Link /Rect [154 99 298 108] "
            b"/A << /S /URI /URI (" + url.encode() + b") >> >>"
        )
    if isinstance(counts[0], list):
        for i in range(len(counts)):
            objects.append(
                objects[3].replace(b"/Dest [6 ", f"/Dest [{6 + i} ".encode())
            )
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(b"%d 0 obj\n" % number + obj + b"\nendobj\n")
    start = len(data)
    data.extend(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        data.extend(b"%010d 00000 n \n" % offset)
    data.extend(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, start)
    )
    path.write_bytes(data)


@pytest.mark.parametrize("counts", [[1], [256], [257], [256] * 16, [256] * 17])
def test_link_evidence_limits(tmp_path, counts, caplog):
    caplog.set_level(logging.INFO, logger=pdf_markdown_links.__name__)
    pytest.importorskip("pypdfium2")
    path = tmp_path / "links.pdf"
    _citation_pdf(path, counts)
    evidence = _read_evidence(path)
    if len(counts) <= 16 and max(counts) <= 256:
        assert [
            (
                item.label,
                item.kind,
                item.target_page,
                item.target_prefix,
                item.before,
                item.after,
            )
            for item in evidence
        ] == [("7", "citation", 1, "authorexampl", "thepaper", "formored")]
    else:
        assert evidence == set()
        limit = (
            "document annotation limit (4096)"
            if len(counts) > 16
            else "page annotation limit (256)"
        )
        assert caplog.messages == [
            f"Skipping PDF link restoration: {limit} exceeded on page {len(counts)}"
        ]


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://example.org/page", ("https://example.org/page",)),
        ("https://example.org/page" + "-" * 4096, ()),
    ],
)
def test_reference_annotation_requires_bounded_url(tmp_path, url, expected):
    pytest.importorskip("pypdfium2")
    path = tmp_path / "url.pdf"
    _citation_pdf(path, [1], url)
    (marker,) = _read_evidence(path)
    assert marker.urls == expected


def test_common_prefix_keeps_unique_citation_context():
    repeated = "The paper on a different subject. " * 300
    source = (
        repeated
        + "Read the paper [7] for more details.\n\n[7] Author Example. A useful reference.\n"
    )
    evidence = {
        _MarkerEvidence("7", 4, "citation", "authorexampl", "thepaper", "formored")
    }
    assert _apply_evidence(source, evidence) == (
        repeated + "Read the paper [[7](#ref-7)] for more details.\n\n"
        '<a id="ref-7"></a>\n[7] Author Example. A useful reference.\n'
    )


@pytest.mark.parametrize("shortfall", [0, 1])
def test_link_budget_counts_evicted_targets(tmp_path, monkeypatch, caplog, shortfall):
    pdfium = pytest.importorskip("pypdfium2")
    path = tmp_path / "targets.pdf"
    _citation_pdf(path, [[*range(17), 0]] + [0] * 16)
    with pdfium.PdfDocument(path) as pdf:
        with closing(pdf[0]) as page, closing(page.get_textpage()) as text:
            count = text.count_chars()
    # The 17th destination evicts page 1 from both 16-page caches.
    limit = 2 * 18 * count - shortfall
    monkeypatch.setattr(pdf_markdown_links, "_MAX_DOCUMENT_CHARS", limit)
    caplog.set_level(logging.INFO, logger=pdf_markdown_links.__name__)
    markdown = "Read the paper [7] for more details.\n\n[7] Author Example. URL https://example.org/ page."
    if shortfall:
        assert pdf_markdown_links.restore_pdf_markdown_links(path, markdown) == markdown
        assert caplog.messages == [
            f"Skipping PDF link restoration: document character limit ({limit}) exceeded"
        ]
    else:
        assert sorted(item.target_page for item in _read_evidence(path)) == list(
            range(1, 18)
        )
        assert not caplog.messages
