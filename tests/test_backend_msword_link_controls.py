# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for content controls (``w:sdt``) inside a hyperlink."""

from pathlib import Path

import pytest
from docling_core.types.doc import TextItem
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from docling.backend.msword_backend import MsWordDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import DoclingDocument, InputDocument

URL = "https://example.com/docs"


def _run(text: str, properties: str = "") -> str:
    return (
        f'<w:r><w:rPr>{properties}</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'
    )


def _control(content: str, properties: str = "") -> str:
    return (
        f"<w:sdt><w:sdtPr>{properties}</w:sdtPr>"
        f"<w:sdtContent>{content}</w:sdtContent></w:sdt>"
    )


def _inserted(content: str) -> str:
    return f'<w:ins w:id="1" w:author="Reviewer">{content}</w:ins>'


def _moved_away(content: str) -> str:
    return f'<w:moveFrom w:id="2" w:author="Reviewer">{content}</w:moveFrom>'


def _text_box(text: str) -> str:
    return (
        '<w:r><w:pict><v:shape xmlns:v="urn:schemas-microsoft-com:vml"><v:textbox>'
        f"<w:txbxContent><w:p>{_run(text)}</w:p></w:txbxContent>"
        "</v:textbox></v:shape></w:pict></w:r>"
    )


def _add_link(document, paragraph, content: str) -> None:
    r_id = document.part.relate_to(URL, RT.HYPERLINK, is_external=True)
    paragraph._p.append(
        parse_xml(
            f'<w:hyperlink {nsdecls("w", "r")} r:id="{r_id}">{content}</w:hyperlink>'
        )
    )


def _convert(document, tmp_path: Path) -> DoclingDocument:
    path = tmp_path / "link.docx"
    document.save(str(path))
    in_doc = InputDocument(
        path_or_stream=path, format=InputFormat.DOCX, backend=MsWordDocumentBackend
    )
    return in_doc._backend.convert()


def _links(doc: DoclingDocument) -> list[tuple[str, str]]:
    return [
        (item.text, str(item.hyperlink))
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem) and item.hyperlink is not None
    ]


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(_control(_run("the 2026 manual")), id="whole-link"),
        pytest.param(
            _run("the ") + _control(_run("2026")) + _run(" manual"), id="part-of-link"
        ),
        pytest.param(
            _control(_run("the ") + _run("2026 ") + _run("manual")), id="several-runs"
        ),
        pytest.param(
            _control(_run("the ") + _control(_run("2026")) + _run(" manual")),
            id="nested-control",
        ),
        pytest.param(
            _inserted(_control(_run("the 2026 manual"))), id="control-in-insertion"
        ),
        pytest.param(
            _control(_run("the ") + _inserted(_run("2026 manual"))),
            id="insertion-in-control",
        ),
        # Word shows the prompt of a control that has not been filled in.
        pytest.param(
            _control(_run("the 2026 manual"), properties="<w:showingPlcHdr/>"),
            id="placeholder-text",
        ),
        # Not part of the link text: text that was moved away, and a text box.
        pytest.param(
            _control(
                _run("the ") + _moved_away(_run("old ")) + _run("2026 manual"),
            ),
            id="moved-away-text",
        ),
        pytest.param(
            _control(_run("the 2026 manual") + _text_box("boxed")), id="text-box"
        ),
    ],
)
@pytest.mark.parametrize("place", ["paragraph", "heading", "list-item", "table-cell"])
def test_link_keeps_the_text_of_a_content_control(
    tmp_path: Path, place: str, content: str
) -> None:
    document = Document()
    if place == "table-cell":
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 1).text = "Other"
        paragraph = table.cell(0, 0).paragraphs[0]
        paragraph.add_run("See ")
    elif place == "heading":
        paragraph = document.add_heading("See ", level=1)
    else:
        style = "List Bullet" if place == "list-item" else None
        paragraph = document.add_paragraph("See ", style=style)
    _add_link(document, paragraph, content)

    doc = _convert(document, tmp_path)

    if place == "table-cell":
        # A plain cell keeps the text of a link, not its target.
        cells = [cell.text for cell in doc.tables[0].data.table_cells]
        assert cells == ["See the 2026 manual", "Other"]
    elif place == "heading":
        assert "See the 2026 manual" in [item.text for item in doc.texts]
    else:
        assert _links(doc) == [("the 2026 manual", URL)]


def test_paragraph_that_is_only_a_link_with_a_content_control(tmp_path: Path) -> None:
    document = Document()
    _add_link(document, document.add_paragraph(), _control(_run("the manual")))

    doc = _convert(document, tmp_path)

    assert doc.export_to_markdown() == f"[the manual]({URL})"


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        pytest.param(
            _run("the ", "<w:b/>") + _run("manual", "<w:i/>"),
            ("the manual", True, False),
            id="mixed-formatting",
        ),
        pytest.param(
            "<w:r><w:t>the</w:t><w:tab/><w:t>2026</w:t><w:br/><w:t>manual</w:t></w:r>",
            ("the\t2026\nmanual", False, False),
            id="tab-and-line-break",
        ),
    ],
)
def test_content_control_reads_like_the_same_runs_directly_in_the_link(
    tmp_path: Path, runs: str, expected: tuple[str, bool, bool]
) -> None:
    """A link is one text item, with the formatting of its first run."""
    document = Document()
    for content in (runs, _control(runs)):
        _add_link(document, document.add_paragraph("See "), content)

    doc = _convert(document, tmp_path)

    links = [
        (
            item.text,
            item.formatting is not None and item.formatting.bold,
            item.formatting is not None and item.formatting.italic,
        )
        for item in doc.texts
        if item.hyperlink is not None
    ]
    assert links == [expected, expected]


def test_empty_or_hidden_content_control_adds_no_link_text(tmp_path: Path) -> None:
    document = Document()
    for control in (_control(""), _control(_run("secret", "<w:vanish/>"))):
        _add_link(
            document,
            document.add_paragraph("See "),
            _run("the ") + control + _run("manual"),
        )

    doc = _convert(document, tmp_path)

    assert _links(doc) == [("the manual", URL), ("the manual", URL)]
