# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from pathlib import Path

import pytest
from docling_core.transforms.serializer.doclang import DocLangParams
from docling_core.transforms.serializer.latex import LaTeXDocSerializer, LaTeXParams
from docling_core.types.doc import ContentLayer, DocItemLabel, GroupLabel, RichTableCell

from docling.backend.latex_backend import LatexDocumentBackend
from docling.backend.utils.table_spans import MAX_COLSPAN
from docling.datamodel.backend_options import LatexBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult, DoclingDocument, InputDocument
from docling.document_converter import DocumentConverter

from ..test_data_gen_flag import GEN_TEST_DATA
from ..verify_utils import verify_document, verify_export
from .latex_serializer import (
    SourceDocLangSerializer,
    SourceLaTeXDocSerializer,
    SourceLaTeXInlineSerializer,
)

GENERATE = GEN_TEST_DATA
LATEX_DATA_DIR = Path("./tests/data/latex/sources/")


def test_latex_table_parsing():
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{tabular}{cc}
    Header1 & Header2 \\\\
    Row1Col1 & Row1Col2 \\\\
    Row2Col1 & \\%Escaped
    \\end{tabular}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert table.data.num_rows == 3
    assert table.data.num_cols == 2

    # Check content
    cells = [c.text.strip() for c in table.data.table_cells]
    assert "Header1" in cells
    assert "row1col1" not in cells  # Case sensitivity check (should preserve)
    assert "Row1Col1" in cells
    assert "%Escaped" in cells  # Should be unescaped or at least cleanly parsed


def test_latex_table_cell_drops_source_linebreaks():
    latex_content = (
        b"\\documentclass{article}\\begin{document}"
        b"\\begin{tabular}{l}first\n\tsecond \\\\"
        b"\\end{tabular}\\end{document}"
    )
    stream = BytesIO(latex_content)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="table.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()

    assert len(doc.tables) == 1
    assert [cell.text for cell in doc.tables[0].data.table_cells] == ["first second"]


def _convert_latex(latex_content: bytes) -> DoclingDocument:
    stream = BytesIO(latex_content)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="table.tex",
    )
    return LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()


@pytest.mark.parametrize(
    "rule",
    [
        rb"\cline{1-2}",
        rb"\cmidrule(lr){1-2}",
        rb"\cmidrule[0.5pt](lr){1-2}",
        rb"\hline\rule{0pt}{2ex}",
        rb"\specialrule{1pt}{2pt}{2pt}",
        rb"\midrule[0.5pt]",
    ],
)
def test_table_rule_arguments_are_not_cell_text(rule: bytes):
    doc = _convert_latex(
        b"\\documentclass{article}\\usepackage{booktabs}\\begin{document}"
        b"\\begin{tabular}{cc}A & B \\\\ "
        + rule
        + b" C & D\\end{tabular}\\end{document}"
    )

    assert len(doc.tables) == 1
    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert "C" in cells
    assert "D" in cells
    joined = " ".join(cells)
    for leftover in ("1-2", "0pt", "2ex", "1pt", "(lr)", "[0.5pt]"):
        assert leftover not in joined


def test_addlinespace_optional_argument():
    tex = rb"""\documentclass{article}
    \usepackage{booktabs}
    \begin{document}
    \begin{tabular}{rr}
    ID & Count \\
    \addlinespace[2pt]
    1 & 2 \\
    \end{tabular}
    \end{document}"""

    source = DocumentStream(
        name="table.tex",
        stream=BytesIO(tex),
    )

    doc = DocumentConverter().convert(source).document

    cells = [cell.text for cell in doc.tables[0].data.table_cells]

    assert cells == ["ID", "Count", "1", "2"]


def test_addlinespace_without_optional_argument():
    tex = rb"""\documentclass{article}
    \usepackage{booktabs}
    \begin{document}
    \begin{tabular}{rr}
    ID & Count \\
    \addlinespace
    1 & 2 \\
    \end{tabular}
    \end{document}"""

    source = DocumentStream(
        name="table.tex",
        stream=BytesIO(tex),
    )

    doc = DocumentConverter().convert(source).document

    cells = [cell.text for cell in doc.tables[0].data.table_cells]

    assert cells == ["ID", "Count", "1", "2"]


@pytest.mark.parametrize(
    "row",
    [
        rb"Ours & \cellcolor{green!25}79.3",
        rb"Ours & \cellcolor[HTML]{EFEFEF}\textbf{79.3}",
        rb"\rowcolor{gray!20} Ours & 79.3",
        rb"\rowcolor[gray]{0.9}[2pt][2pt] Ours & 79.3",
        rb"\arrayrulecolor{gray}\midrule\arrayrulecolor[gray]{0} Ours & 79.3",
        rb"\doublerulesepcolor{gray} Ours & 79.3",
        rb"Ours & \best{79.3}",
    ],
)
def test_table_color_arguments_are_not_cell_text(row: bytes):
    doc = _convert_latex(
        b"\\documentclass{article}\\usepackage[table]{xcolor}"
        b"\\newcommand{\\best}[1]{\\cellcolor{green!25}#1}\\begin{document}"
        b"\\begin{tabular}{lc}Model & Top-1 \\\\ "
        + row
        + b"\\end{tabular}\\end{document}"
    )

    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cells == ["Model", "Top-1", "Ours", "79.3"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (rb"\phantom{0}9.1", "9.1"),
        (rb"9.1\phantom{0}", "9.1"),
        (rb"5\phantom{$^{*}$}", "5"),
        (rb"\textbf{\phantom{0}9.1}", "9.1"),
        (rb"\zero9.1", "9.1"),
        (rb"\hphantom{0}9.1\vphantom{X}", "9.1"),
    ],
)
def test_phantom_arguments_are_not_read(body: bytes, expected: str):
    doc = _convert_latex(
        rb"\documentclass{article}\newcommand{\zero}{\phantom{0}}\begin{document}"
        + body
        + rb"\begin{tabular}{ll}"
        + body
        + rb" & x\end{tabular}\end{document}"
    )

    assert doc.texts[-1].text == expected
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [expected, "x"]


def test_table_cell_keeps_brackets_after_cellcolor():
    doc = _convert_latex(
        rb"\documentclass{article}\begin{document}"
        rb"\begin{tabular}{lc}Ours & \cellcolor{green!25}[12.3, 15.1]\end{tabular}"
        rb"\end{document}"
    )

    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cells == ["Ours", "[12.3, 15.1]"]


@pytest.mark.parametrize("star", [b"", b"*"])
def test_rowcolors_arguments_are_not_body_text(star: bytes):
    doc = _convert_latex(
        rb"\documentclass{article}\begin{document}Before \rowcolors"
        + star
        + rb"[\hline]{2}{gray!10}{white} after.\end{document}"
    )

    assert " ".join(doc.texts[-1].text.split()) == "Before after."


@pytest.mark.parametrize(
    "cell",
    [
        rb"\scalebox{0.8}{79.3}",
        rb"\scalebox{-1}[1]{79.3}",
        rb"\resizebox{1cm}{!}{79.3}",
        rb"\resizebox*{1cm}{2cm}{79.3}",
        rb"\rotatebox{90}{79.3}",
        rb"\rotatebox[origin=c]{90}{\textbf{79.3}}",
        rb"\raisebox{1.5ex}{79.3}",
        rb"\raisebox{-0.5\height}[0pt][0pt]{79.3}",
        rb"\makebox[2em][r]{79.3}",
        rb"\framebox[2em]{79.3}",
        rb"\adjustbox{max width=2cm}{79.3}",
        rb"\makecell[l]{79.3}",
        rb"\shortstack[l]{79.3}",
        rb"\parbox[t][3cm][s]{2cm}{79.3}",
        rb"\rot{79.3}",
    ],
)
def test_box_arguments_are_not_cell_text(cell: bytes):
    doc = _convert_latex(
        rb"\documentclass{article}\newcommand{\rot}[1]{\rotatebox{90}{#1}}"
        rb"\begin{document}\begin{tabular}{lc}Ours & "
        + cell
        + rb"\end{tabular}\end{document}"
    )

    cells = [c.text for c in doc.tables[0].data.table_cells]
    assert cells == ["Ours", "79.3"]


@pytest.mark.parametrize(
    "box", [rb"\resizebox{\textwidth}{!}", rb"\scalebox{0.85}", rb"\parbox{\textwidth}"]
)
def test_box_around_table_adds_no_text(box: bytes):
    doc = _convert_latex(
        rb"\documentclass{article}\begin{document}\begin{table}"
        + box
        + rb"{\begin{tabular}{lc}Ours & 79.3\end{tabular}}\end{table}\end{document}"
    )

    assert [cell.text for cell in doc.tables[0].data.table_cells] == ["Ours", "79.3"]
    assert [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY] == []


def test_rule_arguments_are_not_body_text():
    doc = _convert_latex(
        b"\\documentclass{article}\\begin{document}"
        b"Before \\cmidrule(lr){2-3} after\\end{document}"
    )

    markdown = doc.export_to_markdown()
    assert "Before" in markdown
    assert "after" in markdown
    assert "(lr)" not in markdown
    assert "2-3" not in markdown


@pytest.mark.parametrize(
    "table",
    [
        rb"\begin{tabular}[t]{lc}Model & Top-1\end{tabular}",
        rb"\begin{tabular*}{\textwidth}[t]{lc}Model & Top-1\end{tabular*}",
        rb"\begin{tabular}{lc}\begin{tabular}[c]{@{}c@{}}Model\end{tabular} & Top-1"
        rb"\end{tabular}",
    ],
)
def test_table_position_is_not_cell_text(table: bytes):
    doc = _convert_latex(
        rb"\documentclass{article}\begin{document}" + table + rb"\end{document}"
    )

    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cells == ["Model", "Top-1"]


def test_latex_table_cells_keep_inline_formulas():
    latex_content = rb"""\documentclass{article}
\newcommand{\mytree}{\ensuremath{\ell{\mathsf T}k}\,}
\begin{document}
\begin{tabular}{ll}
Term & Meaning \\
Sparse graph $G$ & Every subgraph on $n'$ vertices has $\le kn'-\ell$ edges \\
\mytree & A tree \\
\end{tabular}
\end{document}"""
    stream = BytesIO(latex_content)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="rich-table.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()

    assert len(doc.tables) == 1
    grid = doc.tables[0].data.grid
    assert not isinstance(grid[0][0], RichTableCell)
    assert isinstance(grid[1][0], RichTableCell)
    assert isinstance(grid[1][1], RichTableCell)
    assert isinstance(grid[2][0], RichTableCell)
    doc = DoclingDocument.model_validate(doc.model_dump())

    dclg = doc.export_to_doclang()
    assert "<formula>G</formula>" in dclg
    assert r"<formula><![CDATA[\le kn'-\ell]]></formula>" in dclg
    assert r"<formula>\ell{\mathsf T}k</formula>" in dclg

    parsed_latex = (
        LaTeXDocSerializer(
            doc=doc,
            params=LaTeXParams(include_annotations=False, enable_chart_tables=False),
            inline_serializer=SourceLaTeXInlineSerializer(),
        )
        .serialize()
        .text
    )
    assert "Sparse graph $G$" in parsed_latex
    assert r"$\le kn'-\ell$ edges" in parsed_latex
    assert r"$\ell{\mathsf T}k$" in parsed_latex
    assert r"\$G\$" not in parsed_latex


def test_latex_table_environment():
    """Test table environment (wrapper around tabular)"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{table}
    \\begin{tabular}{cc}
    A & B \\\\
    C & D
    \\end{tabular}
    \\caption{Sample table}
    \\end{table}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert len(doc.tables) == 1
    assert [ref.resolve(doc).text for ref in doc.tables[0].captions] == ["Sample table"]


@pytest.mark.parametrize(
    "environment,caption_first",
    [("table", False), ("table", True), ("longtable", True)],
)
def test_latex_table_caption_keeps_inline_formula(
    environment: str, caption_first: bool
):
    caption = r"\caption{Values of $x$}"
    tabular = r"\begin{tabular}{c}A\end{tabular}"
    if environment == "longtable":
        content = rf"\begin{{longtable}}{{c}}{caption}\\ A\\\end{{longtable}}"
    else:
        content = f"{caption}\n{tabular}" if caption_first else f"{tabular}\n{caption}"
        content = rf"\begin{{table}}{content}\end{{table}}"
    source = (
        f"\\documentclass{{article}}\\begin{{document}}{content}\\end{{document}}"
    ).encode()
    stream = BytesIO(source)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="table-caption.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()

    assert len(doc.tables) == 1
    assert len(doc.tables[0].captions) == 1
    cap = doc.tables[0].captions[0].resolve(doc)
    assert cap.label == DocItemLabel.CAPTION
    assert [
        item.text
        for item, _ in doc.iterate_items(root=cap)
        if item.label == DocItemLabel.FORMULA
    ] == ["x"]

    dclg = (
        SourceDocLangSerializer(
            doc=doc,
            params=DocLangParams(
                layers={
                    ContentLayer.BODY,
                    ContentLayer.FURNITURE,
                    ContentLayer.BACKGROUND,
                }
            ),
        )
        .serialize()
        .text
    )
    assert "<caption>" in dclg
    assert "<formula>x</formula>" in dclg

    parsed = (
        SourceLaTeXDocSerializer(
            doc=doc,
            params=LaTeXParams(include_annotations=False, enable_chart_tables=False),
            inline_serializer=SourceLaTeXInlineSerializer(),
        )
        .serialize()
        .text
    )
    assert r"\caption{Values of $x$}" in parsed


def test_latex_empty_table():
    """Test table with no parseable content"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{tabular}{cc}
    \\end{tabular}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()
    assert doc is not None


def test_latex_starred_table_and_figure():
    """Test starred table* and figure* environments"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{table*}
    \\begin{tabular}{c}
    Wide table
    \\end{tabular}
    \\end{table*}
    \\begin{figure*}
    \\includegraphics{wide.png}
    \\end{figure*}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert len(doc.tables) >= 1
    assert len(doc.pictures) >= 1


_LONGTABLE_FIRST_HEAD = r"\caption{Units}\\ \hline Item & Qty \\ \hline \endfirsthead"
_LONGTABLE_HEAD = r"""\caption[]{Units (continued)}\\
\multicolumn{2}{c}{Continued from previous page} \\ Item & Qty \\ \endhead"""
_LONGTABLE_FOOT = r"\multicolumn{2}{r}{Continued on next page} \\ \endfoot"
_LONGTABLE_LAST_FOOT = r"\hline Total & 7 \\ \endlastfoot"
_LONGTABLE_BODY = r"Widgets & 3 \\ Gears & 4 \\"


@pytest.mark.parametrize(
    "content,expected_rows",
    [
        pytest.param(
            [
                _LONGTABLE_FIRST_HEAD,
                _LONGTABLE_HEAD,
                _LONGTABLE_FOOT,
                _LONGTABLE_LAST_FOOT,
                _LONGTABLE_BODY,
            ],
            [["Item", "Qty"], ["Widgets", "3"], ["Gears", "4"], ["Total", "7"]],
            id="all-sections",
        ),
        pytest.param(
            [
                _LONGTABLE_HEAD,
                _LONGTABLE_FIRST_HEAD,
                _LONGTABLE_LAST_FOOT,
                _LONGTABLE_FOOT,
                _LONGTABLE_BODY,
            ],
            [["Item", "Qty"], ["Widgets", "3"], ["Gears", "4"], ["Total", "7"]],
            id="sections-in-another-order",
        ),
        pytest.param(
            [_LONGTABLE_FIRST_HEAD, r"Total & 7 \\ \endfoot", _LONGTABLE_BODY],
            [["Item", "Qty"], ["Widgets", "3"], ["Gears", "4"], ["Total", "7"]],
            id="foot-on-every-page-is-after-the-body",
        ),
        pytest.param(
            [
                r"\caption{Units}\\ Item & Qty \endhead Total & 7 \endfoot",
                r"Widgets & 3 \\ Gears & 4",
            ],
            [["Item", "Qty"], ["Widgets", "3"], ["Gears", "4"], ["Total", "7"]],
            id="section-marker-ends-the-row",
        ),
        pytest.param(
            [
                r"\caption{Units}\\ Item & Qty \\ \multicolumn{2}{c}{} \endhead",
                _LONGTABLE_BODY,
            ],
            [["Item", "Qty"], ["", ""], ["Widgets", "3"], ["Gears", "4"]],
            id="empty-span-stays-in-its-section",
        ),
    ],
)
def test_latex_longtable_repeated_rows(content: list[str], expected_rows):
    """The rows for page breaks are not data: the table reads as on one page."""
    source = "\n".join(
        [
            r"\documentclass{article}\begin{document}\begin{longtable}{lr}",
            *content,
            r"\end{longtable}\end{document}",
        ]
    ).encode()
    stream = BytesIO(source)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="longtable.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()

    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert [[cell.text for cell in row] for row in table.data.grid] == expected_rows
    assert [ref.resolve(doc).text for ref in table.captions] == ["Units"]


def test_latex_table_wrappers_are_tables():
    """tabular*, tabularx and longtable are parsed as tables, columns intact."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tabular*}{\textwidth}{lr}
    Key & Value \\
    Left & Right \\
    \end{tabular*}
    \begin{tabularx}{\textwidth}{lX}
    Name & Description \\
    Alpha & First row \\
    \end{tabularx}
    \begin{longtable}[c]{cc}
    Item & Qty \\
    \endhead
    Widgets & 3 \\
    \end{longtable}
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert len(doc.tables) == 3
    # The table parser still appends an empty row for the whitespace after the
    # final row separator, for every environment; only the rows with content
    # are compared here.
    rows = [
        [
            [cell.text.strip() for cell in row]
            for row in table.data.grid
            if any(cell.text.strip() for cell in row)
        ]
        for table in doc.tables
    ]
    assert rows == [
        [["Key", "Value"], ["Left", "Right"]],
        [["Name", "Description"], ["Alpha", "First row"]],
        [["Item", "Qty"], ["Widgets", "3"]],
    ]


def test_latex_multicolumn_table():
    """Test \\multicolumn in a tabular environment produces correct column span."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tabular}{ccc}
    \multicolumn{2}{c}{Merged Header} & Right \\
    A & B & C \\
    \end{tabular}
    \end{document}
    """
    doc = _convert_latex_table(latex_content)

    assert len(doc.tables) == 1
    table = doc.tables[0].data
    assert table.num_rows == 2
    assert table.num_cols == 3
    assert [[c.text for c in row] for row in table.grid] == [
        ["Merged Header", "Merged Header", "Right"],
        ["A", "B", "C"],
    ]
    merged = next(c for c in table.table_cells if c.text == "Merged Header")
    assert merged.col_span == 2
    assert merged.row_span == 1


def test_latex_multirow_table():
    """Test \\multirow in a tabular environment produces correct row span."""
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tabular}{cc}
    \multirow{2}{*}{Tall Cell} & Top \\
    & Bottom \\
    \end{tabular}
    \end{document}
    """
    doc = _convert_latex_table(latex_content)

    assert len(doc.tables) == 1
    table = doc.tables[0].data
    assert table.num_rows == 2
    assert table.num_cols == 2
    assert [[c.text for c in row] for row in table.grid] == [
        ["Tall Cell", "Top"],
        ["Tall Cell", "Bottom"],
    ]
    tall = next(c for c in table.table_cells if c.text == "Tall Cell")
    assert tall.row_span == 2
    assert tall.col_span == 1


def _convert_latex_table(latex_content: bytes) -> DoclingDocument:
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    return backend.convert()


@pytest.mark.parametrize(
    "rows_end",
    [rb"\\", rb"\\ \hline", rb"\\ \bottomrule"],
    ids=["linebreak", "hline", "bottomrule"],
)
def test_latex_table_without_empty_last_row(rows_end: bytes):
    """A table whose last row ends with \\ has no empty row after it."""
    doc = _convert_latex_table(
        rb"\documentclass{article}\usepackage{booktabs}\begin{document}"
        rb"\begin{tabular}{cc}" + b"\n"
        rb"Model & Score \\" + b"\n"
        rb"Base & 1.0 " + rows_end + b"\n"
        rb"\end{tabular}\end{document}"
    )

    table = doc.tables[0].data
    assert table.num_rows == 2
    assert [[cell.text for cell in row] for row in table.grid] == [
        ["Model", "Score"],
        ["Base", "1.0"],
    ]


@pytest.mark.parametrize(
    "row_end",
    [rb"\tabularnewline", rb"\tabularnewline[2pt]", rb"\tabularnewline*"],
    ids=["tabularnewline", "with-length", "starred"],
)
def test_latex_table_tabularnewline_row_end(row_end: bytes) -> None:
    doc = _convert_latex_table(
        rb"\documentclass{article}\begin{document}"
        rb"\begin{tabular}{cc}"
        rb"Model & Score "
        + row_end
        + rb" Base & 1.0 "
        + row_end
        + rb"\end{tabular}\end{document}"
    )

    table = doc.tables[0].data
    assert table.num_rows == 2
    assert [[cell.text for cell in row] for row in table.grid] == [
        ["Model", "Score"],
        ["Base", "1.0"],
    ]


def test_latex_table_escaped_ampersand_stays_in_cell() -> None:
    doc = _convert_latex_table(
        rb"\documentclass{article}\begin{document}"
        rb"\begin{tabular}{cc}"
        rb"Johnson \& Johnson & Pharma \\"
        rb"Acme&R\&D \\"
        rb"\end{tabular}\end{document}"
    )

    table = doc.tables[0].data
    assert [[cell.text for cell in row] for row in table.grid] == [
        ["Johnson & Johnson", "Pharma"],
        ["Acme", "R&D"],
    ]


@pytest.mark.parametrize(
    "latex_content",
    [
        rb"\begin{tabular}{c}\multicolumn{1000000}{c}{x}\end{tabular}",
        rb"\begin{tabular}{c}\multicolumn{" + b"9" * 5000 + rb"}{c}{x}\end{tabular}",
        rb"\begin{tabular}{cc}\multicolumn{1000000}{c}{x} & y \\ a & b"
        rb"\end{tabular}",
    ],
    ids=["large", "too-many-digits", "before-a-cell"],
)
def test_latex_multicolumn_span_is_clamped(latex_content: bytes):
    doc = _convert_latex_table(latex_content)

    table = doc.tables[0].data
    assert table.num_cols < 2 * MAX_COLSPAN
    assert all(c.end_col_offset_idx <= table.num_cols for c in table.table_cells)


@pytest.mark.parametrize(
    "latex_content",
    [
        b"\\begin{tabular}{cc}\nA & B \\\\\n1 & 2 \\\\\n\\end{tabular}",
        b"\\begin{tabular}{cc}\n\\hline\nA & B \\\\ \\hline\n1 & 2 \\\\\n\\hline\n"
        b"\\end{tabular}",
        b"\\begin{tabular}{cc}\n\\toprule\nA & B \\\\\n\\midrule\n1 & 2 \\\\ % last row\n"
        b"\\bottomrule\n\\end{tabular}",
    ],
    ids=["trailing-row-break", "hline", "booktabs-and-comment"],
)
def test_latex_trailing_row_break_adds_no_empty_row(latex_content: bytes):
    doc = _convert_latex_table(latex_content)

    table = doc.tables[0].data
    assert table.num_rows == 2
    assert [c.text for c in table.table_cells] == ["A", "B", "1", "2"]


def test_latex_table_formatting_in_cells():
    """Test that LaTeX formatting commands in multicolumn/multirow cells
    produce clean text, not raw LaTeX syntax (issue #3199)."""
    latex_content = rb"""
    \documentclass{article}
    \usepackage{multirow}
    \begin{document}
    \begin{tabular}{ccc}
    \multicolumn{2}{c}{\textbf{Bold Header}} & Plain \\
    \multicolumn{2}{c}{\textit{Italic Header}} & Other \\
    \multicolumn{2}{c}{\tiny Small Text} & More \\
    \multicolumn{2}{c}{\textbf{\textit{Both}}} & End \\
    \multirow{2}{*}{\textbf{Bold Cell}} & A & B \\
    & C & D \\
    \end{tabular}
    \end{document}
    """
    doc = _convert_latex_table(latex_content)

    assert len(doc.tables) == 1
    table = doc.tables[0].data
    assert table.num_rows == 6
    assert table.num_cols == 3
    assert [[c.text for c in row] for row in table.grid] == [
        ["Bold Header", "Bold Header", "Plain"],
        ["Italic Header", "Italic Header", "Other"],
        ["Small Text", "Small Text", "More"],
        ["Both", "Both", "End"],
        ["Bold Cell", "A", "B"],
        ["Bold Cell", "C", "D"],
    ]
    cells = [c.text.strip() for c in table.table_cells]
    assert not any("\\textbf" in c for c in cells), f"raw LaTeX in cells: {cells}"
    assert not any("\\textit" in c for c in cells), f"raw LaTeX in cells: {cells}"
    assert not any("\\tiny" in c for c in cells), f"raw LaTeX in cells: {cells}"


def test_latex_multicolumn_and_multirow_with_preceding_text():
    """Regression test for issue #5588: preceding text must not break spans."""
    latex_content = rb"""
    \documentclass{article}
    \usepackage{multirow}
    \begin{document}
    \section{Results}
    This introductory paragraph precedes the table and shifts AST node offsets
    well past zero, which previously broke source-relative brace slicing.

    \begin{tabular}{llc}
    \multicolumn{2}{c}{Grouped} & Score \\
    Model & Variant & BLEU \\
    \multirow{2}{*}{BERT} & Base & 28.4 \\
     & Large & 30.1 \\
    \end{tabular}
    \end{document}
    """
    doc = _convert_latex_table(latex_content)

    assert len(doc.tables) == 1
    table = doc.tables[0].data
    assert table.num_rows == 4
    assert table.num_cols == 3
    assert [[c.text for c in row] for row in table.grid] == [
        ["Grouped", "Grouped", "Score"],
        ["Model", "Variant", "BLEU"],
        ["BERT", "Base", "28.4"],
        ["BERT", "Large", "30.1"],
    ]
    grouped = next(c for c in table.table_cells if c.text == "Grouped")
    assert grouped.col_span == 2
    assert grouped.row_span == 1
    bert = next(c for c in table.table_cells if c.text == "BERT")
    assert bert.row_span == 2
    assert bert.col_span == 1


def test_latex_span_macros_optional_args_shorthand_nesting_and_math():
    """Test \\multirow optional args, shorthand syntax, nested spans, and math."""
    latex_content = rb"""
    \documentclass{article}
    \usepackage{multirow}
    \begin{document}
    Some text before the table.
    \begin{tabular}{ccc}
    \multicolumn{2}{c}{\multirow[t]{2}[1]{*}[1mm]{Big}} & Top \\
    \multicolumn{2}{c}{} & Mid \\
    \multicolumn2c{Compact} & \multirow{2}{*}{$x^2$} \\
    A & B & \\
    \end{tabular}
    \end{document}
    """
    doc = _convert_latex_table(latex_content)

    assert len(doc.tables) == 1
    table = doc.tables[0].data
    assert table.num_rows == 4
    assert table.num_cols == 3

    big = next(c for c in table.table_cells if c.text == "Big")
    assert (big.col_span, big.row_span) == (2, 2)

    compact = next(c for c in table.table_cells if c.text == "Compact")
    assert (compact.col_span, compact.row_span) == (2, 1)

    math_cell = table.grid[2][2]
    assert math_cell.row_span >= 1
    # Underlying cell spans rows 2..4 and col 2..3 (stored as RichTableCell).
    span_math_cells = [
        c
        for c in table.table_cells
        if c.start_row_offset_idx == 2 and c.start_col_offset_idx == 2
    ]
    assert len(span_math_cells) == 1
    assert span_math_cells[0].row_span == 2
    assert span_math_cells[0].col_span == 1
    assert table.grid[0][0].text == "Big"
    assert table.grid[1][0].text == "Big"
    assert table.grid[1][1].text == "Big"
    assert table.grid[1][2].text == "Mid"
    assert table.grid[2][0].text == "Compact"
    assert table.grid[3][0].text == "A"
    assert table.grid[3][1].text == "B"
    assert "x^2" in doc.export_to_markdown()


@pytest.mark.parametrize(
    "cell",
    [
        rb"\textbf{\multirow{2}{*}{75.1}}",
        rb"{\multirow{2}{*}{75.1}}",
        rb"{\bf \multirow{2}{*}{75.1}}",
        rb"\textbf{\textit{\multirow{2}{*}{75.1}}}",
        rb"\multicolumn{1}{c}{\textbf{\multirow{2}{*}{75.1}}}",
    ],
)
def test_latex_multirow_in_text_style(cell: bytes):
    """A styled \\multirow spans rows and keeps its arguments out of the text."""
    doc = _convert_latex_table(
        rb"\documentclass{article}\usepackage{multirow}\begin{document}"
        rb"\begin{tabular}{lll}RAG & " + cell + rb" & 5 \\ BART & & 6 \\"
        rb"\end{tabular}\end{document}"
    )
    table = doc.tables[0]

    assert [(c.text, c.row_span) for c in table.data.table_cells] == [
        ("RAG", 1),
        ("75.1", 2),
        ("5", 1),
        ("BART", 1),
        ("6", 1),
    ]


def test_latex_multirow_with_other_group_content():
    """Text beside a \\multirow in the same group is not lost."""
    doc = _convert_latex_table(
        rb"\documentclass{article}\usepackage{multirow}\begin{document}"
        rb"\begin{tabular}{lll}RAG & {\multirow{2}{*}{a} b} & 5 \\ BART & & 6 \\"
        rb"\end{tabular}\end{document}"
    )
    table = doc.tables[0]

    text = table.data.table_cells[1].text
    assert "a" in text and "b" in text
