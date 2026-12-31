# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import time
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import ContentLayer, DocItemLabel, DoclingDocument

from docling.backend.latex.utils.siunitx import declared_units
from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.document_converter import DocumentConverter


def _convert(body: str, preamble: str = "") -> DoclingDocument:
    source = (
        "\\documentclass{article}\n"
        f"{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"
    ).encode()
    in_doc = InputDocument(
        path_or_stream=BytesIO(source),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(source))
    return backend.convert()


def _body_text(body: str, preamble: str = "") -> str:
    texts = []
    for item in _convert(body, preamble).texts:
        if item.content_layer == ContentLayer.BODY:
            texts.append(item.text)
    return "\n".join(texts)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (r"\SI{5}{\milli\gram}", "5 mg"),
        (r"\qty{5}{\gram}", "5 g"),
        (r"\SI{4}{kg}", "4 kg"),
        (r"\SI[per-mode=symbol]{5}{\metre\per\second}", "5 m/s"),
        (r"\SI{5 \pm 1}{\percent}", "5 ± 1 %"),
        (r"\SIrange{1}{2}{\metre}", "1 m to 2 m"),
        (r"\qtylist{1;2;3}{\second}", "1 s, 2 s and 3 s"),
        (r"\SIlist{1;2}{\metre}", "1 m and 2 m"),
        (r"\SI{5}{\milli\barn}", "5 mb"),
        (r"\SI{5}{\um}", "5 µm"),
        (r"\qty{2}{V_{pp}}", "2 V_pp"),
        (r"\si{\kilo\gram\metre\per\second\squared}", "kg m/s^2"),
        (r"\unit{\per\cubic\centi\metre}", "/cm^3"),
        (r"\unit{\metre\tothe{4}}", "m^4"),
        (r"\unit[detect-all]{\metre}", "m"),
        (r"\qty{2}{\bar}", "2 bar"),
        (r"\SI{5}{\text{kg}}", "5 kg"),
        (r"\SI{5}{\mathrm{m}^{2}/s}", "5 m^2/s"),
        (r"\textbf{\SI{5}{\milli\gram}}", "5 mg"),
        (r"a \SI{5}{$\mu$m} gap", r"a 5 $\mu$m gap"),
    ],
)
def test_siunitx_macros_keep_the_unit(body: str, expected: str):
    assert _body_text(body) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (r"Gain: \numrange{10}{30}\%.", "Gain: 10 to 30%."),
        (r"\textbf{\numrange[round-mode=places]{0.1}{0.8}}", "0.1 to 0.8"),
        ("\\numrange{8}%\n  {16} threads", "8 to 16 threads"),
        (r"\numrange{}{4} and \numrange{5}{}", "4 and 5"),
        (r"\numrange{1} left", "1 left"),
        (r"\numrange{1}", "1"),
        (r"\numrange{10}{\textbf{30}}", "10 to 30"),
        (r"\numrange{10}{\textbf{30}", "1030"),
        (r"\numrange[opt]extra{1}{2}", "[opt]extra12"),
        (r"\numrange{A}{B}", "AB"),
        (r"\numrange{1}{\cite{Ref2}}", r"1\cite{Ref2}"),
        (r"\numrange{\ensuremath{}}{3}", "3"),
        (r"\numrange{1e-5}{1e-3}", "1e-5 to 1e-3"),
    ],
)
def test_numrange_keeps_the_endpoints_apart(body: str, expected: str):
    assert _body_text(body) == expected


def test_numrange_in_a_table_cell():
    doc = _convert(r"\begin{tabular}{ll}A & \numrange{16}{32}\\\end{tabular}")
    assert doc.tables[0].data.table_cells[1].text == "16 to 32"
    assert "16 to 32" in doc.export_to_markdown()


def test_numrange_preserves_an_optional_argument_on_fallback():
    preamble = r"\newcommand{\valueA}[1][8]{#1}"
    assert _body_text(r"\numrange{\valueA[42]}{A}", preamble) == "42A"


def test_numrange_with_a_macro_endpoint_in_text():
    assert _body_text(r"\numrange{\lo}{30}", r"\newcommand{\lo}{10}") == "10 to 30"


def test_numrange_with_a_macro_endpoint_in_a_table():
    preamble = r"\newcommand{\lo}{10}"
    value = r"\numrange{\lo}{30}"
    doc = _convert(r"\begin{tabular}{ll}A & " + value + r"\\\end{tabular}", preamble)
    assert doc.tables[0].data.table_cells[1].text == "10 to 30"
    assert "10 to 30" in doc.export_to_markdown()


def test_numrange_alias():
    preamble = r"\newcommand{\nr}{\numrange}"
    assert _body_text(r"\nr{1}{2} and \nr[round-mode=places]{3}{4}", preamble) == (
        "1 to 2 and 3 to 4"
    )


@pytest.mark.parametrize(
    ("body", "low", "high"),
    [
        (r"\numrange{$10$}{$30$}", "10", "30"),
        (r"\textbf{\numrange{$x_1$}{$x_2$}}", "x_1", "x_2"),
    ],
)
def test_numrange_keeps_inline_formulas(body: str, low: str, high: str):
    doc = _convert(body)
    assert doc.export_to_markdown() == f"${low}$ to ${high}$"
    assert [item.text for item in doc.texts if item.label == DocItemLabel.FORMULA] == [
        low,
        high,
    ]


def test_numrange_leaves_a_following_section_alone():
    doc = _convert(r"\numrange{1}{\section{2}}")
    assert doc.export_to_markdown() == "1\n\n## 2"


def test_numrange_defined_in_the_source_keeps_the_following_group():
    preamble = r"""
\newcommand{\numrange}[1]{Group #1}
\newcommand{\result}{\numrange{A} {\textbf{approved}}}
"""
    assert _body_text(r"\result", preamble) == "Group A approved"


def test_numrange_in_an_input_file_respects_the_main_definition(tmp_path: Path):
    (tmp_path / "part.tex").write_text(r"\numrange{A} {approved}", encoding="utf-8")
    main = tmp_path / "main.tex"
    main.write_text(
        r"""\documentclass{article}
\newcommand{\numrange}[1]{Group #1}
\begin{document}
\input{part}
\end{document}""",
        encoding="utf-8",
    )
    doc = DocumentConverter(allowed_formats=[InputFormat.LATEX]).convert(main).document
    assert doc.export_to_markdown() == "Group A approved"


@pytest.mark.parametrize(
    "definition",
    [r"\def\numrange#1#2{#2/#1}", r"\DeclareRobustCommand{\numrange}[2]{#2/#1}"],
)
def test_unexpanded_numrange_definition_is_not_a_siunitx_range(definition: str):
    # These definitions do not expand, but their arguments must not gain a "to".
    assert _body_text(r"\numrange{1}{2}", definition) == "12"


def test_siunitx_units_stay_in_table_cells():
    doc = _convert(
        r"\begin{tabular}{ll} A & \SI{5}{\milli\gram} \\ "
        r"B & \SI{5}{\gram} \\ \end{tabular}"
    )

    cells = [cell.text for cell in doc.tables[0].data.table_cells]
    assert cells == ["A", "5 mg", "B", "5 g"]


@pytest.mark.parametrize(
    ("preamble", "body", "expected"),
    [
        (
            r"\newcommand{\speed}[1]{\SI{#1}{\metre\per\second}}",
            r"At \speed{3}.",
            "At 3 m/s.",
        ),
        (
            r"\newcommand{\kms}{\kilo\metre\per\second}",
            r"At \SI{3}{\kms}.",
            "At 3 km/s.",
        ),
        (r"\DeclareSIUnit\molar{M}", r"\SI{3}{\milli\molar}", "3 mM"),
        (r"\DeclareSIUnit[x=y]{\kmh}{\kilo\metre\per\hour}", r"\SI{3}{\kmh}", "3 km/h"),
        (
            r"\DeclareSIUnit\cells{\text{cells}}",
            r"\SI{3}{\cells\per\metre}",
            "3 cells/m",
        ),
        ("", r"\SI{3}{\milli\molar}", "3 mmolar"),
        (r"% \DeclareSIUnit\metre{X}", r"\SI{3}{\metre}", "3 m"),
    ],
)
def test_siunitx_with_document_macros(preamble: str, body: str, expected: str):
    assert _body_text(body, preamble) == expected


@pytest.mark.parametrize(
    ("preamble", "body", "expected"),
    [
        (
            r"\newcommand{\SI}{Supporting Info}",
            r"See \SI, page 2.",
            "See Supporting Info, page 2.",
        ),
        (r"\newcommand{\qty}[1]{(#1)}", r"Two \qty{ab} apples", "Two (ab) apples"),
        (r"\newcommand{\qty}[1]{(#1)}", r"A \qty{ab}{cd} end", "A (ab)cd end"),
        (r"\newcommand{\SI}[3]{#1-#2-#3}", r"A \SI{a}{b}{c} end", "A a-b-c end"),
        ("", r"See the \SI [12] here", "See the [12] here"),
        ("", r"A \unit[5]{kg} mass", "A 5 kg mass"),
    ],
)
def test_siunitx_names_used_by_other_packages_lose_no_text(
    preamble: str, body: str, expected: str
):
    assert _body_text(body, preamble) == expected


def test_unit_declaration_search_is_fast_on_long_whitespace():
    source = "\\DeclareSIUnit" + " " * 50_000 + "x"
    start = time.perf_counter()
    assert declared_units(source) == {}
    assert time.perf_counter() - start < 1
