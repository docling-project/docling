# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Macros that ``\\input`` files define."""

from docling_core.types.doc import ContentLayer

from docling.document_converter import DocumentConverter


def test_latex_macros_from_input_files(tmp_path):
    """Macros that an \\input file defines expand in the whole document."""
    (tmp_path / "macros.tex").write_text(
        "\\newcommand{\\method}{RAG-Token}\n"
        "\\newcommand{\\data}[1]{Corpus-#1}\n"
        "\\def\\model{BaseNet}\n"
        "\\newcommand{\\venue}{Draft}\n"
        "\\input{more}\n"
    )
    # The file also inputs its parent: the cycle must be skipped.
    (tmp_path / "more.tex").write_text("\\newcommand{\\metric}{F1}\n\\input{macros}\n")
    (tmp_path / "results.tex").write_text(
        "\\begin{tabular}{ll}\n\\method{} & 44.1 \\\\\n"
        "\\method{}-BM25 & 29.7 \\\\\n\\end{tabular}\n"
    )
    main_file = tmp_path / "main.tex"
    main_file.write_text(
        "\\documentclass{article}\n\\input{macros}\n"
        "\\renewcommand{\\venue}{NeurIPS}\n\\begin{document}\n"
        "We compare \\method{} with \\model{} on \\data{small} by \\metric{} "
        "for \\venue{}.\n\n\\input{results}\n\\end{document}\n"
    )

    doc = DocumentConverter().convert(main_file).document

    # The main file redefines \venue after it reads the macro file.
    assert (
        "We compare RAG-Token with BaseNet on Corpus-small by F1 for NeurIPS."
        in doc.export_to_markdown()
    )
    assert [cell.text for cell in doc.tables[0].data.table_cells] == [
        "RAG-Token",
        "44.1",
        "RAG-Token-BM25",
        "29.7",
    ]


def test_latex_input_file_redefines_builtin_macro(tmp_path):
    """A built-in macro that an \\input file redefines takes no argument."""
    (tmp_path / "macros.tex").write_text("\\newcommand{\\c}{CLIP}\n\\def\\v{ViT}\n")
    main_file = tmp_path / "main.tex"
    main_file.write_text(
        "\\documentclass{article}\n\\input{macros}\n\\begin{document}\n"
        "The \\c{} model has a \\v $x$ encoder.\n\\end{document}\n"
    )

    doc = DocumentConverter().convert(main_file).document

    assert doc.export_to_markdown() == "The CLIP model has a ViT$x$ encoder."


def test_latex_input_file_redefines_siunitx_macro(tmp_path):
    """A siunitx name that an \\input file redefines takes only its own arguments."""
    (tmp_path / "macros.tex").write_text("\\newcommand{\\SI}[1]{Section S#1}\n")
    main_file = tmp_path / "main.tex"
    main_file.write_text(
        "\\documentclass{article}\n\\input{macros}\n\\begin{document}\n"
        "See \\SI{2}{kept} end.\n\\end{document}\n"
    )

    doc = DocumentConverter().convert(main_file).document

    assert doc.export_to_markdown() == "See Section S2kept end."


def test_latex_alias_from_an_input_file(tmp_path):
    """An alias is replaced in each file, and the main file definition wins."""
    (tmp_path / "defs.tex").write_text(
        r"\newcommand{\tbf}{\textbf}\newcommand{\own}{\textit}"
    )
    (tmp_path / "body.tex").write_text(r"In \iffalse old \fi\tbf{two}.")
    main = tmp_path / "main.tex"
    main.write_text(
        r"\documentclass{article}\input{defs}\renewcommand{\own}[1]{<#1>}"
        r"\begin{document}\tbf{one} \own{x} \verb|\tbf{v}|" + "\n\n"
        r"\input{body}\end{document}"
    )

    doc = DocumentConverter().convert(main).document

    texts = [t.text for t in doc.texts if t.content_layer == ContentLayer.BODY]
    assert texts == [r"one <x> \tbf{v}", "In two."]
