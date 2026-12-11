# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The pylatexenc parsing context shared by every LatexWalker the backend builds."""

from __future__ import annotations

from typing import Any

from docling.backend.latex.constants import MACROS_GLOSSARY_FIELDS

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexwalker import get_default_latex_context_db
    from pylatexenc.macrospec import EnvironmentSpec, MacroSpec

    _PYLATEXENC_AVAILABLE = True
except ImportError:  # pragma: no cover - import-time guard
    _PYLATEXENC_AVAILABLE = False


def _build_context_db() -> Any:
    if not _PYLATEXENC_AVAILABLE:
        return None
    db = get_default_latex_context_db()
    # pylatexenc knows tabular, tabular* and tabularx but not longtable, whose
    # column specification would otherwise stay in the body and be read as the
    # first cell of the table.
    db.add_context_category(
        "docling-tables",
        environments=[EnvironmentSpec("longtable", "[{")],
        macros=[
            MacroSpec("multicolumn", "{{{"),
            MacroSpec("multirow", "[{[{[{"),
        ],
        prepend=True,
    )
    # Layout arguments (width, position, column count) of these environments are
    # not content. Unregistered, they stay in the body and are read as text.
    db.add_context_category(
        "docling-layout-environments",
        environments=[
            EnvironmentSpec(name, args)
            for name, args in (
                ("minipage", "[[[{"),
                ("subfigure", "[[[{"),
                ("subtable", "[[[{"),
                ("wrapfigure", "[{[{"),
                ("wraptable", "[{[{"),
                ("adjustbox", "{"),
                ("adjustwidth", "{{"),
                ("multicols", "{"),
                ("multicols*", "{"),
                ("columns", "["),
                ("column", "[{"),
                ("spacing", "{"),
                ("otherlanguage", "[{"),
                ("otherlanguage*", "[{"),
                ("algorithmic", "["),
            )
        ],
        prepend=True,
    )
    db.add_context_category(
        "docling-metadata-and-bibliography",
        macros=[
            MacroSpec("title", "[{"),
            MacroSpec("affiliation", "{"),
            MacroSpec("affil", "{"),
            MacroSpec("address", "{"),
            MacroSpec("institute", "{"),
            MacroSpec("email", "{"),
            MacroSpec("altaffiliation", "[{"),
            MacroSpec("thanks", "{"),
            MacroSpec("inst", "{"),
            MacroSpec("preprint", "{"),
            MacroSpec("parbox", "[{{"),
            MacroSpec("caption", "*[{"),
            MacroSpec("captionof", "{{"),
            MacroSpec("bibitem", "[{"),
            MacroSpec("bibliographystyle", "{"),
            MacroSpec("newtheorem", "*{[{["),
        ],
        environments=[EnvironmentSpec("thebibliography", "{")],
        prepend=True,
    )
    # pylatexenc does not know hyperref's \href[options]{URL}{text}, so its two
    # arguments would stay in the body and be read as text glued together.
    db.add_context_category(
        "docling-links",
        macros=[MacroSpec("href", "[{{")],
        prepend=True,
    )
    # Consume \tabularnewline's optional star and length so they do not enter cells.
    db.add_context_category(
        "docling-tabularnewline",
        macros=[MacroSpec("tabularnewline", "*[")],
        prepend=True,
    )
    # pylatexenc does not know \index[name]{entry}, so the entry would stay in the
    # body and be read as text. An index entry is not printed where it is written.
    db.add_context_category(
        "docling-index",
        macros=[MacroSpec("index", "[{")],
        prepend=True,
    )
    db.add_context_category(
        "docling-glossaries",
        macros=[
            MacroSpec("newacronym", "*[{{{"),
            MacroSpec("newglossaryentry", "*{{"),
            *[MacroSpec(name, "[{") for name in MACROS_GLOSSARY_FIELDS],
        ],
        prepend=True,
    )
    return db


LATEX_CONTEXT_DB: Any = _build_context_db()
