# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from typing import Literal

MACROS_NEWCOMMAND = frozenset(["newcommand", "renewcommand", "providecommand"])

MACROS_METADATA = frozenset(
    [
        "title",
        "author",
        "date",
        "affiliation",
        "affil",
        "address",
        "institute",
        "email",
        "altaffiliation",
        "thanks",
        "footnote",
        "preprint",
    ]
)

MACROS_INLINE_VERBATIM = frozenset(["%", "$", "&", "#", "_", "{", "}", "~"])

# Each macro gives its argument this formatting; \texttt makes it inline code.
TEXT_FORMATTING_BY_MACRO: dict[str, dict[str, object]] = {
    "textbf": {"bold": True},
    "textit": {"italic": True},
    "emph": {"italic": True},
    "underline": {"underline": True},
    "uline": {"underline": True},
    "sout": {"strikethrough": True},
    "st": {"strikethrough": True},
    "textsubscript": {"script": "sub"},
    "textsuperscript": {"script": "super"},
}

MACROS_CODE = frozenset(["texttt"])

MACROS_TEXT_FORMATTING = frozenset(TEXT_FORMATTING_BY_MACRO) | MACROS_CODE

# \href{url}{text}, \url{url} and \hyperref[label]{text}.
MACROS_LINK = frozenset(["href", "url", "hyperref"])

MACROS_CITATION_VARIANTS = frozenset(
    ["citealt", "citeauthor", "citeyear", "pageref", "autoref", "cref", "Cref", "vref"]
)

MACROS_CITATION = frozenset(["cite", "citep", "citet", "ref", "eqref"]) | (
    MACROS_CITATION_VARIANTS
)

MACROS_COLOR = frozenset(["color", "definecolor", "colorlet"])

MACROS_COLOR_INLINE = frozenset(["textcolor", "colorbox"])

MACROS_STRUCTURAL = frozenset(
    [
        "section",
        "subsection",
        "subsubsection",
        "chapter",
        "part",
        "paragraph",
        "subparagraph",
        "caption",
        "captionof",
        "label",
        "includegraphics",
        "bibliography",
        "title",
        "author",
        "date",
        "affiliation",
        "affil",
        "address",
        "institute",
        "email",
        "altaffiliation",
        "thanks",
        "preprint",
        "maketitle",
        "footnote",
        "marginpar",
        "textsc",
        "textsf",
        "textrm",
        "textnormal",
        "mbox",
        "newline",
        "hfill",
        "break",
        "centering",
        "textcolor",
        "colorbox",
        "item",
        "input",
        "include",
    ]
)

MACROS_HEADING = frozenset(
    [
        "part",
        "chapter",
        "section",
        "subsection",
        "subsubsection",
        "paragraph",
        "subparagraph",
    ]
)

# The depth of each sectioning command, as in LaTeX. `\section` is heading level
# 1, or `\chapter` or `\part` when the document uses them (see
# `LatexDocumentBackend._set_heading_ranks`).
HEADING_RANKS: dict[str, int] = {
    "part": 0,
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
    "paragraph": 5,
    "subparagraph": 6,
}

MACROS_TEXT_STYLE = frozenset(["textsc", "textsf", "textrm", "textnormal", "mbox"])

MACROS_IGNORED = frozenset(
    [
        "documentclass",
        "usepackage",
        "geometry",
        "hypersetup",
        "lstset",
        "bibliographystyle",
        "newcommand",
        "renewcommand",
        "def",
        "let",
        "edef",
        "gdef",
        "xdef",
        "newenvironment",
        "renewenvironment",
        "DeclareMathOperator",
        "DeclareMathSymbol",
        "setlength",
        "setcounter",
        "addtolength",
        "color",
        "definecolor",
        "colorlet",
        "AtBeginDocument",
        "AtEndDocument",
        "newlength",
        "newcounter",
        "newif",
        "providecommand",
        "DeclareOption",
        "RequirePackage",
        "ProvidesPackage",
        "LoadClass",
        "makeatletter",
        "makeatother",
        "NeedsTeXFormat",
        "ProvidesClass",
        "DeclareRobustCommand",
        "newtheorem",
        "theoremstyle",
        "newtheoremstyle",
        "documentstyle",
        "pagestyle",
        "thispagestyle",
        "pagenumbering",
        "tableofcontents",
        "listoffigures",
        "listoftables",
        "appendix",
        "cleardoublepage",
        "clearpage",
        "newpage",
        "markboth",
        "markright",
        "lhead",
        "rhead",
        "cfoot",
        "hyphenation",
        "overfullrule",
        "protect",
        # Drawing commands. Their arguments are lengths and column ranges, not
        # text. pylatexenc only drops them when the argument spec is known.
        "cline",
        "cmidrule",
        "toprule",
        "midrule",
        "bottomrule",
        "specialrule",
        "rule",
        # Table colors, dropped for the same reason.
        "cellcolor",
        "rowcolor",
        "rowcolors",
        "arrayrulecolor",
        "doublerulesepcolor",
        "index",
        "newacronym",
        "newglossaryentry",
    ]
)

MACROS_ACCENTS = frozenset(
    ["'", '"', "^", "`", "~", "=", ".", "c", "d", "b", "H", "k", "r", "t", "u", "v"]
)

# Text-mode letters typed as macros without an argument, e.g. \o (ø), \ss (ß).
MACROS_LETTERS = frozenset(
    ["o", "O", "l", "L", "i", "j", "ss", "aa", "AA", "ae", "AE", "oe", "OE"]
)

# Text-mode symbols typed as macros without an argument, e.g. \S (§), \ldots (…).
# latex2text drops several of these, so they are listed here. \textbullet is
# left out: a list item's \item[\textbullet] label stands for the default marker.
MACROS_TEXT_SYMBOLS: dict[str, str] = {
    "ldots": "…",
    "dots": "…",
    "textellipsis": "…",
    "S": "§",
    "P": "¶",
    "textbackslash": "\\",
    "textasciitilde": "~",
    "textasciicircum": "^",
    "textless": "<",
    "textgreater": ">",
    "textbar": "|",
    "textunderscore": "_",
    "textbraceleft": "{",
    "textbraceright": "}",
    "textdollar": "$",
    "copyright": "©",
    "textcopyright": "©",
    "textregistered": "®",
    "texttrademark": "™",
    "pounds": "£",
    "textsterling": "£",
    "euro": "€",
    "texteuro": "€",
    "dag": "†",
    "ddag": "‡",
    "textdagger": "†",
    "textdaggerdbl": "‡",
    "textendash": "\u2013",
    "textemdash": "\u2014",
    "textdegree": "°",
    "TeX": "TeX",
    "LaTeX": "LaTeX",
    "LaTeXe": "LaTeX2e",
}

# These macros start a new paragraph, so text on each side must not join.
MACROS_PARAGRAPH_BREAK = frozenset(
    [
        "par",
        "newpage",
        "clearpage",
        "cleardoublepage",
    ]
)

# These macros take the place of a space between two words, even when the
# source has no space after the macro name.
MACROS_WORD_SEPARATOR = frozenset(
    [
        "linebreak",
        "\\",
        "quad",
        "qquad",
        "enspace",
        "enskip",
        "thinspace",
        "hspace",
    ]
)

MACROS_SPACING = frozenset(
    [
        "newline",
        "hfill",
        "break",
        "centering",
        "noindent",
        "par",
        "smallskip",
        "medskip",
        "bigskip",
        "vfill",
        "vskip",
        "hskip",
        "vspace",
        "hspace",
        # "vspace*" / "hspace*" are intentionally omitted: pylatexenc parses
        # \vspace*{...} as macroname="vspace" (the * becomes an argument node),
        # so "vspace" above already covers the starred forms.
        # "addvspace" is intentionally omitted: pylatexenc does not register it
        # with a mandatory argument spec, so {<dim>} is parsed as a sibling
        # LatexGroupNode and is not attached to the macro node — the guard in
        # _process_macro_node_inline and _nodes_to_text cannot suppress it.
    ]
)

MACROS_LEGACY_FORMATTING = frozenset(
    [
        "bf",
        "it",
        "rm",
        "sc",
        "sf",
        "sl",
        "tt",
        "cal",
        "em",
        "tiny",
        "scriptsize",
        "footnotesize",
        "small",
        "large",
        "Large",
        "LARGE",
        "huge",
        "Huge",
        "color",
    ]
)

MACROS_ESCAPED = frozenset(["&", "%", "$", "#", "_", "{", "}"])

ENV_MATH_DISPLAY_PREFIXES = (
    "$$",
    "\\[",
    "\\begin{equation}",
    "\\begin{align}",
    "\\begin{gather}",
    "\\begin{displaymath}",
)

ENV_MATH_CLEAN = frozenset(
    [
        "displaymath",
        "math",
        "dmath",
        "dmath*",
    ]
)

ENV_MATH = frozenset(
    [
        "equation",
        "align",
        "gather",
        "multline",
        "flalign",
        "alignat",
        "displaymath",
        "eqnarray",
        "dmath",
        "dgroup",
        "darray",
    ]
)

ENV_THEOREM = frozenset(
    [
        "theorem",
        "lemma",
        "corollary",
        "proposition",
        "definition",
        "remark",
        "example",
        "conjecture",
    ]
)

ENV_LIST = frozenset(["itemize", "enumerate", "description"])

ENV_QUOTE = frozenset(["quote", "quotation", "verse"])

# Environments whose captions belong to the picture or table in them, with the
# kind of item that comes first. A caption with no item gets an empty one of
# this kind. A `wrapfigure` can hold a table with
# `\captionof{table}`: the caption goes to the other kind when there is no item
# of the first kind.
ENV_CAPTION_SCOPE: dict[str, Literal["picture", "table"]] = {
    "figure": "picture",
    "figure*": "picture",
    "wrapfigure": "picture",
    "SCfigure": "picture",
    "sidewaysfigure": "picture",
    "subfigure": "picture",
    "minipage": "picture",
    "table": "table",
    "table*": "table",
    "wraptable": "table",
    "SCtable": "table",
    "sidewaystable": "table",
    "subtable": "table",
}

TABLE_MACROS_RULE = frozenset(
    ["hline", "cline", "toprule", "midrule", "bottomrule", "cmidrule", "specialrule"]
)

TABLE_MACROS_IGNORE = frozenset(
    [
        "rule",
        "vspace",
        "hspace",
        "vskip",
        "hskip",
        "smallskip",
        "medskip",
        "bigskip",
        "strut",
        "phantom",
        "hphantom",
        "vphantom",
        "noalign",
        # longtable repeating header/footer markers are not cell content
        "endhead",
        "endfirsthead",
        "endfoot",
        "endlastfoot",
    ]
)

MACROS_GLOSSARY_FIELDS: dict[str, tuple[str, str]] = {
    "gls": ("first", "none"),
    "glspl": ("firstplural", "none"),
    "Gls": ("first", "first"),
    "Glspl": ("firstplural", "first"),
    "GLS": ("first", "upper"),
    "GLSpl": ("firstplural", "upper"),
    "glsfirst": ("first", "none"),
    "glsfirstpl": ("firstplural", "none"),
    "Glsfirst": ("first", "first"),
    "Glsfirstpl": ("firstplural", "first"),
    "GLSfirst": ("first", "upper"),
    "GLSfirstpl": ("firstplural", "upper"),
    "acrshort": ("short", "none"),
    "acrshortpl": ("shortplural", "none"),
    "Acrshort": ("short", "first"),
    "Acrshortpl": ("shortplural", "first"),
    "ACRshort": ("short", "upper"),
    "ACRshortpl": ("shortplural", "upper"),
    "acrlong": ("long", "none"),
    "acrlongpl": ("longplural", "none"),
    "Acrlong": ("long", "first"),
    "Acrlongpl": ("longplural", "first"),
    "ACRlong": ("long", "upper"),
    "ACRlongpl": ("longplural", "upper"),
    "acrfull": ("full", "none"),
    "acrfullpl": ("fullplural", "none"),
    "Acrfull": ("full", "first"),
    "Acrfullpl": ("fullplural", "first"),
    "ACRfull": ("full", "upper"),
    "ACRfullpl": ("fullplural", "upper"),
    "glsentrytext": ("text", "none"),
    "glsentryname": ("name", "none"),
    "glsentryplural": ("plural", "none"),
    "glsentryfirst": ("first", "none"),
    "glsentryfirstplural": ("firstplural", "none"),
    "glsentrydesc": ("description", "none"),
    "glsentrydescplural": ("descriptionplural", "none"),
    "glsentrysymbol": ("symbol", "none"),
    "glsentryshort": ("short", "none"),
    "glsentryshortplural": ("shortplural", "none"),
    "glsentrylong": ("long", "none"),
    "glsentrylongplural": ("longplural", "none"),
    "glsentryfull": ("full", "none"),
    "glsentryfullpl": ("fullplural", "none"),
}
