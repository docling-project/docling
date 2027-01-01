# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Office Math Markup Language (OMML) to LaTeX converter.

This module provides functionality to convert Office Math Markup Language (OMML)
elements from Word documents into LaTeX format. It handles various mathematical
constructs including fractions, subscripts, superscripts, matrices, limits, and
special characters.

Adapted from https://github.com/xiilei/dwml/blob/master/dwml/omml.py on 23/01/2025.
"""

from __future__ import annotations

import logging
from itertools import groupby
from typing import Any, Final, Iterator
from unicodedata import decomposition

import lxml.etree as ET
from lxml.etree import _Element

try:  # pragma: no cover - import-time guard
    from pylatexenc.latexencode import UnicodeToLatexEncoder
except ImportError:
    pass  # guarded by MsWordDocumentBackend.__init__

from docling.backend.docx.latex.latex_dict import (
    ALN,
    ARR,
    BACKSLASH,
    BLANK,
    BRK,
    CHARS,
    CHR,
    CHR_BO,
    CHR_DEFAULT,
    D_DEFAULT,
    F_DEFAULT,
    FUNC,
    FUNC_PLACE,
    GROUPCHR_POS_CHR,
    GROUPING_FUNCS,
    LIM_FUNC,
    LIM_TO,
    LIM_UPP,
    MATH_CHARS,
    POS,
    POS_DEFAULT,
    RAD,
    RAD_DEFAULT,
    SUB,
    SUP,
    D,
    F,
    M,
    T,
)

OMML_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_BORDER_BOX_HIDE_TAGS: Final[tuple[str, ...]] = (
    "hideTop",
    "hideBot",
    "hideLeft",
    "hideRight",
)

_log = logging.getLogger(__name__)


def _is_omml_on(elm: _Element | None) -> bool:
    """Return whether an OOXML CT_OnOff property element is turned on."""
    if elm is None:
        return False
    val = elm.get(f"{OMML_NS}val")
    return val is None or val.lower() in {"1", "true", "on"}


def load(stream: Any) -> Iterator[str]:
    """Load and convert OMML elements from a stream.

    Args:
        stream: Input stream containing OMML XML data.

    Yields:
        LaTeX string representation of each oMath element found.
    """
    tree = ET.parse(stream)
    for omath in tree.findall(OMML_NS + "oMath"):
        yield str(oMath2Latex(omath))


def load_string(string: str) -> Iterator[str]:
    """Load and convert OMML elements from a string.

    Args:
        string: XML string containing OMML data.

    Yields:
        LaTeX string representation of each oMath element found.
    """
    root = ET.fromstring(string)
    for omath in root.findall(OMML_NS + "oMath"):
        yield str(oMath2Latex(omath))


def _unwrap_ensuremath(text: str) -> str:
    """Strip \\ensuremath{...} wrappers while keeping balanced inner braces."""
    prefix = "\\ensuremath{"
    prefix_len = len(prefix)
    while (start := text.find(prefix)) >= 0:
        depth = 1
        idx = start + prefix_len
        while depth > 0 and idx < len(text):
            ch = text[idx]
            if ch == "\\":
                idx += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        if depth != 0:
            break
        inner = text[start + prefix_len : idx - 1]
        text = f"{text[:start]} {inner} {text[idx:]}"
    return text


def escape_latex(strs: str) -> str:
    """Escape special LaTeX characters in a string.

    Args:
        strs: Input string to escape.

    Returns:
        String with LaTeX special characters properly escaped.
    """
    last = None
    new_chr = []
    strs = strs.replace(r"\\", "\\")
    for c in strs:
        if (c in CHARS) and (last != BACKSLASH):
            new_chr.append(BACKSLASH + c)
        else:
            new_chr.append(c)
        last = c
    return BLANK.join(new_chr)


def get_val(key: str | None, default: str, store: dict | None = CHR) -> str:
    """Get a value from a dictionary store or return the key/default.

    When default is provided, this function always returns a non-None string.

    Args:
        key: Key to look up in the store.
        default: Default value if key is None.
        store: Dictionary to look up the key in. If None, returns key directly.

    Returns:
        Value from store, the key itself, or the default value.
    """
    if key is not None:
        return key if not store else store.get(key, key)
    else:
        return default


class Tag2Method:
    """Base class for processing XML elements by mapping tags to methods."""

    tag2meth: dict[str, Any] = {}

    def call_method(self, elm: _Element, stag: str | None = None) -> Any | None:
        """Call the appropriate method for an XML element based on its tag.

        Args:
            elm: XML element to process.
            stag: Optional simplified tag name (without namespace).

        Returns:
            Result of the method call, or None if no method is found.
        """
        getmethod = self.tag2meth.get
        if stag is None:
            stag = elm.tag.replace(OMML_NS, "")
        method = getmethod(stag)
        if method:
            return method(self, elm)
        else:
            return None

    def process_children_list(
        self, elm: _Element, include: tuple[str, ...] | None = None
    ) -> Iterator[tuple[str, Any, _Element]]:
        """Process children of an element and yield results as tuples.

        Args:
            elm: Parent XML element.
            include: Optional tuple of tag names to include. If None, includes all.

        Yields:
            Tuple of (tag_name, processed_result, element) for each child.
        """
        for _e in list(elm):
            if OMML_NS not in _e.tag:
                continue
            stag = _e.tag.replace(OMML_NS, "")
            if include and (stag not in include):
                continue
            t = self.call_method(_e, stag=stag)
            if t is None:
                t = self.process_unknow(_e, stag)
                if t is None:
                    continue
            yield (stag, t, _e)

    def process_children_dict(
        self, elm: _Element, include: tuple[str, ...] | None = None
    ) -> dict[str, Any]:
        """Process children of an element and return results as a dictionary.

        Args:
            elm: Parent XML element.
            include: Optional tuple of tag names to include. If None, includes all.

        Returns:
            Dictionary mapping tag names to their processed results.
        """
        latex_chars = dict()
        for stag, t, e in self.process_children_list(elm, include):
            latex_chars[stag] = t
        return latex_chars

    def process_children(
        self, elm: _Element, include: tuple[str, ...] | None = None
    ) -> str:
        """Process children of an element and return concatenated string result.

        Args:
            elm: Parent XML element.
            include: Optional tuple of tag names to include. If None, includes all.

        Returns:
            Concatenated string of all processed children.
        """
        return BLANK.join(
            (
                t if not isinstance(t, Tag2Method) else str(t)
                for stag, t, e in self.process_children_list(elm, include)
            )
        )

    def process_unknow(self, elm: _Element, stag: str) -> Any | None:
        """Handle unknown element types.

        Args:
            elm: XML element.
            stag: Simplified tag name.

        Returns:
            None by default. Subclasses can override to provide custom handling.
        """
        return None


class Pr(Tag2Method):
    """Properties element processor for OMML elements."""

    text: str
    __val_tags: tuple[str, ...]
    __innerdict: dict[str, Any]

    def __init__(self, elm: _Element):
        """Initialize properties processor.

        Args:
            elm: XML element containing properties.
        """
        self.__val_tags = ("chr", "pos", "begChr", "endChr", "sepChr", "type")
        self.__innerdict = {}
        self.text = self.process_children(elm)

    def __str__(self) -> str:
        """Return string representation."""
        return self.text

    def __unicode__(self) -> str:
        """Return unicode representation."""
        return self.__str__()

    def __getattr__(self, name: str) -> Any | None:
        """Get attribute from internal dictionary.

        Args:
            name: Attribute name.

        Returns:
            Attribute value or None if not found.
        """
        return self.__innerdict.get(name, None)

    def do_brk(self, elm: _Element) -> str:
        """Process line break element.

        Args:
            elm: XML element.

        Returns:
            LaTeX line break string.
        """
        self.__innerdict["brk"] = BRK
        return BRK

    def do_common(self, elm: _Element) -> None:
        """Process common property elements.

        Args:
            elm: XML element.

        Returns:
            None (stores value in internal dictionary).
        """
        stag = elm.tag.replace(OMML_NS, "")
        if stag in self.__val_tags:
            t = elm.get(f"{OMML_NS}val")
            self.__innerdict[stag] = t
        return None

    tag2meth = {
        "brk": do_brk,
        "chr": do_common,
        "pos": do_common,
        "begChr": do_common,
        "endChr": do_common,
        "sepChr": do_common,
        "type": do_common,
    }


class oMath2Latex(Tag2Method):
    """Convert OMML oMath elements to LaTeX format."""

    _t_dict: dict[str, str] = T
    __direct_tags: tuple[str, ...] = ("box", "num", "den", "deg", "e")

    def __init__(self, element: _Element):
        """Initialize OMML to LaTeX converter.

        Args:
            element: Root oMath XML element to convert.
        """
        self.u: UnicodeToLatexEncoder = UnicodeToLatexEncoder(
            replacement_latex_protection="braces-all",
            unknown_char_policy="keep",
            unknown_char_warning=False,
        )
        self._latex = self.process_children(element)

    def __str__(self) -> str:
        """Return LaTeX string with normalized spacing."""
        return self.latex.replace("  ", " ")

    def __unicode__(self) -> str:
        """Return unicode representation."""
        return self.__str__()

    def process_unknow(self, elm: _Element, stag: str) -> Any | None:
        """Handle unknown element types.

        Args:
            elm: XML element.
            stag: Simplified tag name.

        Returns:
            Processed children for direct tags, Pr object for property tags,
            or None for other unknown tags.
        """
        if stag in self.__direct_tags:
            return self.process_children(elm)
        elif stag[-2:] == "Pr":
            return Pr(elm)
        else:
            return None

    @staticmethod
    def _get_properties(c_dict: dict[str, Any], stag: str) -> Pr:
        """Return the processed properties child, or empty properties if it is absent.

        The OMML schema declares property elements such as `m:dPr` as optional.
        Empty properties return None for every property, so the defaults apply.

        Args:
            c_dict: Processed children of the element.
            stag: Simplified tag name of the properties element.

        Returns:
            The properties of the element.
        """
        pr = c_dict.get(stag)
        return pr if pr is not None else Pr(ET.Element(stag))

    @property
    def latex(self) -> str:
        """Get the LaTeX representation.

        Returns:
            LaTeX string.
        """
        return self._latex

    @staticmethod
    def _format_unmapped_symbol(symbol: str) -> str:
        """Convert an unmapped accent/groupChr symbol to math-safe LaTeX."""
        return T.get(symbol, escape_latex(symbol)).strip()

    def do_acc(self, elm: _Element) -> str:
        """Process accent element.

        Args:
            elm: XML element containing accent.

        Returns:
            LaTeX string with accent applied.
        """
        c_dict = self.process_children_dict(elm)
        pr = self._get_properties(c_dict, "accPr")
        base = c_dict.get("e", "")
        if pr.chr is None:
            return pr.text + (CHR_DEFAULT["ACC_VAL"] % (base,))
        if (pr.chr, "top") in GROUPCHR_POS_CHR:
            return pr.text + (GROUPCHR_POS_CHR[(pr.chr, "top")] % (base,))
        latex_s = get_val(pr.chr, default="", store=CHR)
        if "%s" in latex_s:
            return pr.text + (latex_s % (base,))
        if not latex_s:
            return pr.text + base
        symbol = self._format_unmapped_symbol(latex_s)
        return pr.text + f"\\overset{{{symbol}}}{{{base}}}"

    def do_bar(self, elm: _Element) -> str:
        """Process bar element (overline/underline).

        Args:
            elm: XML element containing bar.

        Returns:
            LaTeX string with bar applied.
        """
        c_dict = self.process_children_dict(elm)
        pr = self._get_properties(c_dict, "barPr")
        base = c_dict.get("e", "")
        latex_s = (
            POS.get(pr.pos, POS_DEFAULT["BAR_VAL"])
            if pr.pos is not None
            else POS_DEFAULT["BAR_VAL"]
        )
        return pr.text + (latex_s % (base,))

    def do_borderbox(self, elm: _Element) -> str:
        """Process border box element (boxed formula).

        Emits ``\\boxed{...}`` when at least one border side is visible, or
        returns the inner expression directly when all four sides are hidden
        (as Word emits for strike-through or borderless containers).

        Args:
            elm: XML element containing border box.

        Returns:
            LaTeX string for the boxed or unboxed expression.
        """
        c_dict = self.process_children_dict(elm, include=("e",))
        base = c_dict.get("e", "")
        if not base.strip():
            return base
        pr_elm = elm.find(f"{OMML_NS}borderBoxPr")
        if pr_elm is not None and all(
            _is_omml_on(pr_elm.find(f"{OMML_NS}{tag}")) for tag in _BORDER_BOX_HIDE_TAGS
        ):
            return base
        return rf"\boxed{{{base}}}"

    def do_d(self, elm: _Element) -> str:
        """Process delimiter element.

        A delimiter holds one or more elements (``m:e``). The separator
        character (``m:sepChr``, ``|`` by default) goes between them, as in
        ``(a|b)`` or ``{x|x>0}``.

        Args:
            elm: XML element containing delimiter.

        Returns:
            LaTeX string with delimiters applied.
        """
        children = list(self.process_children_list(elm))
        pr = self._get_properties({stag: t for stag, t, _ in children}, "dPr")
        null = D_DEFAULT["null"]

        s_val = get_val(pr.begChr, default=D_DEFAULT["left"], store=T)
        e_val = get_val(pr.endChr, default=D_DEFAULT["right"], store=T)
        sep_val = get_val(pr.sepChr, default=D_DEFAULT["sep"], store=T)
        delim = pr.text + (
            D
            % {
                "left": null if not s_val else escape_latex(s_val),
                "text": escape_latex(sep_val).join(
                    t for stag, t, _ in children if stag == "e"
                ),
                "right": null if not e_val else escape_latex(e_val),
            }
        )
        return delim

    def do_spre(self, elm: _Element) -> str:
        """Process pre-sub-superscript element (e.g., isotopes, hypergeometric functions).

        Args:
            elm: XML element containing pre-sub-superscript.

        Returns:
            LaTeX string with pre-scripts applied to the base.
        """
        c_dict = self.process_children_dict(elm, include=("e", "sub", "sup", "sPrePr"))
        base = c_dict.get("e", "").lstrip()
        sub = self._unwrap_script(c_dict.get("sub", ""), "_")
        sup = self._unwrap_script(c_dict.get("sup", ""), "^")
        if not sub and not sup:
            return base
        prefix = "{}"
        if sub:
            prefix += SUB % sub
        if sup:
            prefix += SUP % sup
        return prefix + base

    @staticmethod
    def _needs_grouping(latex_str: str) -> bool:
        """Check if a LaTeX string needs wrapping in braces for sub/superscript.

        Args:
            latex_str: LaTeX string to check.

        Returns:
            True if the string contains constructs that need grouping.
        """
        return "\\frac" in latex_str or "\\sqrt" in latex_str

    @staticmethod
    def _unwrap_script(script: str, marker: str) -> str:
        """Remove outer script wrapper if present.

        Args:
            script: Script string (subscript or superscript).
            marker: Script marker ("_" or "^").

        Returns:
            Unwrapped script content.
        """
        prefix = f"{marker}{{"
        if script.startswith(prefix) and script.endswith("}"):
            return script[len(prefix) : -1]
        return script

    def do_ssub(self, elm: _Element) -> str:
        """Process subscript element.

        Args:
            elm: XML element containing subscript.

        Returns:
            LaTeX string with subscript applied.
        """
        c_dict = self.process_children_dict(elm, include=("e", "sub", "sSubPr"))
        base = c_dict.get("e", "").rstrip()
        sub = self._unwrap_script(c_dict.get("sub", ""), "_")
        if self._needs_grouping(base):
            base = "{" + base + "}"
        return base + (SUB % sub)

    def do_ssup(self, elm: _Element) -> str:
        """Process superscript element.

        Args:
            elm: XML element containing superscript.

        Returns:
            LaTeX string with superscript applied.
        """
        c_dict = self.process_children_dict(elm, include=("e", "sup", "sSupPr"))
        base = c_dict.get("e", "").rstrip()
        sup = self._unwrap_script(c_dict.get("sup", ""), "^")
        if self._needs_grouping(base):
            base = "{" + base + "}"
        return base + (SUP % sup)

    def do_ssubsup(self, elm: _Element) -> str:
        """Process combined sub-superscript element.

        Args:
            elm: XML element containing both subscript and superscript.

        Returns:
            LaTeX string with both scripts applied.
        """
        c_dict = self.process_children_dict(
            elm, include=("e", "sub", "sup", "sSubSupPr")
        )
        base = c_dict.get("e", "").rstrip()
        sub = self._unwrap_script(c_dict.get("sub", ""), "_")
        sup = self._unwrap_script(c_dict.get("sup", ""), "^")
        if self._needs_grouping(base):
            base = "{" + base + "}"
        return base + (SUB % sub) + (SUP % sup)

    def do_sub(self, elm: _Element) -> str:
        """Process standalone subscript content.

        Args:
            elm: XML element containing subscript content.

        Returns:
            LaTeX subscript string.
        """
        text = self.process_children(elm)
        return SUB % text

    def do_sup(self, elm: _Element) -> str:
        """Process standalone superscript content.

        Args:
            elm: XML element containing superscript content.

        Returns:
            LaTeX superscript string.
        """
        text = self.process_children(elm)
        return SUP % text

    def do_f(self, elm: _Element) -> str:
        """Process fraction element.

        Args:
            elm: XML element containing fraction.

        Returns:
            LaTeX fraction string.
        """
        c_dict = self.process_children_dict(elm)
        num = c_dict.get("num", "")
        den = c_dict.get("den", "")
        pr = c_dict.get("fPr")
        if pr is None:
            _log.debug("Missing fPr element in fraction, using default formatting")
            return F_DEFAULT % {
                "num": num,
                "den": den,
            }
        latex_s = F.get(pr.type, F_DEFAULT) if pr.type is not None else F_DEFAULT
        return pr.text + (latex_s % {"num": num, "den": den})

    def do_func(self, elm: _Element) -> str:
        """Process function application element.

        Args:
            elm: XML element containing function application.

        Returns:
            LaTeX function string.
        """
        c_dict = self.process_children_dict(elm)
        func_name = c_dict.get("fName", "")
        return func_name.replace(FUNC_PLACE, c_dict.get("e", ""))

    def do_fname(self, elm: _Element) -> str:
        """Process function name element.

        Args:
            elm: XML element containing function name.

        Returns:
            LaTeX function name with placeholder.
        """
        latex_chars = []
        for stag, t, e in self.process_children_list(elm):
            if stag == "r":
                if FUNC.get(t):
                    latex_chars.append(FUNC[t])
                else:
                    _log.warning("Function not supported, will default to text: %s", t)
                    if isinstance(t, str):
                        latex_chars.append(t)
            elif isinstance(t, str):
                latex_chars.append(t)
        t = BLANK.join(latex_chars)
        return t if FUNC_PLACE in t else t + FUNC_PLACE

    def do_groupchr(self, elm: _Element) -> str:
        """Process group character element (e.g., underbrace, overbrace).

        According to OMML spec, when chr is not specified and pos is not specified,
        the default position is "bot" (bottom), which corresponds to underbrace.

        Args:
            elm: XML element containing group character.

        Returns:
            LaTeX string with group character applied.
        """
        c_dict = self.process_children_dict(elm)
        pr = self._get_properties(c_dict, "groupChrPr")
        base = c_dict.get("e", "")
        pos = pr.pos or "bot"
        if pr.chr is None:
            template = (
                CHR_DEFAULT["GROUPCHR_TOP_VAL"]
                if pos == "top"
                else CHR_DEFAULT["GROUPCHR_VAL"]
            )
            return pr.text + (template % (base,))
        if (pr.chr, pos) in GROUPCHR_POS_CHR:
            return pr.text + (GROUPCHR_POS_CHR[(pr.chr, pos)] % (base,))
        latex_s = get_val(pr.chr, default="", store=CHR)
        if "%s" in latex_s:
            return pr.text + (latex_s % (base,))
        if not latex_s:
            return pr.text + base
        symbol = self._format_unmapped_symbol(latex_s)
        command = "\\overset" if pos == "top" else "\\underset"
        return pr.text + f"{command}{{{symbol}}}{{{base}}}"

    def do_rad(self, elm: _Element) -> str:
        """Process radical (root) element.

        Args:
            elm: XML element containing radical.

        Returns:
            LaTeX radical string.
        """
        c_dict = self.process_children_dict(elm)
        text = c_dict.get("e", "")
        deg_text = c_dict.get("deg")
        if deg_text:
            return RAD % {"deg": deg_text, "text": text}
        else:
            return RAD_DEFAULT % {"text": text}

    def do_eqarr(self, elm: _Element) -> str:
        """Process equation array element.

        Args:
            elm: XML element containing equation array.

        Returns:
            LaTeX array string.
        """
        return ARR % {
            "text": BRK.join(
                [t for stag, t, e in self.process_children_list(elm, include=("e",))]
            )
        }

    def do_limlow(self, elm: _Element) -> str:
        """Process lower limit element.

        Args:
            elm: XML element containing lower limit.

        Returns:
            LaTeX string with lower limit applied.
        """
        t_dict = self.process_children_dict(elm, include=("e", "lim"))
        base = t_dict.get("e", "")
        lim = t_dict.get("lim", "")

        # Check if base is a known limit function
        latex_s = LIM_FUNC.get(base)
        if latex_s:
            return latex_s % {"lim": lim}

        # Check if base is a grouping function (underbrace, overbrace, etc.)
        # These are already formatted LaTeX commands that just need a subscript
        if any(base.startswith(f"{func}{{") for func in GROUPING_FUNCS):
            return f"{base}_{{{lim}}}"

        # For unknown functions, log warning and use fallback
        _log.warning(
            f"Limit function {base} not in LIM_FUNC dictionary, using fallback format"
        )
        return f"{base}_{{{lim}}}"

    def do_limupp(self, elm: _Element) -> str:
        """Process upper limit element.

        Args:
            elm: XML element containing upper limit.

        Returns:
            LaTeX string with upper limit applied.
        """
        t_dict = self.process_children_dict(elm, include=("e", "lim"))
        return LIM_UPP % {"lim": t_dict.get("lim", ""), "text": t_dict.get("e", "")}

    def do_lim(self, elm: _Element) -> str:
        """Process limit content element.

        This processes the lower limit of limLow and upper limit of limUpp.
        It handles special formatting for limit labels including:
        - Replacing `rightarrow` with `to`
        - Stripping trailing line breaks
        - Escaping spaces in plain text labels

        Args:
            elm: XML element containing limit content.

        Returns:
            Processed limit string.
        """
        result = self.process_children(elm).replace(LIM_TO[0], LIM_TO[1])

        # Strip trailing LaTeX line breaks (\\) and whitespace
        result = result.rstrip()
        if result.endswith(BACKSLASH + BACKSLASH):
            result = result[:-2].rstrip()

        # Escape spaces with backslash-space for plain text labels in math mode
        if result and not any(char in result for char in MATH_CHARS):
            result = result.replace(" ", BACKSLASH + " ")
        return result

    def do_m(self, elm: _Element) -> str:
        """Process matrix element.

        Args:
            elm: XML element containing matrix.

        Returns:
            LaTeX matrix string.
        """
        rows = []
        for stag, t, e in self.process_children_list(elm):
            if stag == "mPr":
                pass
            elif stag == "mr":
                rows.append(t)
        return M % {"text": BRK.join(rows)}

    def do_mr(self, elm: _Element) -> str:
        """Process matrix row element.

        Args:
            elm: XML element containing matrix row.

        Returns:
            LaTeX matrix row string.
        """
        return ALN.join(
            [t for stag, t, e in self.process_children_list(elm, include=("e",))]
        )

    def do_nary(self, elm: _Element) -> str:
        """Process n-ary operator element (e.g., sum, product, integral).

        Args:
            elm: XML element containing n-ary operator.

        Returns:
            LaTeX n-ary operator string.
        """
        res = []
        bo = ""
        for stag, t, e in self.process_children_list(elm):
            if stag == "naryPr":
                # if <m:naryPr> contains no <m:chr>, the n-ary represents an integral
                bo = get_val(t.chr, default="\\int", store=CHR_BO)
            else:
                res.append(t)
        return bo + BLANK.join(res)

    _MATH_CHAR_MAP: dict[str, str] = {
        "\u2013": "-",  # EN DASH → minus
        "\u2014": "-",  # EM DASH → minus
        "\u2212": "-",  # MINUS SIGN → minus
        "\u005e": "^",  # CIRCUMFLEX → superscript operator
        "\u00d7": "\\times ",  # MULTIPLICATION SIGN → natively output \times
        "←": r" \leftarrow ",
        "↑": r" \uparrow ",
        "→": r" \rightarrow ",
        "↓": r" \downarrow ",
        "¬": r" \neg ",
        "·": r" \cdot ",
        "÷": r" \div ",
        "µ": r" \mu ",
        "¹": "^{1}",
        "²": "^{2}",
        "³": "^{3}",
        "¼": r"\frac{1}{4}",
        "½": r"\frac{1}{2}",
        "¾": r"\frac{3}{4}",
        "℃": r"{}^{\circ}\mathrm{C}",
        "\u2044": "/",  # FRACTION SLASH
        "•": r" \bullet ",
        "◦": r" \circ ",
        "◯": r" \bigcirc ",
        "℧": r" \mho ",
        "§": r" \S ",
        "¶": r" \P ",
        "¥": r" \yen ",
        # pylatexenc has math macros for these letters, but without \ensuremath
        "ɛ": r" \varepsilon ",
        "\u03d2": r" \Upsilon ",  # GREEK UPSILON WITH HOOK SYMBOL
        "ΐ": r" \acute{\ddot{\iota}} ",
    }

    def process_unicode(self, s: str) -> str:
        """Process Unicode character and convert to LaTeX.

        Args:
            s: Unicode character to process.

        Returns:
            LaTeX representation of the character.
        """
        # Map characters that are math operators before the text encoder
        # converts them to text-mode macros like \textendash.
        if s in self._MATH_CHAR_MAP:
            return self._MATH_CHAR_MAP[s]

        # pylatexenc does not know the mathematical italic Greek letters, so
        # encode the plain letter: 𝛿 as δ.
        if "\U0001d6e2" <= s <= "\U0001d71b":
            s = chr(int(decomposition(s).split()[1], 16))

        out_latex_str = self.u.unicode_to_latex(s)

        # pylatexenc puts math symbols in \ensuremath. Its other macros for letters
        # (\cyre, \"a, \ss) only work in text mode, so keep those letters.
        if (
            s.isalpha()
            and out_latex_str.startswith("{\\")
            and not out_latex_str.startswith("{\\ensuremath")
        ):
            return s

        if (
            s.startswith("{") is False
            and out_latex_str.startswith("{")
            and s.endswith("}") is False
            and out_latex_str.endswith("}")
        ):
            out_latex_str = f" {out_latex_str[1:-1]} "

        if "ensuremath" in out_latex_str:
            out_latex_str = _unwrap_ensuremath(out_latex_str)

        if out_latex_str.strip().startswith("\\text"):
            out_latex_str = f" \\text{{{out_latex_str}}} "

        return out_latex_str

    def do_r(self, elm: _Element) -> str:
        """Process run element containing text.

        Args:
            elm: XML element containing text run.

        Returns:
            LaTeX string with text properly escaped and formatted.
        """
        found_text = elm.findtext(f"./{OMML_NS}t") or ""
        generated_braces = [brace for brace in "{}" if brace not in found_text]
        parts = []
        # Explicit math mappings already contain LaTeX syntax. Escape only
        # the remaining spans so generated superscripts and braces stay active.
        for is_mapped, characters in groupby(
            found_text, key=lambda char: char in self._MATH_CHAR_MAP
        ):
            latex = BLANK.join(map(self.process_unicode, characters))
            if not is_mapped:
                latex = escape_latex(latex)
                for brace in generated_braces:
                    latex = latex.replace(f"\\{brace}", brace)
            parts.append(latex)

        return BLANK.join(parts)

    tag2meth = {
        "acc": do_acc,
        "r": do_r,
        "bar": do_bar,
        "borderBox": do_borderbox,
        "sSub": do_ssub,
        "sSup": do_ssup,
        "sSubSup": do_ssubsup,
        "sPre": do_spre,
        "sub": do_sub,
        "sup": do_sup,
        "f": do_f,
        "func": do_func,
        "fName": do_fname,
        "groupChr": do_groupchr,
        "d": do_d,
        "rad": do_rad,
        "eqArr": do_eqarr,
        "limLow": do_limlow,
        "limUpp": do_limupp,
        "lim": do_lim,
        "m": do_m,
        "mr": do_mr,
        "nary": do_nary,
    }
