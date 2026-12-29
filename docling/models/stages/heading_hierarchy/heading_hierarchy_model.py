# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Section-header level inference for the PDF/image pipeline.

The layout model classifies regions as ``SECTION_HEADER`` without a level, so every heading
produced by the PDF path defaults to ``level=1`` and the document hierarchy is flattened
(Roman-numeral parts and Arabic-numeral subsections collapse to the same depth).

:class:`HeadingHierarchyModel` runs right after the reading-order model and assigns
``SectionHeaderItem.level`` using -- in precedence order:

1. **bookmarks** -- the PDF outline / table-of-contents, when present. This is the most
   authoritative signal: the outline is the document's own declared hierarchy. Bookmarks are
   fuzzily matched (title + page) to detected headings; a confidently matched heading takes
   the bookmark's depth, and a confidently matched *list-item* is promoted to a heading
   (layout models often mis-classify a heading as a list-item).
2. **numbering** -- legal/outline numbering such as ``PART I -> 1. -> 1.1 -> (a) -> (i)``.
   The primary signal for headings without a bookmark match: on legal/regulatory documents
   numbering is far more reliable than styling, which is often uniform. The configured scheme
   order is the default; the document's own nesting corrects it (``Section 1`` and
   ``Section 2`` between ``A.`` and ``B.`` put the letters above the sections), and a list of
   chapters in smaller print before the sections ranks below them.
3. **style** -- the heading's visual style, read from the parsed PDF cells, used only for
   headings that have neither a bookmark match nor recognizable numbering. Headings are ranked
   by font size first -- with near-equal sizes merged, since the size is measured from the cells
   and the same font measures taller on a heading that has descenders -- and then by font weight,
   slant and letter case, so that headings sharing a size are still separated (bold above
   regular, upright above italic, all-caps above mixed). When the document also has numbered
   headings, an unnumbered heading is placed on the numbering scale by comparing its style with
   theirs: it takes the level of the numbered headings that share its style, or a level of its
   own between the two levels whose styles it falls between, but never a level that would break
   a numbered run. Without bookmarks, the final level is the depth in the merged heading tree.

Apart from promoting a confidently bookmark-matched list-item, the model only rewrites heading
levels -- it never adds, removes or reorders items. The core
(:meth:`HeadingHierarchyModel.assign_heading_levels`) works on a bare ``DoclingDocument`` so it
can be reused outside the pipeline; the outline drives bookmark inference and the parsed pages
drive the style fallback.
"""

import heapq
import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise
from statistics import median, median_low

from docling_core.types.doc import DocItemLabel, DoclingDocument
from docling_core.types.doc.document import ListItem, SectionHeaderItem
from docling_core.types.doc.page import PdfTextCell, SegmentedPdfPage

from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    DEFAULT_NUMBERING_SCHEMES,
    HeadingHierarchyOptions,
)
from docling.models.stages.heading_hierarchy.numbering_lexicon import (
    KeywordLexicon,
    is_roman_numeral,
)
from docling.utils.font_style import parse_font_style, weight_class
from docling.utils.pdf_outline import _PdfOutlineItem

_DEFAULT_FAMILY_ORDER = list(DEFAULT_NUMBERING_SCHEMES)
_DEFAULT_LEXICON = KeywordLexicon()

# Single characters that are valid Roman numerals and therefore ambiguous with alpha markers
# (e.g. "I." may be Roman "1" or alpha "9"). Resolved in :func:`_resolve_ambiguous`.
_ROMAN_SINGLES = set("IVXLCDMivxlcdm")

_SECTION_SYMBOL = re.compile(r"^§+\s*(\d+)")  # § 1 / §§ 1.2
_SEP = r"(?:[)\]]|[:\-\u2013\u2014](?=\s|$))"
# Dotted decimal outline (1.1, 1.1.1, ...), terminated by punctuation/space/end.
_DOTTED = re.compile(r"^\(?\s*(\d+(?:\.\d+)+)(?:[.)\]\s]|[:\-\u2013\u2014](?=\s|$)|$)")
# Single Arabic index (1. / 1) / (1) / 1: / 1 -).
_ARABIC = re.compile(r"^\(?\s*(\d+)\s*(?:\.(?!\d)|" + _SEP + r")")
# A bare index is only accepted with document-wide sequence evidence.
_BARE_ARABIC = re.compile(r"^(\d+)\s+\S")
# Single/multi letter marker, optionally parenthesized: (a) / A. / (iv) / IV. / A: / A -
_LETTER = re.compile(r"^\(?\s*([A-Za-z]+)\s*(?:\.|" + _SEP + r")")
# The numbers after a letter marker, as in appendix numbering (A.1, A.1.2).
_LETTER_DOTTED = re.compile(r"^\(?\s*[A-Za-z]+\s*\.(\d+(?:\.\d+)*)")
_LEADING_DIGITS = re.compile(r"\d+")
# A longer digit run is not a section number, and int() refuses very long ones.
_MAX_NUMBER_DIGITS = 9
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


@dataclass
class _Marker:
    """A parsed leading numbering marker for a heading."""

    family: str  # canonical scheme family (see _DEFAULT_FAMILY_ORDER)
    depth: int = 1  # dotted-decimal segment count; 1 for everything else
    token: str | None = None  # raw alpha/roman token, kept for ambiguity resolution
    ambiguous: bool = False  # single-letter Roman/alpha that needs context to resolve


def _classify_letter(token: str) -> _Marker | None:
    """Classify a bare alpha/Roman token (``A``, ``iv``, ``i`` ...) into a marker."""
    upper = token.isupper()
    if len(token) == 1:
        if token in _ROMAN_SINGLES:
            # Ambiguous: could be Roman or the Nth letter; resolved later by context.
            return _Marker(
                family="roman_u" if upper else "roman_l", token=token, ambiguous=True
            )
        return _Marker(family="alpha_u" if upper else "alpha_l", token=token)
    # Multi-letter tokens only count as numbering if they are valid Roman numerals;
    # otherwise they are plain words (e.g. "Summary."), not a numbered heading.
    if is_roman_numeral(token):
        return _Marker(family="roman_u" if upper else "roman_l", token=token)
    return None


def _parse_marker(
    text: str, lexicon: KeywordLexicon = _DEFAULT_LEXICON
) -> _Marker | None:
    """Extract the leading numbering marker from a heading, or None if unnumbered."""
    s = (text or "").strip()
    if not s:
        return None

    family = lexicon.family(s)
    if family is not None:
        return _Marker(family=family)
    if _SECTION_SYMBOL.match(s):
        return _Marker(family="article")

    m = _DOTTED.match(s)
    if m:
        return _Marker(family="dotted", depth=m.group(1).count(".") + 1)
    if _ARABIC.match(s):
        return _Marker(family="arabic")

    m = _LETTER.match(s)
    if m:
        return _classify_letter(m.group(1))
    return None


def _resolve_ambiguous(markers: list[_Marker | None]) -> None:
    """Resolve single-letter Roman/alpha markers in place using document-wide evidence.

    A lone ``I.`` is Roman when the document also contains unambiguous Roman markers
    (``II``, ``III`` ...) and alpha when it contains unambiguous alpha markers (``B``, ``F``
    ...). When evidence is absent or conflicting, ``I``/``i`` default to Roman (the common
    legal case) and other letters to alpha.
    """

    def _has(family: str) -> bool:
        return any(
            m is not None and not m.ambiguous and m.family == family for m in markers
        )

    upper_roman, upper_alpha = _has("roman_u"), _has("alpha_u")
    lower_roman, lower_alpha = _has("roman_l"), _has("alpha_l")

    for m in markers:
        if m is None or not m.ambiguous or m.token is None:
            continue
        upper = m.token.isupper()
        has_roman = upper_roman if upper else lower_roman
        has_alpha = upper_alpha if upper else lower_alpha
        if has_roman and not has_alpha:
            roman = True
        elif has_alpha and not has_roman:
            roman = False
        else:
            roman = m.token in ("I", "i")
        if roman:
            m.family = "roman_u" if upper else "roman_l"
        else:
            m.family = "alpha_u" if upper else "alpha_l"
        m.ambiguous = False


def _scheme(family: str) -> str:
    """The scheme a marker family belongs to: dotted decimals are Arabic numbering."""
    return "arabic" if family == "dotted" else family


def _family_rank(family: str, order: list[str]) -> int:
    try:
        return order.index(_scheme(family))
    except ValueError:
        return len(order)  # unknown scheme -> lowest priority


def _resolve_bare_arabic(
    headings: list[SectionHeaderItem], markers: list[_Marker | None]
) -> None:
    """Accept bare Arabic indices in consecutive runs starting at 1, with at least two entries.

    A leading number alone may be a year or quantity. Require a chapter sequence before treating
    it as numbering, allowing explicit Arabic markers to provide evidence too. Dotted sections
    and unnumbered headings may intervene. A gap such as ``1 Intro``, ``2 Methods``, ``4 Results``
    ends the run, leaving the bare ``4`` unrecognized. A 1-based run of incidental headings, such
    as ``1 January``, ``2 February`` or ``1 kg``, ``2 kg``, can still be misclassified.
    """
    sequence: list[int] = []
    for i, heading in enumerate(headings):
        marker = markers[i]
        if marker is not None and marker.family != "arabic":
            continue
        text = heading.text.strip()
        match = _ARABIC.match(text) if marker is not None else _BARE_ARABIC.match(text)
        parsed = None if match is None else _int_tuple([match.group(1)])
        if parsed is None:
            continue
        number = parsed[0]
        if number == 1:
            sequence = [i]
        elif sequence and number == len(sequence) + 1:
            sequence.append(i)
            # Confirm the first entry when 2 arrives, then only the newly extended pair.
            for index in sequence[-2:]:
                if markers[index] is None:
                    markers[index] = _Marker(family="arabic")
        else:
            sequence = []


def _int_tuple(parts: list[str]) -> tuple[int, ...] | None:
    if any(len(part) > _MAX_NUMBER_DIGITS for part in parts):
        return None
    return tuple(int(part) for part in parts)


def _roman_value(token: str) -> int:
    values = [_ROMAN_VALUES[char] for char in token.lower()]
    return sum(
        -value if value < following else value
        for value, following in zip(values, [*values[1:], 0])
    )


def _enumerator_value(token: str) -> int | None:
    """Value of the enumerator after a keyword ("Part II" -> 2, "Annex B" -> 2)."""
    digits = _LEADING_DIGITS.match(token)
    if digits:
        number = _int_tuple([digits.group()])
        return None if number is None else number[0]
    if len(token) == 1 and token.isalpha():
        return _roman_value(token) if token in "IVXivx" else ord(token.lower()) - 96
    if is_roman_numeral(token):
        return _roman_value(token)
    return None  # a number word


def _marker_number(
    text: str, marker: _Marker, lexicon: KeywordLexicon
) -> tuple[int, ...] | None:
    """The number of a resolved marker, parent numbers first ("3.2" -> (3, 2)), or None."""
    s = text.strip()
    if marker.family == "dotted":
        dotted = _DOTTED.match(s)
        return None if dotted is None else _int_tuple(dotted.group(1).split("."))
    if marker.family == "arabic":
        arabic = _ARABIC.match(s) or _BARE_ARABIC.match(s)
        return None if arabic is None else _int_tuple([arabic.group(1)])
    if marker.family in ("alpha_u", "alpha_l", "roman_u", "roman_l"):
        letter = _LETTER.match(s)
        if letter is None:
            return None
        # One letter, or a valid Roman numeral (see _classify_letter).
        token = letter.group(1)
        if marker.family.startswith("roman"):
            head = _roman_value(token)
        else:
            head = ord(token[0].lower()) - 96
        tail = _LETTER_DOTTED.match(s)
        rest = _int_tuple(tail.group(1).split(".")) if tail else ()
        return None if rest is None else (head, *rest)
    section = _SECTION_SYMBOL.match(s)
    if section:
        return _int_tuple([section.group(1)])
    keyword = lexicon.marker(s)
    if keyword is None or keyword[1] is None:
        return None
    value = _enumerator_value(keyword[1])
    return None if value is None else (value,)


@dataclass(frozen=True)
class _NumberLinks:
    """What the numbering says about the reading order, per heading index.

    ``ties`` maps a numbered heading to the earlier headings that its number continues: the
    previous member of its run ("3.1" for "3.2") and its parent ("3" for "3.1"). ``firsts``
    holds the numbered headings that start a run ("1.", "A.", "I.").
    """

    ties: dict[int, tuple[int, ...]] = field(default_factory=dict)
    firsts: frozenset[int] = frozenset()


@dataclass(frozen=True)
class _Numbering:
    levels: dict[int, int] = field(default_factory=dict)
    links: _NumberLinks = field(default_factory=_NumberLinks)


def _link_numbers(
    numbered: list[int],
    schemes: dict[int, str],
    numbers: dict[int, tuple[int, ...] | None],
) -> tuple[_NumberLinks, dict[str, list[tuple[int, int]]]]:
    """Tie each numbered heading to the run and the parent that its number continues.

    Also returns, per scheme, the ``(previous, next)`` heading pairs of the runs that continue
    (n followed later by n + 1, with the same parent numbers).
    """
    ties: dict[int, tuple[int, ...]] = {}
    firsts: set[int] = set()
    continued: dict[str, list[tuple[int, int]]] = {}
    last: dict[tuple[str, tuple[int, ...]], tuple[int, int]] = {}
    # Per scheme, the numbers on the path to the latest heading ("3", then "3.1"), shortest
    # first, so a "2." list entry read after "1.2" cannot become the parent of a later "2.1".
    paths: dict[str, list[tuple[tuple[int, ...], int]]] = {}
    for i in numbered:
        number = numbers[i]
        if number is None:
            continue
        scheme = schemes[i]
        parent, ordinal = number[:-1], number[-1]
        linked: list[int] = []
        previous = last.get((scheme, parent))
        if previous is not None and ordinal == previous[1] + 1:
            linked.append(previous[0])
            continued.setdefault(scheme, []).append((previous[0], i))
        path = paths.setdefault(scheme, [])
        while path and not (
            len(path[-1][0]) < len(number) and number[: len(path[-1][0])] == path[-1][0]
        ):
            path.pop()
        if parent and path and path[-1][0] == parent:
            linked.append(path[-1][1])
        path.append((number, i))
        if linked:
            ties[i] = tuple(linked)
        if ordinal == 1:
            firsts.add(i)
        last[(scheme, parent)] = (i, ordinal)
    return _NumberLinks(ties, frozenset(firsts)), continued


def _containment(
    numbered: list[int],
    schemes: dict[int, str],
    continued: dict[str, list[tuple[int, int]]],
) -> Counter[tuple[str, str]]:
    """Count, per scheme pair (outer, inner), the inner headings that sit inside an outer run.

    ``Section 1`` and ``Section 2`` between ``A.`` and ``B.`` belong to ``A.``, so they count
    twice for ("alpha_u", "article").
    """
    position = {i: k for k, i in enumerate(numbered)}
    evidence: Counter[tuple[str, str]] = Counter()
    for outer, pairs in continued.items():
        delta = [0] * (len(numbered) + 1)
        for previous, following in pairs:
            delta[position[previous] + 1] += 1
            delta[position[following]] -= 1
        inside = 0
        for k, i in enumerate(numbered):
            inside += delta[k]
            if inside and schemes[i] != outer:
                evidence[(outer, schemes[i])] += 1
    return evidence


def _family_order(evidence: Counter[tuple[str, str]], order: list[str]) -> list[str]:
    """The scheme order of this document: the configured order, corrected by containment.

    When the headings of one scheme sit inside the runs of another more often than the other
    way round, the outer scheme moves to just above the inner one. The strongest evidence is
    applied first, and a move that would undo an earlier one is skipped.
    """
    order = list(order)
    margins = {
        pair: count - evidence[(pair[1], pair[0])] for pair, count in evidence.items()
    }
    applied: list[tuple[str, str]] = []
    for (outer, inner), margin in sorted(margins.items(), key=lambda item: -item[1]):
        if margin <= 0 or outer not in order or inner not in order:
            continue
        trial = order
        if order.index(outer) > order.index(inner):
            trial = [scheme for scheme in order if scheme != outer]
            trial.insert(trial.index(inner), outer)
        if all(trial.index(a) < trial.index(b) for a, b in applied):
            order = trial
            applied.append((outer, inner))
    return order


def _rank_lists_below_sections(
    order: list[str],
    markers: dict[int, _Marker],
    numbers: dict[int, tuple[int, ...] | None],
    style_ranks: dict[int, int],
) -> list[str]:
    """Move a scheme that only lists the sections to just below them.

    "Chapter 2", "Chapter 3" and "Chapter 4" in small print before a large "1. Introduction"
    are the entries of a list, not the chapters that hold the sections. A scheme is such a list
    when no numbered or more prominent heading comes between its headings, the sections start
    after the last one without continuing its number ("Chapter 2", then "2.1"), and the top
    sections are more prominent than each of its headings.
    """
    members: dict[str, list[int]] = {}
    for i, marker in markers.items():
        members.setdefault(_scheme(marker.family), []).append(i)

    def lists(entries: list[int], entry_rank: int, sections: list[int]) -> bool:
        entry, start = numbers[entries[-1]], numbers[sections[0]]
        if sections[0] < entries[-1] or start is None:
            return False
        if len(start) > 1 and (entry is None or entry[-1] == start[0]):
            return False
        top = min(markers[i].depth for i in sections)
        ranks = [
            style_ranks[i]
            for i in sections
            if markers[i].depth == top and i in style_ranks
        ]
        return bool(ranks) and median_low(ranks) < entry_rank

    order = list(order)
    for scheme in [s for s in order if len(members.get(s, ())) > 1]:
        entries = members[scheme]
        # Rank 0 for an entry without a known style: no section is more prominent than that.
        entry_rank = min(style_ranks.get(i, 0) for i in entries)
        between = set(range(entries[0], entries[-1])).difference(entries)
        if any(
            i in markers or style_ranks.get(i, entry_rank) < entry_rank for i in between
        ):
            continue
        listed = None
        for other in order[order.index(scheme) + 1 :]:
            if other not in members:
                continue
            if not lists(entries, entry_rank, members[other]):
                break
            listed = other
        if listed is not None:
            order.remove(scheme)
            order.insert(order.index(listed) + 1, scheme)
    return order


def _read_numbering(
    headings: list[SectionHeaderItem],
    options: HeadingHierarchyOptions,
    lexicon: KeywordLexicon,
    style_ranks: dict[int, int] | None = None,
) -> _Numbering:
    """Levels of the numbered headings, and the links that their numbers make."""
    markers = [_parse_marker(h.text, lexicon) for h in headings]
    _resolve_ambiguous(markers)
    _resolve_bare_arabic(headings, markers)
    found = {i: m for i, m in enumerate(markers) if m is not None}
    if not found:
        return _Numbering()

    numbered = list(found)
    schemes = {i: _scheme(m.family) for i, m in found.items()}
    numbers = {
        i: _marker_number(headings[i].text, m, lexicon) for i, m in found.items()
    }
    links, continued = _link_numbers(numbered, schemes, numbers)
    order = _family_order(
        _containment(numbered, schemes, continued),
        list(options.numbering_schemes or _DEFAULT_FAMILY_ORDER),
    )
    if style_ranks:
        order = _rank_lists_below_sections(order, found, numbers, style_ranks)
    keys = {i: (_family_rank(m.family, order), m.depth) for i, m in found.items()}
    # Compress the distinct (rank, depth) keys actually present into contiguous levels, so a
    # document that starts at "1." is not forced to start at depth 2.
    key_to_level = {
        key: lvl for lvl, key in enumerate(sorted(set(keys.values())), start=1)
    }
    return _Numbering({i: key_to_level[key] for i, key in keys.items()}, links)


def _infer_from_numbering(
    headings: list[SectionHeaderItem],
    options: HeadingHierarchyOptions,
    lexicon: KeywordLexicon,
) -> dict[int, int]:
    """Map heading index -> level from numbering markers (relative, compressed levels)."""
    return _read_numbering(headings, options, lexicon).levels


@dataclass(frozen=True)
class _HeadingStyle:
    """The visual style of a heading, used as the ranking key of the style fallback."""

    size: float  # median height of the underlying cells, as a font-size proxy
    weight_cls: int = 0  # 0 light/regular, 1 medium/semibold, 2 bold and above
    italic: bool = False
    caps: bool = False


# Share of the heading's characters that must be italic for the heading to count as italic.
_ITALIC_RATIO = 0.6

# Layout labels whose text lines the style signal reads.
_STYLE_LABELS = frozenset({DocItemLabel.SECTION_HEADER, DocItemLabel.LIST_ITEM})


def _is_all_caps(text: str) -> bool:
    """Whether the text is written in capitals (ignoring digits and punctuation)."""
    letters = [char for char in text if char.isalpha()]
    return len(letters) >= 4 and all(char.isupper() for char in letters)


def _heading_style(
    item: SectionHeaderItem,
    parsed_pages: dict[int, SegmentedPdfPage],
    options: HeadingHierarchyOptions,
) -> _HeadingStyle | None:
    """Style of a heading, derived from the parsed PDF cells overlapping it.

    Weight and slant are a character-weighted vote across those cells, since a heading can mix
    fonts (a regular "1.1 " in front of a bold title). Cells without font information -- OCR
    output, the pypdfium2 backend, or names that carry no recognizable styling -- contribute
    their size but leave the heading at the regular weight, so the ranking degrades to font size.
    """
    if not item.prov:
        return None
    prov = item.prov[0]
    parsed = parsed_pages.get(prov.page_no)
    if parsed is None:
        return None

    page_height = parsed.dimension.height
    hbox = prov.bbox.to_top_left_origin(page_height)
    heights: list[float] = []
    weights: Counter[int] = Counter()
    styled_chars = 0
    italic_chars = 0
    for cell in parsed.textline_cells:
        if not cell.text or not cell.text.strip():
            continue
        cbox = cell.rect.to_bounding_box().to_top_left_origin(page_height)
        if not hbox.overlaps(cbox):
            continue
        heights.append(cell.rect.height)

        if not options.use_font_style or not isinstance(cell, PdfTextCell):
            continue
        style = parse_font_style(cell.font_name)
        if not style.known:
            continue
        chars = len(cell.text.strip())
        weights[weight_class(style.weight)] += chars
        styled_chars += chars
        if style.italic:
            italic_chars += chars

    if not heights:
        return None
    size = median(heights)
    if not options.use_font_style:
        return _HeadingStyle(size=size)
    return _HeadingStyle(
        size=size,
        # On a tie, the heavier class wins: emphasis is what makes a heading stand out.
        weight_cls=max(weights, key=lambda cls: (weights[cls], cls), default=0),
        italic=bool(styled_chars) and italic_chars / styled_chars >= _ITALIC_RATIO,
        caps=_is_all_caps(item.text),
    )


def _cluster_sizes(sizes: set[float], tolerance: float) -> dict[float, int]:
    """Group font sizes into clusters, largest first, and map each size to its cluster index.

    The size of a heading is the median height of its cells, which measures the glyphs that are
    actually on the line rather than the font size: a heading with descenders ("Securing and
    protecting") measures a couple of points taller than one without ("Contents") in the very same
    font. Treating every distinct height as its own level therefore invents levels and, because
    each level then holds a single heading, leaves no headings for weight or slant to separate.
    Consecutive sizes within ``tolerance`` (relative) are merged to absorb that measurement noise.
    """
    clusters: dict[float, int] = {}
    index = 0
    previous: float | None = None
    for size in sorted(sizes, reverse=True):
        if previous is not None and (previous - size) > tolerance * previous:
            index += 1
        clusters[size] = index
        previous = size
    return clusters


def _infer_from_style(
    headings: list[SectionHeaderItem],
    parsed_pages: dict[int, SegmentedPdfPage],
    options: HeadingHierarchyOptions,
) -> dict[int, int]:
    """Map heading index -> level from the heading styles (most prominent style = level 1)."""
    if not parsed_pages:
        return {}
    styles: dict[int, _HeadingStyle] = {}
    for i, heading in enumerate(headings):
        style = _heading_style(heading, parsed_pages, options)
        if style is not None:
            styles[i] = style
    if not styles:
        return {}

    clusters = _cluster_sizes(
        {style.size for style in styles.values()}, options.style_size_tolerance
    )
    # Order by size first, then by how much the heading stands out within its size: heavier before
    # lighter, upright before italic (italic sits lighter on the page), capitals before mixed case.
    keys = {
        i: (clusters[style.size], -style.weight_cls, style.italic, not style.caps)
        for i, style in styles.items()
    }
    # Compress the distinct keys actually present into contiguous levels, so a signal that does
    # not vary across the document's headings (e.g. all of them bold) adds no levels.
    ranked = {key: lvl for lvl, key in enumerate(sorted(set(keys.values())), start=1)}
    return {i: ranked[key] for i, key in keys.items()}


# A single numbered heading is weak evidence ("U.S. Citizens" reads as the marker "U."), and its
# style alone would decide the level of every unnumbered heading.
_MIN_ANCHOR_HEADINGS = 2


def _part_styles(
    numbering_levels: dict[int, int],
    style_ranks: dict[int, int],
    anchors: list[tuple[int, int]],
    firsts: frozenset[int],
) -> set[int]:
    """Style ranks, more prominent than every numbering level, that start a new part.

    A style counts when one of its headings restarts the top numbering level: a top-level
    heading comes before it, and the next one after it starts a run ("A.", "B.", then "A."
    again). A style also counts when it has two or more headings and each of them opens a
    top-level numbered section ("General Provisions" before "1.", "Special Provisions" before
    "3."). A single title above "1. Introduction" does not count, so it stays a peer.
    """
    if any(upper > lower for (_, upper), (_, lower) in pairwise(anchors)):
        return set()  # the numbering and the style disagree, so neither tells the parts
    top_level, top_rank = anchors[0]
    tops = sorted(i for i, level in numbering_levels.items() if level == top_level)
    following = dict(pairwise(sorted(numbering_levels.keys() | style_ranks.keys())))
    parts: set[int] = set()
    members: Counter[int] = Counter()
    openers: Counter[int] = Counter()
    for i, rank in style_ranks.items():
        if i in numbering_levels or rank >= top_rank:
            continue
        members[rank] += 1
        if numbering_levels.get(following.get(i, -1)) == top_level:
            openers[rank] += 1
        after = bisect_right(tops, i)
        if 0 < after < len(tops) and tops[after] in firsts:
            parts.add(rank)
    return parts | {
        rank for rank, count in members.items() if count >= 2 and openers[rank] == count
    }


def _continuity_bounds(
    ties: dict[int, tuple[int, ...]],
    numbering_levels: dict[int, int],
    positions: list[int],
) -> dict[int, int]:
    """For each position, the deepest numbering level whose tie spans across it.

    A heading at a position inside ``(tie, numbered heading)`` must not become the parent of
    that numbered heading, so it must not sit above the level of that heading.
    """
    spans = sorted((min(linked), i, numbering_levels[i]) for i, linked in ties.items())
    open_spans: list[tuple[int, int]] = []  # (-level, end)
    bounds: dict[int, int] = {}
    k = 0
    for position in sorted(positions):
        while k < len(spans) and spans[k][0] < position:
            heapq.heappush(open_spans, (-spans[k][2], spans[k][1]))
            k += 1
        while open_spans and open_spans[0][1] <= position:
            heapq.heappop(open_spans)
        if open_spans:
            bounds[position] = -open_spans[0][0]
    return bounds


def _small_label_levels(
    numbering_levels: dict[int, int], anchors: list[tuple[int, int]]
) -> dict[int, int]:
    """Numbering levels whose headings are labels, printed smaller than the sections they hold.

    Maps each such level ("PART I" above a larger "1. Definitions") to the style rank of the
    most prominent level inside it. An unnumbered heading with the style of those sections
    belongs beside them and not beside the labels.
    """
    rank_of = dict(anchors)
    levels = [numbering_levels[i] for i in sorted(numbering_levels)]
    spans: dict[int, tuple[int, int]] = {}
    for k, level in enumerate(levels):
        spans[level] = (spans.get(level, (k, k))[0], k)
    labels: dict[int, int] = {}
    for level, rank in anchors:
        first, last = spans[level]
        inside = min(
            (
                rank_of[deeper]
                for deeper in levels[first + 1 : last]
                if deeper > level and deeper in rank_of
            ),
            default=rank,
        )
        if inside < rank:
            labels[level] = inside
    return labels


def _align_style_to_numbering(
    numbering_levels: dict[int, int],
    style_ranks: dict[int, int],
    links: _NumberLinks | None = None,
    tree_levels: bool = True,
) -> dict[int, int]:
    """Place the unnumbered headings on the scale of the numbering levels.

    Each signal compresses its own keys into levels that start at 1, so style level 3 and
    numbering level 3 are not the same depth. Each numbering level is therefore anchored at the
    typical style rank of its headings. An unnumbered heading takes the level of the numbered
    headings that share its style. A heading styled between two levels gets a level of its own
    between them when the nearest heading before it at the upper level or above is numbered,
    and the upper level otherwise. A heading more prominent than every numbered heading takes
    the top level, or a level above it when its style starts new parts (see
    :func:`_part_styles`). Headings less prominent than every level get levels below the
    deepest one. A top level of small labels does not count for a heading in the style of the
    larger sections under them (see :func:`_small_label_levels`). The numbered headings keep
    their order.

    ``links`` keeps the numbering intact: an unnumbered heading that falls inside a numbered
    run ("3.1", it, "3.2") or between a number and its parent ("3", it, "3.1") is placed no
    higher than the level of that run. Part headings are the exception, because the numbering
    of the sections can continue from one part to the next. With ``tree_levels``, the final
    level of each heading is its depth in the merged heading tree, so a level of its own only
    moves the headings below it, not the rest of the document. This includes the numbered
    headings: "2.1.1" directly after "2." is one level below it, not two.
    """
    ranks_by_level: dict[int, list[int]] = {}
    for i, level in numbering_levels.items():
        if i in style_ranks:
            ranks_by_level.setdefault(level, []).append(style_ranks[i])
    if sum(len(ranks) for ranks in ranks_by_level.values()) < _MIN_ANCHOR_HEADINGS:
        return {
            **{i: r for i, r in style_ranks.items() if i not in numbering_levels},
            **numbering_levels,
        }
    anchors = sorted(
        (level, median_low(ranks)) for level, ranks in ranks_by_level.items()
    )
    links = links or _NumberLinks()
    unnumbered = [i for i in style_ranks if i not in numbering_levels]
    parts = _part_styles(numbering_levels, style_ranks, anchors, links.firsts)
    bounds = _continuity_bounds(links.ties, numbering_levels, unnumbered)
    labels = _small_label_levels(numbering_levels, anchors)
    deepest = max(numbering_levels.values())

    keys: dict[int, tuple[int, int, int]] = {}
    depths: dict[int, int] = {}
    # The open headings of the merged tree, outermost first; their keys strictly increase.
    path: list[tuple[int, int, int]] = []
    numbered_path: list[bool] = []
    for i in sorted(numbering_levels.keys() | style_ranks.keys()):
        if i in numbering_levels:
            key = (numbering_levels[i], 0, 0)
        else:
            rank = style_ranks[i]
            key = (deepest, 1, rank)
            upper: int | None = None
            for level, anchor in anchors:
                if anchor == rank:
                    key = (level, 0, 0)
                    break
                if anchor > rank:
                    if upper is None and labels.get(level, anchor) <= rank:
                        continue
                    if upper is None:
                        key = (level, -1, rank) if rank in parts else (level, 0, 0)
                    else:
                        host = bisect_right(path, (upper, 0, 0)) - 1
                        in_numbered = host >= 0 and numbered_path[host]
                        key = (level, -1, rank) if in_numbered else (upper, 0, 0)
                    break
                upper = level
            if rank not in parts:
                key = max(key, (bounds.get(i, 0), 0, 0))
        while path and path[-1] >= key:
            path.pop()
            numbered_path.pop()
        keys[i] = key
        depths[i] = len(path) + 1
        path.append(key)
        numbered_path.append(i in numbering_levels)

    if tree_levels:
        return depths
    ranked = {key: lvl for lvl, key in enumerate(sorted(set(keys.values())), start=1)}
    return {i: ranked[key] for i, key in keys.items()}


# --------------------------------------------------------------------------------- bookmarks


def _norm(text: str) -> str:
    """Lower-case, collapse whitespace and trim outer punctuation for matching.

    NFC-normalize first, so canonically equivalent spellings (a composed accent
    vs. the same accent as a combining character) compare equal.
    """
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "").lower()).strip()
    # Trim leading/trailing punctuation (incl. unicode dash variants) and underscores.
    return re.sub(r"^[\W_]+|[\W_]+$", "", s)


def _strip_marker(text: str, lexicon: KeywordLexicon = _DEFAULT_LEXICON) -> str:
    """Strip the leading numbering marker, so a bookmark "Definitions" matches an on-page
    heading "1.1 Definitions" (and vice-versa)."""
    return lexicon.strip_marker(text)


def _match_score(
    cand_text: str, bm_title: str, lexicon: KeywordLexicon = _DEFAULT_LEXICON
) -> float:
    """Fuzzy similarity in 0..1 between a detected heading and a bookmark title.

    Both strings are compared with and without their leading numbering marker (bookmarks often
    omit or carry a different marker), and containment of one normalized title in the other
    boosts the score (bookmarks are frequently truncated).
    """
    variants_a = {_norm(cand_text), _norm(_strip_marker(cand_text, lexicon))} - {""}
    variants_b = {_norm(bm_title), _norm(_strip_marker(bm_title, lexicon))} - {""}
    best = 0.0
    for a in variants_a:
        for b in variants_b:
            best = max(best, SequenceMatcher(None, a, b).ratio())
            if len(a) >= 4 and len(b) >= 4 and (a in b or b in a):
                best = max(best, 0.92)
    return best


def _headings_in_reading_order(document: DoclingDocument) -> list[SectionHeaderItem]:
    """The section headers of the document, in the order of its tree.

    The numbering is read from one heading to the next, and a heading that was promoted from a
    list item is the last entry of ``document.texts``.
    """
    headings = [item for item in document.texts if isinstance(item, SectionHeaderItem)]
    tree = document.iterate_items(
        traverse_pictures=True,
        included_content_layers={heading.content_layer for heading in headings},
    )
    place = {item.self_ref: n for n, (item, _) in enumerate(tree)}
    return sorted(headings, key=lambda item: place.get(item.self_ref, len(place)))


def _item_page_and_top(
    item: SectionHeaderItem | ListItem, document: DoclingDocument
) -> tuple[int | None, float | None]:
    """Return ``(1-based page, top-left-origin top)`` for a text item, when derivable."""
    if not item.prov:
        return None, None
    prov = item.prov[0]
    page = document.pages.get(prov.page_no)
    if page is not None and page.size is not None:
        return prov.page_no, prov.bbox.to_top_left_origin(page.size.height).t
    return prov.page_no, None


def _infer_from_bookmarks(
    document: DoclingDocument,
    outline: list[_PdfOutlineItem],
    options: HeadingHierarchyOptions,
    lexicon: KeywordLexicon,
) -> dict[int, int]:
    """Match the PDF outline to detected headings/list-items and return authoritative levels.

    Returns ``id(item) -> level`` for every confidently matched heading (existing or promoted).
    A matched list-item is promoted to a ``SectionHeaderItem`` in place. The mapping is keyed by
    object identity so it survives the ``texts`` reshuffling that promotion causes.
    """
    candidates: list[SectionHeaderItem | ListItem] = [
        item
        for item in document.texts
        if isinstance(item, (SectionHeaderItem, ListItem))
    ]
    if not candidates:
        return {}

    info = [(item, *_item_page_and_top(item, document)) for item in candidates]
    claimed: set[int] = set()
    matches: list[tuple[SectionHeaderItem | ListItem, int]] = []

    for bm in outline:
        title = (bm.title or "").strip()
        if not title:
            continue
        threshold = options.bookmark_match_threshold
        if bm.page_no is None:
            threshold = min(1.0, threshold + 0.1)  # cross-page match must be stronger

        best_idx: int | None = None
        best_score = 0.0
        best_dist = float("inf")
        for idx, (item, page_no, top) in enumerate(info):
            if idx in claimed:
                continue
            if bm.page_no is not None and page_no is not None and page_no != bm.page_no:
                continue
            score = _match_score(item.text, title, lexicon)
            if score < threshold:
                continue
            dist = (
                abs(top - bm.y_top)
                if (top is not None and bm.y_top is not None)
                else float("inf")
            )
            if score > best_score + 1e-6 or (
                abs(score - best_score) <= 1e-6 and dist < best_dist
            ):
                best_idx, best_score, best_dist = idx, score, dist
        if best_idx is not None:
            claimed.add(best_idx)
            matches.append((info[best_idx][0], bm.level))

    if not matches:
        return {}

    # Compress the raw bookmark depths actually used into contiguous 1-based levels.
    used_levels = sorted({lvl for _, lvl in matches})
    level_map = {lvl: i + 1 for i, lvl in enumerate(used_levels)}

    result: dict[int, int] = {}
    for item, raw_level in matches:
        level = level_map[raw_level]
        if isinstance(item, ListItem):
            # Promote a mis-classified list-item: same content/position, now a heading.
            heading = SectionHeaderItem(
                self_ref=item.self_ref,  # reassigned by replace_item's insert
                parent=item.parent,
                content_layer=item.content_layer,
                prov=item.prov,
                orig=item.orig,
                text=item.text,
                formatting=item.formatting,
                hyperlink=item.hyperlink,
                level=level,
            )
            document.replace_item(new_item=heading, old_item=item)
            result[id(heading)] = level
        else:
            result[id(item)] = level
    return result


class HeadingHierarchyModel:
    """Assigns ``SectionHeaderItem.level`` on an already-assembled ``DoclingDocument``.

    Intended to run right after the reading-order model. It accepts a ``ConversionResult``
    and returns the (in-place modified) ``DoclingDocument``. The core logic is exposed via
    :meth:`assign_heading_levels`, which works on a bare ``DoclingDocument`` (plus optional
    parsed pages for the style fallback) so it can be reused outside the pipeline.
    """

    def __init__(self, options: HeadingHierarchyOptions):
        self.options = options
        self._lexicon = KeywordLexicon(
            options.numbering_keywords, options.numbering_number_words
        )

    def retain_parsed_lines(self, page: Page) -> SegmentedPdfPage | None:
        """Return the part of a finished page's ``parsed_page`` that this stage reads later.

        The pipeline releases the parsed pages before assembly to save memory, but the style
        signal reads the text lines of the headings during assembly. Only the text lines that
        overlap a section header, or a list item that a bookmark can promote, are kept.
        """
        parsed = page.parsed_page
        layout = page.predictions.layout
        if not (self.options.enabled and self.options.use_style) or (
            parsed is None or layout is None
        ):
            return None
        height = parsed.dimension.height
        boxes = [
            cluster.bbox.to_top_left_origin(height)
            for cluster in layout.clusters
            if cluster.label in _STYLE_LABELS
        ]
        lines = [
            cell
            for cell in parsed.textline_cells
            if any(
                box.overlaps(cell.rect.to_bounding_box().to_top_left_origin(height))
                for box in boxes
            )
        ]
        return SegmentedPdfPage(
            dimension=parsed.dimension,
            char_cells=[],
            word_cells=[],
            textline_cells=lines,
            has_lines=bool(lines),
        )

    def __call__(self, conv_res: ConversionResult) -> DoclingDocument:
        document = conv_res.document
        if not self.options.enabled:
            return document

        parsed_pages: dict[int, SegmentedPdfPage] = {}
        if self.options.use_style:
            parsed_pages = {
                page.page_no: page.parsed_page
                for page in conv_res.pages
                if page.parsed_page is not None
            }
        outline = conv_res._pdf_outline if self.options.use_bookmarks else None
        try:
            return self.assign_heading_levels(
                document, parsed_pages=parsed_pages, outline=outline
            )
        finally:
            # Release the transient outline once consumed.
            conv_res._pdf_outline = None

    def assign_heading_levels(
        self,
        document: DoclingDocument,
        parsed_pages: dict[int, SegmentedPdfPage] | None = None,
        outline: list[_PdfOutlineItem] | None = None,
    ) -> DoclingDocument:
        """Assign heading levels in place from the configured signals.

        Precedence: bookmarks (when confidently matched) > numbering > style. The bookmark pass
        may promote a mis-classified list-item to a heading. Style levels are placed on the
        numbering scale, so an unnumbered heading lands beside or below the numbered headings
        according to its style. Headings with no applicable signal keep their existing level.
        ``parsed_pages`` (page number -> parsed page) is only needed for the style fallback;
        ``outline`` (PDF bookmarks) for bookmark inference.
        """
        # Bookmark pass first: it may promote list-items, changing the set of headings, so it
        # has to run before the heading list is collected.
        bookmark_levels: dict[int, int] = {}
        if self.options.use_bookmarks and outline:
            bookmark_levels = _infer_from_bookmarks(
                document, outline, self.options, self._lexicon
            )

        headings = _headings_in_reading_order(document)
        if not headings:
            return document

        levels: dict[int, int] = {}
        # Bookmarks are authoritative: seed levels first so numbering/style cannot override them.
        for i, heading in enumerate(headings):
            level = bookmark_levels.get(id(heading))
            if level is not None:
                levels[i] = level
        style_ranks: dict[int, int] = {}
        if self.options.use_style and parsed_pages:
            style_ranks = _infer_from_style(headings, parsed_pages, self.options)
        numbering = _Numbering()
        if self.options.use_numbering:
            numbering = _read_numbering(
                headings, self.options, self._lexicon, style_ranks
            )
        # Bookmark levels follow the outline, not the merged tree, so depths would not match them.
        for i, level in _align_style_to_numbering(
            numbering.levels,
            style_ranks,
            numbering.links,
            tree_levels=not bookmark_levels,
        ).items():
            levels.setdefault(i, level)  # do not override a bookmark-derived level

        for i, heading in enumerate(headings):
            level = levels.get(i)
            if level is not None:
                heading.level = max(1, min(int(level), self.options.max_level))
        return document
