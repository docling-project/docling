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
   numbering is far more reliable than styling, which is often uniform.
3. **style** -- the heading's visual style, read from the parsed PDF cells, used only for
   headings that have neither a bookmark match nor recognizable numbering. Headings are ranked
   by font size first -- with near-equal sizes merged, since the size is measured from the cells
   and the same font measures taller on a heading that has descenders -- and then by font weight,
   slant and letter case, so that headings sharing a size are still separated (bold above
   regular, upright above italic, all-caps above mixed). When the document also has numbered
   headings, an unnumbered heading is placed on the numbering scale by comparing its style with
   theirs: it takes the level of the numbered headings that share its style, or the upper of the
   two levels whose styles it falls between.

Apart from promoting a confidently bookmark-matched list-item (which also takes the heading
out of its list group, and splits the group around it), the model only rewrites heading levels
-- it never adds, removes or reorders items. The core
(:meth:`HeadingHierarchyModel.assign_heading_levels`) works on a bare ``DoclingDocument`` so it
can be reused outside the pipeline; the outline drives bookmark inference and the parsed pages
drive the style fallback.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from statistics import median, median_low

from docling_core.types.doc import DocItemLabel, DoclingDocument
from docling_core.types.doc.document import ListGroup, ListItem, SectionHeaderItem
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
    roman_value,
)
from docling.utils.font_style import parse_font_style, weight_class
from docling.utils.pdf_outline import _PdfOutlineItem

_DEFAULT_FAMILY_ORDER = list(DEFAULT_NUMBERING_SCHEMES)
_DEFAULT_LEXICON = KeywordLexicon()

# Single characters that are valid Roman numerals and therefore ambiguous with alpha markers
# (e.g. "I." may be Roman "1" or alpha "9"). Resolved in :func:`_resolve_ambiguous`.
_ROMAN_SINGLES = set("IVXLCDMivxlcdm")

_SECTION_SYMBOL = re.compile(r"^§+\s*\d")  # § 1 / §§ 1.2
_SEP = r"(?:[)\]]|[:\-\u2013\u2014](?=\s|$))"
# Dotted decimal outline (1.1, 1.1.1, ...), terminated by punctuation/space/end.
_DOTTED = re.compile(r"^\(?\s*(\d+(?:\.\d+)+)(?:[.)\]\s]|[:\-\u2013\u2014](?=\s|$)|$)")
# Single Arabic index (1. / 1) / (1) / 1: / 1 -).
_ARABIC = re.compile(r"^\(?\s*(\d+)\s*(?:\.(?!\d)|" + _SEP + r")")
# A bare index is only accepted with document-wide sequence evidence.
_BARE_ARABIC = re.compile(r"^(\d+)\s+\S")
# Single/multi letter marker, optionally parenthesized: (a) / A. / (iv) / IV. / A: / A -
_LETTER = re.compile(r"^\(?\s*([A-Za-z]+)\s*(?:\.|" + _SEP + r")")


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


def _ordinal(marker: _Marker) -> int | None:
    """Position of a resolved Roman/alpha marker in its sequence (``C`` -> 3, ``IV`` -> 4)."""
    if marker.token is None:
        return None
    if marker.family in ("roman_u", "roman_l"):
        return roman_value(marker.token)
    if marker.family in ("alpha_u", "alpha_l") and len(marker.token) == 1:
        return ord(marker.token.lower()) - ord("a") + 1
    return None


def _resolve_ambiguous(markers: list[_Marker | None]) -> None:
    """Resolve single-letter Roman/alpha markers in place, in document order.

    The sequence decides first. The next unambiguous marker of the same case is checked
    first: when it continues the letter's Roman value or its alphabet position, it
    decides, so ``(h) -> (i) -> (ii)`` starts a Roman list at ``(i)`` and ``H. -> I. ->
    J.`` stays alphabetic. Otherwise the previous marker decides: a ``V.`` right after
    ``IV.`` continues the Roman numbering, and a ``C.`` right after ``B.`` continues the
    alphabet, even when the document mixes Roman sections with lettered subsections
    (``I. -> A. -> B. -> II.``). An ``I.`` after ``H.`` is not the ninth letter when it
    opens a new list: ``A.`` comes right after it, or a numeral that does not continue the
    Roman list before it. When the letter continues neither or both sequences
    on either side, document-wide evidence
    decides: a lone ``I.`` is Roman when the document also contains unambiguous Roman
    markers (``II``, ``III`` ...) and alpha when it contains unambiguous alpha markers
    (``B``, ``F`` ...). When that evidence is absent or conflicting, ``I``/``i`` default
    to Roman (the common legal case) and other letters to alpha.
    """

    def _has(family: str) -> bool:
        return any(
            m is not None and not m.ambiguous and m.family == family for m in markers
        )

    upper_roman, upper_alpha = _has("roman_u"), _has("alpha_u")
    lower_roman, lower_alpha = _has("roman_l"), _has("alpha_l")

    # For each index, the next unambiguous Roman/alpha marker after it, per case
    # (upper, lower). One reverse pass keeps the look-ahead linear. The ambiguous
    # markers are only resolved below, at their own index, so they never count here.
    next_by_case: list[tuple[_Marker | None, _Marker | None]] = [(None, None)] * len(
        markers
    )
    next_upper: _Marker | None = None
    next_lower: _Marker | None = None
    for index in range(len(markers) - 1, -1, -1):
        next_by_case[index] = (next_upper, next_lower)
        marker = markers[index]
        if marker is not None and not marker.ambiguous and marker.token is not None:
            if marker.token.isupper():
                next_upper = marker
            else:
                next_lower = marker

    # The ordinal of the latest marker of each family, in document order.
    last: dict[str, int] = {}
    for index, m in enumerate(markers):
        if m is None:
            continue
        if m.ambiguous and m.token is not None:
            upper = m.token.isupper()
            roman_family = "roman_u" if upper else "roman_l"
            alpha_family = "alpha_u" if upper else "alpha_l"
            roman_ordinal = roman_value(m.token)
            alpha_value = ord(m.token.lower()) - ord("a") + 1
            following = next_by_case[index][0 if upper else 1]
            following_ordinal = _ordinal(following) if following else None
            followed_by_roman = (
                following is not None
                and following.family == roman_family
                and following_ordinal == roman_ordinal + 1
            )
            followed_by_alpha = (
                following is not None
                and following.family == alpha_family
                and following_ordinal == alpha_value + 1
            )
            continues_roman = last.get(roman_family) == roman_ordinal - 1
            continues_alpha = last.get(alpha_family) == alpha_value - 1
            if m.token in ("I", "i") and following is not None and following_ordinal:
                opens_letters = (
                    following_ordinal == 1 and following is markers[index + 1]
                )
                opens_numerals = (
                    following.family == roman_family
                    and following_ordinal <= last.get(roman_family, following_ordinal)
                )
                if opens_letters or opens_numerals:
                    continues_alpha = False
            if followed_by_roman != followed_by_alpha:
                roman = followed_by_roman
            elif continues_roman != continues_alpha:
                roman = continues_roman
            else:
                has_roman = upper_roman if upper else lower_roman
                has_alpha = upper_alpha if upper else lower_alpha
                if has_roman and not has_alpha:
                    roman = True
                elif has_alpha and not has_roman:
                    roman = False
                else:
                    roman = m.token in ("I", "i")
            m.family = roman_family if roman else alpha_family
            m.ambiguous = False
        ordinal = _ordinal(m)
        if ordinal is not None:
            last[m.family] = ordinal


def _family_rank(family: str, order: list[str]) -> int:
    key = "arabic" if family == "dotted" else family
    try:
        return order.index(key)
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
        if match is None:
            continue
        number = int(match.group(1))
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


def _infer_from_numbering(
    headings: list[SectionHeaderItem],
    options: HeadingHierarchyOptions,
    lexicon: KeywordLexicon,
) -> dict[int, int]:
    """Map heading index -> level from numbering markers (relative, compressed levels)."""
    order = options.numbering_schemes or _DEFAULT_FAMILY_ORDER
    markers = [_parse_marker(h.text, lexicon) for h in headings]
    _resolve_ambiguous(markers)
    _resolve_bare_arabic(headings, markers)

    keys: dict[int, tuple[int, int]] = {}
    for i, m in enumerate(markers):
        if m is None:
            continue
        keys[i] = (_family_rank(m.family, order), m.depth)
    if not keys:
        return {}

    # Compress the distinct (rank, depth) keys actually present into contiguous levels, so a
    # document that starts at "1." is not forced to start at depth 2.
    key_to_level = {
        key: lvl for lvl, key in enumerate(sorted(set(keys.values())), start=1)
    }
    return {i: key_to_level[key] for i, key in keys.items()}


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


def _anchored_level(rank: int, anchors: list[tuple[int, int]]) -> int | None:
    """Numbering level for an unnumbered heading of the given style rank.

    ``anchors`` are ``(numbering level, style rank)`` pairs, top level first. Returns ``None``
    when the heading is less prominent than every anchor.
    """
    upper = anchors[0][0]
    for level, anchor in anchors:
        if anchor == rank:
            return level
        if anchor > rank:
            return upper
        upper = level
    return None


def _align_style_to_numbering(
    numbering_levels: dict[int, int], style_ranks: dict[int, int]
) -> dict[int, int]:
    """Place the unnumbered headings on the scale of the numbering levels.

    Each signal compresses its own keys into levels that start at 1, so style level 3 and
    numbering level 3 are not the same depth. Each numbering level is therefore anchored at the
    typical style rank of its headings. An unnumbered heading takes the level of the numbered
    headings that share its style. A heading styled between two levels takes the upper one, so
    it holds the numbered headings that follow it, and a heading more prominent than every
    numbered heading takes the top level. Only headings less prominent than every level get new
    levels, below the deepest one. The numbered headings keep their levels.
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

    levels = dict(numbering_levels)
    below: dict[int, int] = {}
    for i, rank in style_ranks.items():
        if i in levels:
            continue
        level = _anchored_level(rank, anchors)
        if level is None:
            below[i] = rank
        else:
            levels[i] = level
    deepest = max(numbering_levels.values())
    below_levels = {
        rank: level
        for level, rank in enumerate(sorted(set(below.values())), start=deepest + 1)
    }
    levels.update({i: below_levels[rank] for i, rank in below.items()})
    return levels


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


def _promote_list_item(
    document: DoclingDocument, item: ListItem, level: int
) -> SectionHeaderItem:
    """Replace a mis-classified list-item by a section header and return the header.

    The header keeps the content and position of the list-item, and the number that PDF output
    has in the marker ("2.") goes back into the text. When the list-item sits in a
    list group, the header must not stay in it: a heading is not a child of a list. The list ends
    before the header, the header takes the parent of the group, and the list-items that followed
    it move to a new list group behind the header. A list group left without items is removed.
    """
    heading = SectionHeaderItem(
        self_ref=item.self_ref,  # reassigned by the insert below
        parent=item.parent,
        content_layer=item.content_layer,
        prov=item.prov,
        orig=item.orig,
        text=f"{item.marker} {item.text}".strip() if item.enumerated else item.text,
        formatting=item.formatting,
        hyperlink=item.hyperlink,
        level=level,
    )
    group = item.parent.resolve(document) if item.parent is not None else None
    if not isinstance(group, ListGroup):
        document.replace_item(new_item=heading, old_item=item)
        return heading

    position = group.children.index(item.get_ref())
    trailing = group.children[position + 1 :]
    document.insert_item_after_sibling(new_item=heading, sibling=group)
    if trailing:
        tail = document.insert_list_group(
            sibling=heading,
            name=group.name,
            content_layer=group.content_layer,
            after=True,
        )
        tail.children = trailing
        for ref in trailing:
            ref.resolve(document).parent = tail.get_ref()
        group.children = group.children[: position + 1]
    # One call: each one walks the whole document. A first item leaves the group empty.
    document.delete_items(node_items=[item, group] if position == 0 else [item])
    return heading


def _infer_from_bookmarks(
    document: DoclingDocument,
    outline: list[_PdfOutlineItem],
    options: HeadingHierarchyOptions,
    lexicon: KeywordLexicon,
) -> dict[int, int]:
    """Match the PDF outline to detected headings/list-items and return authoritative levels.

    Returns ``id(item) -> level`` for every confidently matched heading (existing or promoted).
    A matched list-item is promoted to a ``SectionHeaderItem`` in place (see
    :func:`_promote_list_item`). The mapping is keyed by object identity so it survives the
    ``texts`` reshuffling that promotion causes.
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
            heading = _promote_list_item(document, item, level)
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

        headings = [
            item for item in document.texts if isinstance(item, SectionHeaderItem)
        ]
        if not headings:
            return document

        levels: dict[int, int] = {}
        # Bookmarks are authoritative: seed levels first so numbering/style cannot override them.
        for i, heading in enumerate(headings):
            level = bookmark_levels.get(id(heading))
            if level is not None:
                levels[i] = level
        numbering_levels: dict[int, int] = {}
        if self.options.use_numbering:
            numbering_levels = _infer_from_numbering(
                headings, self.options, self._lexicon
            )
        style_ranks: dict[int, int] = {}
        if self.options.use_style and parsed_pages:
            style_ranks = _infer_from_style(headings, parsed_pages, self.options)
        for i, level in _align_style_to_numbering(
            numbering_levels, style_ranks
        ).items():
            levels.setdefault(i, level)  # do not override a bookmark-derived level

        for i, heading in enumerate(headings):
            level = levels.get(i)
            if level is not None:
                heading.level = max(1, min(int(level), self.options.max_level))
        return document
