# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for PageAssembleModel."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from docling_core.types.doc import BoundingBox, DocItemLabel, Size
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfHyperlink,
    SegmentedPdfPage,
    TextCell,
)
from pydantic import AnyUrl

from docling.datamodel.base_models import Cluster, LayoutPrediction, Page
from docling.models.stages.page_assemble.page_assemble_model import (
    PageAssembleModel,
    PageAssembleOptions,
)


@pytest.fixture
def model() -> PageAssembleModel:
    return PageAssembleModel(options=PageAssembleOptions())


class TestSanitizeTextLigatures:
    """Tests for Unicode ligature expansion in sanitize_text()."""

    def test_fi_ligature_no_space(self, model):
        """U+FB01 ﬁ → fi (no spurious space)."""
        assert model.sanitize_text(["\ufb01eld"]) == "field"

    def test_fl_ligature_no_space(self, model):
        """U+FB02 ﬂ → fl (no spurious space)."""
        assert model.sanitize_text(["\ufb02ow"]) == "flow"

    def test_fi_ligature_with_spurious_space(self, model):
        """U+FB01 ﬁ followed by spurious space before word char → fi (space absorbed)."""
        assert model.sanitize_text(["\ufb01 eld"]) == "field"

    def test_fl_ligature_with_spurious_space(self, model):
        """U+FB02 ﬂ followed by spurious space before word char → fl (space absorbed)."""
        assert model.sanitize_text(["\ufb02 ow"]) == "flow"

    def test_ff_ligature(self, model):
        """U+FB00 ﬀ → ff."""
        assert model.sanitize_text(["\ufb00"]) == "ff"

    def test_fi_ligature(self, model):
        """U+FB01 ﬁ → fi."""
        assert model.sanitize_text(["\ufb01"]) == "fi"

    def test_fl_ligature(self, model):
        """U+FB02 ﬂ → fl."""
        assert model.sanitize_text(["\ufb02"]) == "fl"

    def test_ffi_ligature(self, model):
        """U+FB03 ﬃ → ffi."""
        assert model.sanitize_text(["\ufb03"]) == "ffi"

    def test_ffl_ligature(self, model):
        """U+FB04 ﬄ → ffl."""
        assert model.sanitize_text(["\ufb04"]) == "ffl"

    def test_long_st_ligature(self, model):
        """U+FB05 ﬅ → st."""
        assert model.sanitize_text(["\ufb05"]) == "st"

    def test_st_ligature(self, model):
        """U+FB06 ﬆ → st."""
        assert model.sanitize_text(["\ufb06"]) == "st"

    def test_ligature_space_at_word_boundary_preserved(self, model):
        """Space after ligature at word boundary (not before word char) is preserved."""
        assert model.sanitize_text(["\ufb01eld of view"]) == "field of view"

    def test_multiple_ligatures_in_text(self, model):
        """Multiple ligatures in a single text block are all expanded."""
        # "ﬁeld" + space + "ﬂow" → "field flow"
        assert model.sanitize_text(["\ufb01eld \ufb02ow"]) == "field flow"

    def test_ligature_with_spurious_space_in_multiline(self, model):
        """Ligature with spurious space works correctly across multi-line input."""
        assert model.sanitize_text(["\ufb01 eld", "of view"]) == "field of view"

    def test_ij_capital_ligature(self, model):
        """U+0132 Ĳ → IJ (Dutch capital ligature)."""
        assert model.sanitize_text(["\u0132ssel"]) == "IJssel"

    def test_ij_small_ligature(self, model):
        """U+0133 ĳ → ij (Dutch small ligature)."""
        assert model.sanitize_text(["be\u0133"]) == "beij"

    def test_private_use_glyph_stripped(self, model):
        """U+F0A0 private-use glyph is discarded (emitted by some PDF fonts)."""
        assert model.sanitize_text(["hello\uf0a0world"]) == "helloworld"

    def test_private_use_glyph_with_spurious_space_stripped(self, model):
        """U+F0A0 followed by a real word-boundary space preserves the space.

        Unlike true ligatures (which are always intra-word), U+F0A0 maps to "".
        When it sits between two actual words the trailing space is a genuine word
        separator and must be re-emitted so the words remain distinct.
        """
        assert model.sanitize_text(["hello\uf0a0 world"]) == "hello world"

    def test_pua_glyph_at_string_start(self, model):
        """U+F0A0 at start of string is discarded, rest preserved."""
        assert model.sanitize_text(["\uf0a0word"]) == "word"

    def test_pua_glyph_at_string_end(self, model):
        """U+F0A0 at end of string is discarded."""
        assert model.sanitize_text(["word\uf0a0"]) == "word"

    def test_pua_glyph_alone(self, model):
        """U+F0A0 in isolation produces empty string."""
        assert model.sanitize_text(["\uf0a0"]) == ""

    def test_pua_glyph_preserves_word_boundary_space(self, model):
        """U+F0A0 between words preserves the separating space."""
        assert model.sanitize_text(["hello\uf0a0 world"]) == "hello world"

    def test_pua_glyph_no_space_merges(self, model):
        """U+F0A0 with no following space still merges adjacent chars."""
        assert model.sanitize_text(["hello\uf0a0world"]) == "helloworld"

    def test_ij_capital_standalone(self, model):
        """U+0132 as standalone token preserves trailing space."""
        # "IJ is een rivier" — IJ appears as a standalone word
        assert model.sanitize_text(["\u0132 is"]) == "IJ is"


class TestSanitizeTextHyphenation:
    """Tests for end-of-line hyphen handling in sanitize_text()."""

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            (["algo-", "rithms"], "algorithms"),
            (["the veri-", "fication step"], "the verification step"),
            # Uppercase hyphenation continues in uppercase, so the hyphen is a break.
            (["INFOR-", "MATION"], "INFORMATION"),
            # A mixed-case word split before a capital is still a break.
            (["Table-", "Former"], "TableFormer"),
            (["Java-", "Script"], "JavaScript"),
        ],
    )
    def test_attached_hyphen_joins_split_word(self, model, lines, expected):
        """A hyphen attached to the previous word marks a word split and is dropped."""
        assert model.sanitize_text(list(lines)) == expected

    def test_attached_hyphen_on_non_alnum_token_is_kept(self, model):
        """An underscore-bearing token is not treated as a split word (unchanged)."""
        assert model.sanitize_text(["foo_bar-", "baz"]) == "foo_bar-baz"

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            # Chemical nomenclature, as reported: the prefix is one character.
            (
                ["undecanal or n-", "tridecanal, from each blend"],
                "undecanal or n-tridecanal, from each blend",
            ),
            (["i-", "butyric acid"], "i-butyric acid"),
            # A locant opens the continuation.
            (["6-methyl-", "5-hepten-2-one"], "6-methyl-5-hepten-2-one"),
            (["COVID-", "19 cases"], "COVID-19 cases"),
            # Uppercase abbreviation + lowercase continuation is a real hyphen.
            (["the DNA-", "binding domain"], "the DNA-binding domain"),
            (["EØS-", "rettslige"], "EØS-rettslige"),
            # Lowercase prefix + capitalized continuation is a real hyphen.
            (
                ["patients with non-", "Hodgkin lymphoma"],
                "patients with non-Hodgkin lymphoma",
            ),
            (["the anti-", "American campaign"], "the anti-American campaign"),
            (["before the pre-", "COVID period"], "before the pre-COVID period"),
            # Trade-off: a lowerCamelCase word split at its capital also keeps
            # the hyphen. Prefix + proper noun (non-Hodgkin) is far more common.
            (["use the get-", "Value method"], "use the get-Value method"),
            # A vowel sign ends the word: Hindi, Bengali and Telugu compounds.
            (["वह कभी-", "कभी आता है"], "वह कभी-कभी आता है"),
            (["উত্তর-পশ্চিমী-", "দক্ষিণ"], "উত্তর-পশ্চিমী-দক্ষিণ"),
            (["ఆయన కవి-", "పండితుడు"], "ఆయన కవి-పండితుడు"),
        ],
    )
    def test_attached_hyphen_belonging_to_word_is_kept(self, model, lines, expected):
        """A hyphen no hyphenation rule could have placed is part of the word."""
        assert model.sanitize_text(list(lines)) == expected

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            # Wrapped CLI flag, as reported: the dash must not be swallowed.
            (
                ["gsh create_diameter_peer -ip 10.0.8.72 -pn 1 -", "prio 3 -dh mme"],
                "gsh create_diameter_peer -ip 10.0.8.72 -pn 1 - prio 3 -dh mme",
            ),
            # Separator dash between title parts.
            (
                ["editors, Computer Vision -", "ECCV 2020 , pages 564-580"],
                "editors, Computer Vision - ECCV 2020 , pages 564-580",
            ),
            # Bullet marker isolated on its own line.
            (
                ["-", "Human Resources can see the unmasked TAX_ID"],
                "- Human Resources can see the unmasked TAX_ID",
            ),
            # Wrapped negative number: the sign must survive.
            (["cost is -", "5.00 USD"], "cost is - 5.00 USD"),
            # Separator dash after a word that ends with a vowel sign.
            (["दिल्ली -", "भारत"], "दिल्ली - भारत"),
        ],
    )
    def test_detached_hyphen_is_preserved(self, model, lines, expected):
        """A hyphen following whitespace is a literal character, not a word split."""
        assert model.sanitize_text(list(lines)) == expected


def _make_page(hyperlinks: list[PdfHyperlink], page_height: float = 100.0) -> Page:
    """Create a Page with mocked parsed_page carrying the given hyperlinks."""
    page = Page(page_no=0, size=Size(width=200, height=page_height))
    pp = MagicMock(spec=SegmentedPdfPage)
    pp.hyperlinks = hyperlinks
    page.parsed_page = pp
    return page


def _make_hyperlink(
    left: float,
    bottom: float,
    right: float,
    top: float,
    uri: str | None = "https://example.com",
) -> PdfHyperlink:
    """Create a PdfHyperlink with a BOTTOMLEFT-origin rect."""
    return PdfHyperlink(
        index=0,
        rect=BoundingRectangle(
            r_x0=left,
            r_y0=bottom,
            r_x1=right,
            r_y1=bottom,
            r_x2=right,
            r_y2=top,
            r_x3=left,
            r_y3=top,
        ),
        uri=uri,
    )


class TestMatchHyperlink:
    """Tests for _match_hyperlink() spatial matching."""

    def test_no_hyperlinks(self):
        page = _make_page([])
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        assert PageAssembleModel._match_hyperlink(bbox, page) is None

    def test_no_parsed_page(self):
        page = Page(page_no=0, size=Size(width=200, height=100))
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        assert PageAssembleModel._match_hyperlink(bbox, page) is None

    def test_single_hyperlink_full_overlap(self):
        """Hyperlink rect fully covers the cluster → match."""
        # Cluster at TOPLEFT (10, 10)-(90, 20) = BOTTOMLEFT (10, 80)-(90, 90)
        hl = _make_hyperlink(left=10, bottom=80, right=90, top=90)
        page = _make_page([hl])
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        result = PageAssembleModel._match_hyperlink(bbox, page)
        assert result is not None
        assert str(result) == "https://example.com/"

    def test_below_threshold_returns_none(self):
        """Hyperlink covers <50% of cluster → no match."""
        # Cluster is 80 wide, hyperlink only covers 30 of it
        hl = _make_hyperlink(left=10, bottom=80, right=40, top=90)
        page = _make_page([hl])
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        result = PageAssembleModel._match_hyperlink(bbox, page)
        assert result is None

    def test_internal_link_skipped(self):
        """Hyperlink with uri=None (internal PDF link) is skipped."""
        hl = _make_hyperlink(left=10, bottom=80, right=90, top=90, uri=None)
        page = _make_page([hl])
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        assert PageAssembleModel._match_hyperlink(bbox, page) is None

    def test_best_uri_wins(self):
        """When two URIs overlap the cluster, the one with higher coverage wins."""
        hl_small = _make_hyperlink(
            left=10, bottom=80, right=50, top=90, uri="https://small.com"
        )
        hl_large = _make_hyperlink(
            left=10, bottom=80, right=90, top=90, uri="https://large.com"
        )
        page = _make_page([hl_small, hl_large])
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        result = PageAssembleModel._match_hyperlink(bbox, page)
        assert result is not None
        assert str(result) == "https://large.com/"

    def test_multi_rect_same_uri_aggregated(self):
        """Multiple rects for the same URI aggregate coverage above threshold."""
        # Each rect covers ~35% of the cluster, but together they cover ~70%
        hl1 = _make_hyperlink(
            left=10, bottom=80, right=38, top=90, uri="https://wrapped.com"
        )
        hl2 = _make_hyperlink(
            left=38, bottom=80, right=66, top=90, uri="https://wrapped.com"
        )
        page = _make_page([hl1, hl2])
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        result = PageAssembleModel._match_hyperlink(bbox, page)
        assert result is not None
        assert str(result) == "https://wrapped.com/"

    def test_invalid_url_falls_back_to_path(self):
        """URI that fails AnyUrl validation falls back to Path."""
        hl = _make_hyperlink(
            left=10, bottom=80, right=90, top=90, uri="not a valid url"
        )
        page = _make_page([hl])
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        result = PageAssembleModel._match_hyperlink(bbox, page)
        assert result is not None
        assert isinstance(result, Path)

    def test_no_page_size_returns_none(self):
        page = Page(page_no=0, size=None)
        pp = MagicMock(spec=SegmentedPdfPage)
        pp.hyperlinks = [_make_hyperlink(left=10, bottom=80, right=90, top=90)]
        page.parsed_page = pp
        bbox = BoundingBox(l=10, t=10, r=90, b=20)
        assert PageAssembleModel._match_hyperlink(bbox, page) is None


class TestSanitizeTextArabicPresentationForms:
    """Tests for Arabic presentation-form normalization in sanitize_text()."""

    def test_isolated_and_shaped_letters_are_folded(self, model):
        """Shaped Arabic (U+FE70-U+FEFF) folds to the canonical U+0600 letters."""
        # meem initial, alef final, reh final, seen isolated -> "مارس" (March)
        shaped = "ﻣﺎﺮﺱ"
        assert model.sanitize_text([shaped]) == "مارس"

    def test_lam_alef_ligature_expands_to_two_letters(self, model):
        """U+FEFB (lam-alef ligature) expands to lam + alef, not a single glyph."""
        assert model.sanitize_text(["ﻻ"]) == "لا"

    def test_forms_a_range_is_folded(self, model):
        """Presentation Forms-A (U+FB50-U+FDFF) is normalized too."""
        # U+FEDF is lam initial form; U+FB58 is peh initial form.
        assert model.sanitize_text(["ﭘ"]) == "پ"

    def test_shaped_text_becomes_searchable(self, model):
        """The fold makes extracted Arabic match normally-encoded Arabic."""
        # alef isolated, lam initial, hah medial, reh final, seen isolated
        shaped = "ﺍﻟﺤﺮﺱ"
        assert "الحرس" in model.sanitize_text([shaped])

    def test_canonical_arabic_is_unchanged(self, model):
        """Arabic already in the U+0600 block passes through untouched."""
        assert model.sanitize_text(["مرحبا"]) == "مرحبا"

    def test_superscript_is_not_normalized(self, model):
        """NFKC is scoped to Arabic runs: superscripts must survive."""
        assert model.sanitize_text(["x²"]) == "x²"

    def test_subscript_is_not_normalized(self, model):
        """NFKC is scoped to Arabic runs: subscripts must survive."""
        assert model.sanitize_text(["H₂O"]) == "H₂O"

    def test_fullwidth_is_not_normalized(self, model):
        """NFKC is scoped to Arabic runs: full-width forms must survive."""
        # FULLWIDTH LATIN SMALL LETTERS F, U, L, L (U+FF46, U+FF55, U+FF4C)
        fullwidth = "".join(chr(cp) for cp in (0xFF46, 0xFF55, 0xFF4C, 0xFF4C))
        assert model.sanitize_text([fullwidth]) == fullwidth

    def test_mixed_arabic_and_latin(self, model):
        """Only the Arabic run is folded; surrounding Latin is untouched."""
        assert model.sanitize_text(["2024 ﻣﺎﺮﺱ x²"]) == "2024 مارس x²"


_CHAR_W = 6.0


def _cell(index: int, indent: int, text: str, top: float) -> TextCell:
    left = 90 + indent * _CHAR_W
    bbox = BoundingBox(l=left, t=top, r=left + len(text.strip()) * _CHAR_W, b=top + 10)
    return TextCell(
        index=index,
        rect=BoundingRectangle.from_bounding_box(bbox),
        text=text,
        orig=text,
        from_ocr=False,
    )


def _assemble(model: PageAssembleModel, label: DocItemLabel, cells: list) -> str:
    cluster = Cluster(
        id=1,
        label=label,
        bbox=BoundingBox(l=90, t=100, r=400, b=300),
        cells=cells,
    )
    page = Page(page_no=1, size=Size(width=612, height=792))
    page.predictions.layout = LayoutPrediction(clusters=[cluster])
    page._backend = MagicMock()
    page._backend.is_valid.return_value = True
    list(model(MagicMock(), [page]))
    return page.assembled.elements[0].text


class TestCodeClusterAssembly:
    """CODE clusters keep line breaks and indentation (issue #6234)."""

    def test_multiline_code_keeps_breaks_and_indentation(self, model):
        lines = [
            (0, "int sum_array(const int *arr, int n) {"),
            (4, "int total = 0;"),
            (4, "for (int i = 0; i < n; i++) {"),
            (8, "total += arr[i];"),
            (4, "}"),
            (4, "return total;"),
            (0, "}"),
        ]
        cells = [
            _cell(i, indent, text, top=100 + i * 13)
            for i, (indent, text) in enumerate(lines)
        ]
        assert _assemble(model, DocItemLabel.CODE, cells) == (
            "int sum_array(const int *arr, int n) {\n"
            "    int total = 0;\n"
            "    for (int i = 0; i < n; i++) {\n"
            "        total += arr[i];\n"
            "    }\n"
            "    return total;\n"
            "}"
        )

    def test_single_line_code_is_unchanged(self, model):
        cells = [_cell(0, 0, "print('hello')", top=100)]
        assert _assemble(model, DocItemLabel.CODE, cells) == "print('hello')"

    def test_explicit_leading_whitespace_is_kept(self, model):
        # Extraction kept the spaces in the text; geometry starts at the
        # margin for both lines, so the explicit indent must survive.
        cells = [
            _cell(0, 0, "def f():", top=100),
            _cell(1, 0, "    return 1", top=113),
        ]
        assert _assemble(model, DocItemLabel.CODE, cells) == "def f():\n    return 1"

    def test_same_line_fragments_are_joined(self, model):
        # Syntax-highlighted spans of one visual line arrive as two cells
        # with overlapping vertical extents.
        cells = [
            _cell(0, 0, "return", top=100),
            _cell(1, 7, "total", top=100),
            _cell(2, 0, "}", top=113),
        ]
        assert _assemble(model, DocItemLabel.CODE, cells) == "return total\n}"

    def test_blank_line_is_reinserted(self, model):
        cells = [
            _cell(0, 0, "x = 1", top=100),
            _cell(1, 0, "y = 2", top=139),
        ]
        assert _assemble(model, DocItemLabel.CODE, cells) == "x = 1\n\ny = 2"

    def test_empty_code_cluster(self, model):
        assert _assemble(model, DocItemLabel.CODE, []) == ""
        cells = [_cell(0, 0, "   ", top=100)]
        assert _assemble(model, DocItemLabel.CODE, cells) == ""

    def test_text_cluster_still_joins_into_paragraph(self, model):
        cells = [
            _cell(0, 0, "The following function", top=100),
            _cell(1, 0, "computes the sum.", top=113),
        ]
        assert (
            _assemble(model, DocItemLabel.TEXT, cells)
            == "The following function computes the sum."
        )

    def test_formula_cluster_is_unchanged(self, model):
        cells = [
            _cell(0, 0, "a ^ { 2 }", top=100),
            _cell(1, 0, "+ 8 = 12", top=113),
        ]
        assert _assemble(model, DocItemLabel.FORMULA, cells) == "a ^ { 2 } + 8 = 12"
