# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""OCR rect selection must not OCR programmatic text just because a vector shape crosses it."""

import time
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.labels import DocItemLabel

from docling.backend import (
    docling_parse_backend as docling_parse_backend_mod,
    pypdfium2_backend as pypdfium2_backend_mod,
)
from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
from docling.backend.pdf_backend import (
    MAX_SHAPE_PRIMITIVES,
    PdfPageBackend,
    PdfShapePrimitive,
    classify_subpath_points,
)
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import (
    Cluster,
    InputFormat,
    LayoutPrediction,
    Page,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import OcrMode, OcrOptions
from docling.models.base_ocr_model import BaseOcrModel

# One Helvetica line with a stroked rule 6pt below its baseline, nothing else on the page.
FIXTURE = Path("./tests/data/pdf/fixtures/text_with_vector_rule.pdf")

# Text line plus the rule under it, in top-left page coordinates (page height 792).
RULED_TEXT = BoundingBox(l=60, t=70, r=380, b=105, coord_origin=CoordOrigin.TOPLEFT)
# A region with neither text nor shapes.
EMPTY_REGION = BoundingBox(l=60, t=400, r=380, b=450, coord_origin=CoordOrigin.TOPLEFT)

# A 300x300pt page with Helvetica 18 "Native" at (40,245) and a 24pt-high "HI" built from
# filled rectangles at (150,245) -- drawing coordinates in the PDF bottom-left origin --
# the same glyphs alone at y=145, and a filled highlight behind native text at y=45.
# No bitmaps, no stroked lines.
GLYPH_FIXTURE = Path("./tests/data/pdf/fixtures/text_with_vector_glyphs.pdf")

# One cluster holding both the native text and the vector-outlined glyphs (page height 300).
MIXED_TEXT_AND_GLYPHS = BoundingBox(
    l=30, t=25, r=220, b=75, coord_origin=CoordOrigin.TOPLEFT
)
# The same glyphs with no programmatic text beside them.
VECTOR_GLYPHS_ONLY = BoundingBox(
    l=140, t=125, r=200, b=175, coord_origin=CoordOrigin.TOPLEFT
)
# A filled highlight with native text sitting on it: a shape the text layer explains.
TEXT_BACKED_SHAPE = BoundingBox(
    l=30, t=225, r=180, b=260, coord_origin=CoordOrigin.TOPLEFT
)

# Two constructions a backend's stroked-segment report alone would misread, each
# sharing its cluster with native text (page height 300).
EDGE_FIXTURE = Path("./tests/data/pdf/fixtures/vector_glyph_edge_cases.pdf")

# Letterforms drawn as stroked axis-aligned segments, reported exactly as a rule is.
STROKED_GLYPHS = BoundingBox(l=30, t=70, r=220, b=105, coord_origin=CoordOrigin.TOPLEFT)
# A rule crossing filled letterforms, merged with them into one connected shape.
RULE_THROUGH_GLYPHS = BoundingBox(
    l=30, t=170, r=220, b=205, coord_origin=CoordOrigin.TOPLEFT
)
# A rule drawn as a filled rectangle, which no stroked-segment report mentions.
FILLED_RULE = BoundingBox(l=30, t=235, r=280, b=270, coord_origin=CoordOrigin.TOPLEFT)

# Two constructions where a connected shape reaches well beyond the cluster it
# touches, so what the text layer accounts for must be judged inside the cluster
# (page height 300).
MERGED_FILL_FIXTURE = Path("./tests/data/pdf/fixtures/vector_glyphs_merged_fill.pdf")

# Native text beside filled letterforms that connected-shape merging fuses with a
# large panel below them. The panel carries native text far outside the cluster.
GLYPHS_FUSED_WITH_PANEL = BoundingBox(
    l=30, t=25, r=220, b=75, coord_origin=CoordOrigin.TOPLEFT
)
# Native text whose cluster is crossed, by 2pt, by the top of a text-bearing panel.
PANEL_EDGE_IN_CLUSTER = BoundingBox(
    l=30, t=125, r=130, b=175, coord_origin=CoordOrigin.TOPLEFT
)

# Three filled panels that differ only in how much of them the text layer covers
# (page height 300).
FIGURE_FIXTURE = Path("./tests/data/pdf/fixtures/vector_glyphs_in_figure.pdf")

# A figure panel with one small native caption in a corner and letterforms drawn
# as filled paths in the middle: text covers about 1% of it.
FIGURE_WITH_CAPTION = BoundingBox(
    l=30, t=25, r=280, b=120, coord_origin=CoordOrigin.TOPLEFT
)
# A 14pt shaded band with one short native word: text covers under a tenth of it,
# but it is no thicker than a line of text.
SHADED_BAND = BoundingBox(l=30, t=130, r=280, b=165, coord_origin=CoordOrigin.TOPLEFT)
# A shaded sidebar with four lines of native text covering well over a tenth of it.
SHADED_SIDEBAR = BoundingBox(
    l=30, t=175, r=280, b=275, coord_origin=CoordOrigin.TOPLEFT
)


class _OcrRectsOnlyModel(BaseOcrModel):
    """Minimal concrete `BaseOcrModel`: only the rect selection is under test."""

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        raise NotImplementedError

    @classmethod
    def get_options_type(cls) -> type[OcrOptions]:
        return OcrOptions


def _make_model() -> _OcrRectsOnlyModel:
    return _OcrRectsOnlyModel(
        enabled=True,
        artifacts_path=None,
        options=OcrOptions(
            kind="test", lang=["en"], mode=OcrMode.PDF_AWARE_LAYOUT_REGIONS
        ),
        accelerator_options=AcceleratorOptions(),
    )


def _make_page(
    page_backend: PdfPageBackend,
    cluster_bbox: BoundingBox,
    label: DocItemLabel = DocItemLabel.TEXT,
) -> Page:
    page = Page(page_no=0)
    page._backend = page_backend
    page.size = page_backend.get_size()
    page.predictions.layout = LayoutPrediction(
        clusters=[Cluster(id=0, label=label, bbox=cluster_bbox)]
    )
    return page


def _load_first_page(backend_cls, fixture: Path = FIXTURE):
    doc_backend = InputDocument(
        path_or_stream=fixture,
        format=InputFormat.PDF,
        backend=backend_cls,
    )._backend

    # The threaded backend streams pages and rejects random access.
    if backend_cls is ThreadedDoclingParseDocumentBackend:
        return doc_backend, next(iter(doc_backend.iter_pages()))
    return doc_backend, doc_backend.load_page(0)


def _load_pdf_bytes(backend_cls, pdf_bytes: bytes):
    doc_backend = InputDocument(
        path_or_stream=BytesIO(pdf_bytes),
        format=InputFormat.PDF,
        backend=backend_cls,
        filename="synthetic.pdf",
    )._backend

    if backend_cls is ThreadedDoclingParseDocumentBackend:
        return doc_backend, next(iter(doc_backend.iter_pages()))
    return doc_backend, doc_backend.load_page(0)


def _build_synthetic_pdf(
    content: str,
    *,
    width: int = 612,
    height: int = 792,
    extra_objects: tuple[bytes, ...] = (),
    resources: str = "",
) -> bytes:
    """Build a minimal single-page PDF with Helvetica text and raw drawing operators."""
    stream = content.encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> {resources} >> >>\nendobj\n"
        ).encode("latin-1"),
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        *extra_objects,
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_offset = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


# Synthetic form & table page (612x792, PDF bottom-left origin converted to top-left):
# - Form with stroke-only hollow checkbox (10x10)
# - Form with 4-stroke hollow checkbox (10x10)
# - Form with white-filled stroked field box (58x13)
# - Word-style bordered table using 0.5pt filled border strips + corner dots + empty cells
# - Stroked-cell bordered table (re S per cell) with empty cells
# - Thin stroked-grid bordered table (m l S) with empty cells
_DECORATIVE_FRAMES_PDF = _build_synthetic_pdf(
    """
BT /F1 10 Tf 50 730 Td (1. Name of taxpayer:) Tj ET
q 0 0 0 RG 0.5 w 50 705 10 10 re S Q
BT /F1 10 Tf 65 706 Td (Individual/sole proprietor) Tj ET

q 0 0 0 RG 0.5 w
  50 675 m 60 675 l S
  60 675 m 60 685 l S
  60 685 m 50 685 l S
  50 685 m 50 675 l S
Q
BT /F1 10 Tf 65 676 Td (C Corporation) Tj ET

q 1 1 1 rg 0 0 0 RG 0.5 w 50 640 58 13 re B Q
BT /F1 10 Tf 115 643 Td (Tax classification) Tj ET

BT /F1 9 Tf 60 560 Td (Item) Tj 180 0 Td (Qty) Tj 170 0 Td (Notes) Tj ET
BT /F1 9 Tf 60 500 Td (Widget A) Tj 180 0 Td (3) Tj ET
BT /F1 9 Tf 60 420 Td (Widget B) Tj 180 0 Td (7) Tj ET
q 0 0 0 rg
  50 580 500 0.5 re f
  50 520 500 0.5 re f
  50 450 500 0.5 re f
  50 390 500 0.5 re f
  50 390 0.5 190 re f
  230 390 0.5 190 re f
  400 390 0.5 190 re f
  550 390 0.5 190 re f
  50 580 0.5 0.5 re f
  50 390 0.5 0.5 re f
Q

BT /F1 9 Tf 60 320 Td (Header) Tj 200 0 Td (Value) Tj ET
BT /F1 9 Tf 60 250 Td (Row 1) Tj ET
q 0 0 0 RG 0.5 w
  50 290 200 50 re S
  250 290 200 50 re S
  50 200 200 90 re S
  250 200 200 90 re S
Q

BT /F1 9 Tf 60 130 Td (Alpha) Tj 200 0 Td (Beta) Tj ET
BT /F1 9 Tf 60 75 Td (Gamma) Tj ET
q 0 0 0 RG 0.5 w
  50 150 m 450 150 l S
  50 100 m 450 100 l S
  50 50 m 450 50 l S
  50 50 m 50 150 l S
  250 50 m 250 150 l S
  450 50 m 450 150 l S
Q

q 0 0 0 RG 1.0 w
  50 20 m 60 20 l S
  60 20 m 60 30 l S
  60 30 m 50 30 l S
  50 30 m 50 20 l S
Q
BT /F1 10 Tf 65 21 Td (Default width box) Tj ET
"""
)

# Negative controls (612x792): every cluster mixes programmatic text with non-decorative ink.
_NEGATIVE_CONTROLS_PDF = _build_synthetic_pdf(
    """
% Dark-filled checkbox tick inside a hollow checkbox frame
q 0 0 0 RG 0.5 w 50 710 12 12 re S Q
q 0 0 0 rg 53 713 6 6 re f Q
BT /F1 10 Tf 70 712 Td (Selected option) Tj ET

% Stroked diagonal X inside a hollow checkbox frame
q 0 0 0 RG 0.5 w 50 660 12 12 re S Q
q 0 0 0 RG 0.8 w 51 661 m 61 671 l 51 671 m 61 661 l S Q
BT /F1 10 Tf 70 662 Td (Marked option) Tj ET

% Thin-stroked (1pt) open-path vector glyph "HI" with no long rule
q 0 0 0 RG 1.0 w
  50 580 m 50 604 l S
  66 580 m 66 604 l S
  50 592 m 66 592 l S
  78 580 m 78 604 l S
Q
BT /F1 10 Tf 95 588 Td (Beside thin stroked glyphs) Tj ET

% Tiny box with thick stroke (visually solid tick, not a hollow frame)
q 0 0 0 RG 4.0 w 54 520 4 4 re S Q
BT /F1 10 Tf 70 518 Td (Solid-stroked mark) Tj ET

% Curved vector glyph (Bezier curve)
q 0 0 0 RG 0.8 w 50 450 m 50 475 75 475 75 450 c S Q
BT /F1 10 Tf 90 455 Td (Beside curved glyph) Tj ET

% Bordered table containing a 1x1 raster bitmap
BT /F1 9 Tf 60 350 Td (Label) Tj 180 0 Td (Scan) Tj ET
q 0 0 0 RG 0.5 w 50 310 200 60 re S 250 310 200 60 re S Q
q 12 0 0 12 270 330 cm /Im0 Do Q
""",
    extra_objects=(
        b"6 0 obj\n<< /Type /XObject /Subtype /Image /Width 1 /Height 1 "
        b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 3 >>\n"
        b"stream\n\x00\x00\x00\nendstream\nendobj\n",
    ),
    resources="/XObject << /Im0 6 0 R >>",
)

# Look-alikes (612x792): ink that resembles a border or a blank box, and the reverse.
_LOOK_ALIKES_PDF = _build_synthetic_pdf(
    """
% Thin-stroked "H" standing on a 100pt rule
q 0 0 0 RG 0.8 w
  60 700.5 m 60 712 l S 66 700.5 m 66 712 l S 60 706 m 66 706 l S
  40 700 m 140 700 l S
Q
BT /F1 10 Tf 150 704 Td (Beside a glyph) Tj ET

% Tiling pattern selected after a white fill color
q 1 1 1 rg /Pattern cs /P1 scn 50 600 100 60 re f Q
BT /F1 10 Tf 170 625 Td (Beside a pattern) Tj ET

% L-shape drawn by going back over its first stroke
q 0 0 0 RG 1 w 50 540 m 50 560 l 50 540 l 62 540 l h S Q
BT /F1 10 Tf 80 545 Td (Beside an L) Tj ET

% Comb field: a baseline with short ticks
q 0 0 0 RG 0.5 w
  50 480 m 150 480 l S
  50 480 m 50 488 l S 70 480 m 70 488 l S 90 480 m 90 488 l S
  110 480 m 110 488 l S 130 480 m 130 488 l S 150 480 m 150 488 l S
Q
BT /F1 10 Tf 160 482 Td (Comb field) Tj ET

% Two-row table bordered cell by cell, with a narrow last column open on the right
q 0 0 0 rg
  50 426 100 0.5 re f 150 426 100 0.5 re f 250 426 20 0.5 re f
  50 413 100 0.5 re f 150 413 100 0.5 re f 250 413 20 0.5 re f
  50 400 100 0.5 re f 150 400 100 0.5 re f 250 400 20 0.5 re f
  50 413 0.5 13 re f 150 413 0.5 13 re f 250 413 0.5 13 re f
  50 400 0.5 13 re f 150 400 0.5 13 re f 250 400 0.5 13 re f
Q
BT /F1 9 Tf 55 416 Td (Item) Tj ET

% White panel behind text and a rule
q 1 1 1 rg 40 300 300 60 re f Q
q 0 0 0 RG 0.5 w 50 330 m 330 330 l S Q
BT /F1 10 Tf 50 340 Td (Text on a white panel) Tj ET

% The stems of this H exceed the 36pt rule threshold.
q 0 0 0 RG 0.8 w
  60 220.5 m 60 260 l S 76 220.5 m 76 260 l S 60 240 m 76 240 l S
  40 220 m 140 220 l S
Q
BT /F1 10 Tf 150 224 Td (Beside a tall glyph) Tj ET

% Same stems without the crossbar: comb-field ticks.
q 0 0 0 RG 0.8 w
  60 140.5 m 60 180 l S 76 140.5 m 76 180 l S
  40 140 m 140 140 l S
Q
BT /F1 10 Tf 150 144 Td (Tall comb field) Tj ET
""",
    extra_objects=(
        b"6 0 obj\n<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 "
        b"/BBox [0 0 6 6] /XStep 6 /YStep 6 /Resources << >> /Length 21 >>\n"
        b"stream\n0 0 0 rg 0 0 3 3 re f\nendstream\nendobj\n",
    ),
    resources="/Pattern << /P1 6 0 R >>",
)


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        # Native-query paths, which can see vector shapes.
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        # Spatial-index path, which indexes connected shapes when the backend has them.
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
def test_vector_rule_does_not_force_ocr_of_programmatic_text(
    backend_cls, native_queries, monkeypatch
):
    """A text cluster crossed by a rule keeps its text layer; an empty cluster is OCR'd."""
    doc_backend, page_backend = _load_first_page(backend_cls)
    model = _make_model()
    if not native_queries:
        # No backend lacks `has_content_in` any more; force the fallback path.
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        # Sanity: the fixture really has programmatic text there.
        assert "Programmatic text" in page_backend.get_text_in_rect(RULED_TEXT)

        ruled_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, RULED_TEXT)
        )
        assert ruled_rects == []

        empty_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, EMPTY_REGION)
        )
        assert len(empty_rects) == 1
        assert empty_rects[0].intersection_over_self(EMPTY_REGION) > 0
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
def test_vector_outlined_glyphs_still_force_ocr(
    backend_cls, native_queries, monkeypatch
):
    """Vector-outlined glyphs need OCR even when native text shares their cluster.

    Regression for the content loss reported on #4209: gating on the mere *presence*
    of programmatic text drops a cluster whose text layer only covers part of it, so
    glyphs drawn as filled paths are never recognised.
    """
    doc_backend, page_backend = _load_first_page(backend_cls, GLYPH_FIXTURE)
    model = _make_model()
    if not native_queries:
        # No backend lacks `has_content_in` any more; force the fallback path.
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        # Sanity: the text layer carries "Native" and nothing of the vector "HI".
        assert "Native" in page_backend.get_text_in_rect(MIXED_TEXT_AND_GLYPHS)
        assert page_backend.get_text_in_rect(VECTOR_GLYPHS_ONLY).strip() == ""

        mixed_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, MIXED_TEXT_AND_GLYPHS)
        )
        assert len(mixed_rects) == 1
        assert mixed_rects[0].intersection_over_self(MIXED_TEXT_AND_GLYPHS) > 0

        vector_only_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, VECTOR_GLYPHS_ONLY)
        )
        assert len(vector_only_rects) == 1

        # A shape the text layer does explain stays out of OCR, like a rule does.
        backed_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, TEXT_BACKED_SHAPE)
        )
        assert backed_rects == []
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
@pytest.mark.parametrize(
    "region",
    [STROKED_GLYPHS, RULE_THROUGH_GLYPHS],
    ids=["stroked-letterforms", "rule-through-glyphs"],
)
def test_shape_extent_outranks_the_stroked_segment_report(
    region, backend_cls, native_queries, monkeypatch
):
    """A stroked-segment report alone must not clear a cluster of outlined glyphs.

    Letterforms drawn as stroked axis-aligned segments are reported just as a rule
    is, and a rule crossing a glyph merges with it into a single connected shape
    that overlaps a reported segment. Both still need OCR, so the shape's extent
    has to agree before it counts as a rule.
    """
    doc_backend, page_backend = _load_first_page(backend_cls, EDGE_FIXTURE)
    model = _make_model()
    if not native_queries:
        # No backend lacks `has_content_in` any more; force the fallback path.
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        # Sanity: the cluster really does carry programmatic text as well.
        assert "Native" in page_backend.get_text_in_rect(region)

        rects = model._find_pdf_aware_layout_ocr_rects(_make_page(page_backend, region))
        assert len(rects) == 1
        assert rects[0].intersection_over_self(region) > 0
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
def test_a_rule_drawn_as_a_filled_rectangle_does_not_force_ocr(
    backend_cls, native_queries, monkeypatch
):
    """Plenty of producers draw rules as filled rectangles rather than strokes.

    `get_shape_lines` reports only stroked segments and so never mentions these,
    which is why the shape's extent, not that report, has to decide what a rule is.
    """
    doc_backend, page_backend = _load_first_page(backend_cls, EDGE_FIXTURE)
    model = _make_model()
    if not native_queries:
        # No backend lacks `has_content_in` any more; force the fallback path.
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        # Clipped at the bbox edge by some backends, so match the start of the line.
        assert "Programmatic" in page_backend.get_text_in_rect(FILLED_RULE)
        rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, FILLED_RULE)
        )
        assert rects == []
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
def test_text_behind_a_shape_is_judged_inside_the_cluster(
    backend_cls, native_queries, monkeypatch
):
    """Only the part of a shape inside the cluster can be accounted for by text.

    A connected shape may extend far past the cluster: outlined glyphs fused with a
    page-wide panel, say. Text under the panel elsewhere on the page says nothing
    about the glyphs, so probing the whole shape would wrongly clear the cluster.
    Conversely, a text-bearing panel whose edge just crosses a cluster leaves only
    a sliver inside it, which must not force OCR any more than a rule does.
    """
    doc_backend, page_backend = _load_first_page(backend_cls, MERGED_FILL_FIXTURE)
    model = _make_model()
    if not native_queries:
        # No backend lacks `has_content_in` any more; force the fallback path.
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        # Sanity: the fused shape reaches past the cluster, and the panel's text
        # lies outside it.
        shapes = page_backend.get_connected_shape_bounding_boxes() or []
        fused = [s for s in shapes if model._boxes_touch(s, GLYPHS_FUSED_WITH_PANEL)]
        assert len(fused) == 1 and fused[0].b > GLYPHS_FUSED_WITH_PANEL.b
        assert "Panel text" in page_backend.get_text_in_rect(fused[0])
        assert "Panel text" not in page_backend.get_text_in_rect(
            GLYPHS_FUSED_WITH_PANEL
        )

        fused_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, GLYPHS_FUSED_WITH_PANEL)
        )
        assert len(fused_rects) == 1
        assert fused_rects[0].intersection_over_self(GLYPHS_FUSED_WITH_PANEL) > 0

        edge_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, PANEL_EDGE_IN_CLUSTER)
        )
        assert edge_rects == []
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
def test_a_caption_does_not_account_for_a_figure(
    backend_cls, native_queries, monkeypatch
):
    """Text accounts for a thick shape only when it covers a fair share of it.

    Found on a DocLayNet page: an aeronautical chart drawn entirely as paths, one
    connected shape, with a native caption in its corner. Judged on text presence
    alone the chart was cleared and its vector-drawn labels were never OCR'd. A
    band no thicker than a couple of lines is still explained by any text on it,
    and a sidebar full of text is explained by its coverage.
    """
    doc_backend, page_backend = _load_first_page(backend_cls, FIGURE_FIXTURE)
    model = _make_model()
    if not native_queries:
        # No backend lacks `has_content_in` any more; force the fallback path.
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        # Sanity: every region carries native text, and none carries a bitmap.
        for region in (FIGURE_WITH_CAPTION, SHADED_BAND, SHADED_SIDEBAR):
            assert page_backend.get_text_in_rect(region).strip()

        figure_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, FIGURE_WITH_CAPTION)
        )
        assert len(figure_rects) == 1
        assert figure_rects[0].intersection_over_self(FIGURE_WITH_CAPTION) > 0

        for region in (SHADED_BAND, SHADED_SIDEBAR):
            rects = model._find_pdf_aware_layout_ocr_rects(
                _make_page(page_backend, region)
            )
            assert rects == []
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
@pytest.mark.parametrize(
    ("cluster_bbox", "label"),
    [
        # Stroke-only checkbox square (10x10 re S) in a form cluster.
        (
            BoundingBox(l=40, t=50, r=320, b=95, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.FORM,
        ),
        # 4-stroke hollow checkbox (4 separate m l S edges) in a form cluster.
        (
            BoundingBox(l=40, t=100, r=320, b=125, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.FORM,
        ),
        # White-filled stroked field box (58x13 re B) in a form cluster.
        (
            BoundingBox(l=40, t=130, r=320, b=160, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.FORM,
        ),
        # Word-style bordered table (0.5pt filled border strips + corner dots + empty cells).
        (
            BoundingBox(l=45, t=205, r=555, b=408, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TABLE,
        ),
        # Stroked-cell bordered table (re S per cell) with empty cells.
        (
            BoundingBox(l=45, t=445, r=455, b=598, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TABLE,
        ),
        # Thin stroked-grid bordered table (m l S H/V grid) with empty cells.
        (
            BoundingBox(l=45, t=635, r=455, b=748, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TABLE,
        ),
        # 4-stroke hollow checkbox at PDF default 1.0pt stroke width.
        (
            BoundingBox(l=40, t=755, r=220, b=780, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.FORM,
        ),
    ],
    ids=[
        "hollow-checkbox-re",
        "hollow-checkbox-4-strokes",
        "white-filled-field-box",
        "word-filled-border-table",
        "stroked-cell-table",
        "stroked-grid-table",
        "hollow-checkbox-4-strokes-1pt",
    ],
)
def test_hollow_frames_and_bordered_tables_do_not_force_ocr(
    cluster_bbox, label, backend_cls, native_queries, monkeypatch
):
    """Empty hollow boxes and bordered tables must not send text-bearing clusters to OCR.

    Regression for issue #4489: hollow checkboxes/field boxes inside forms and
    bordered tables with empty cells or connected hairline borders previously
    triggered full-cluster OCR on native text-layer PDFs.
    """
    doc_backend, page_backend = _load_pdf_bytes(backend_cls, _DECORATIVE_FRAMES_PDF)
    model = _make_model()
    if not native_queries:
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        assert page_backend.get_text_in_rect(cluster_bbox).strip()
        rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, cluster_bbox, label=label)
        )
        assert rects == []
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
@pytest.mark.parametrize(
    ("cluster_bbox", "label"),
    [
        # Dark-filled checkbox tick inside a hollow frame.
        (
            BoundingBox(l=40, t=60, r=260, b=90, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.FORM,
        ),
        # Diagonal X mark inside a hollow checkbox frame.
        (
            BoundingBox(l=40, t=110, r=260, b=140, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.FORM,
        ),
        # Thin-stroked (1pt) open-path vector glyph "HI" with no long rule.
        (
            BoundingBox(l=40, t=180, r=260, b=220, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TEXT,
        ),
        # Small box with thick stroke (solid-looking tick, not a hollow frame).
        (
            BoundingBox(l=40, t=255, r=260, b=285, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.FORM,
        ),
        # Curved vector glyph (Bezier curve).
        (
            BoundingBox(l=40, t=310, r=260, b=350, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TEXT,
        ),
        # Bordered table containing a raster bitmap.
        (
            BoundingBox(l=45, t=415, r=455, b=490, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TABLE,
        ),
    ],
    ids=[
        "dark-filled-tick",
        "diagonal-x-in-checkbox",
        "thin-stroked-glyphs",
        "thick-stroked-mark",
        "curved-vector-glyph",
        "bitmap-in-bordered-table",
    ],
)
def test_marks_glyphs_curves_and_bitmaps_still_force_ocr(
    cluster_bbox, label, backend_cls, native_queries, monkeypatch
):
    """Non-decorative ink (ticks, X marks, vector glyphs, curves, bitmaps) still triggers OCR."""
    doc_backend, page_backend = _load_pdf_bytes(backend_cls, _NEGATIVE_CONTROLS_PDF)
    model = _make_model()
    if not native_queries:
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        assert page_backend.get_text_in_rect(cluster_bbox).strip()
        rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, cluster_bbox, label=label)
        )
        assert len(rects) == 1
        assert rects[0].intersection_over_self(cluster_bbox) > 0
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("points", "closed", "expected"),
    [
        ([(0, 0), (0, 10), (10, 10), (10, 0)], True, True),
        ([(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)], False, True),
        ([(0, 0), (0, 10), (0, 0), (10, 0)], True, False),
        ([(0, 0), (0, 10), (0, 0), (10, 0), (0, 0)], False, False),
    ],
    ids=["rect-closed", "rect-returning", "l-closed", "l-returning"],
)
def test_path_that_doubles_back_is_not_a_rectangle(points, closed, expected):
    assert classify_subpath_points(points, closed=closed, has_curve=False) == (
        expected,
        False,
    )


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
@pytest.mark.parametrize(
    ("top", "bottom", "needs_ocr"),
    [
        (75, 96, True),
        (128, 196, True),
        (228, 256, True),
        (300, 316, False),
        (362, 396, False),
        (428, 496, False),
        (527, 576, True),
        (607, 656, False),
    ],
    ids=[
        "glyph-on-rule",
        "pattern-after-white-fill",
        "l-shape",
        "comb-field",
        "cell-by-cell-table",
        "white-panel",
        "tall-glyph-on-rule",
        "tall-comb-field",
    ],
)
def test_look_alikes_are_told_apart(
    top, bottom, needs_ocr, backend_cls, native_queries, monkeypatch
):
    """Ink that resembles a border or a blank box is OCR'd; short borders are not."""
    doc_backend, page_backend = _load_pdf_bytes(backend_cls, _LOOK_ALIKES_PDF)
    if not native_queries:
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)
    cluster_bbox = BoundingBox(
        l=35, t=top, r=345, b=bottom, coord_origin=CoordOrigin.TOPLEFT
    )

    try:
        assert page_backend.get_text_in_rect(cluster_bbox).strip()
        rects = _make_model()._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, cluster_bbox)
        )
        assert len(rects) == int(needs_ocr)
    finally:
        doc_backend.unload()


def test_real_word_table_borders_filter_to_empty():
    """The real table fixture consists solely of thin filled border strips and corner dots."""
    fixture = Path("./tests/data/pdf/fixtures/table_example_page_13.pdf")
    model = _make_model()
    for backend_cls in (ThreadedDoclingParseDocumentBackend, PyPdfiumDocumentBackend):
        doc_backend, page_backend = _load_first_page(backend_cls, fixture)
        try:
            primitives = page_backend.get_shape_primitives()
            assert primitives is not None and len(primitives) > 0
            assert model._filter_ocr_relevant_shapes(primitives) == []
        finally:
            doc_backend.unload()


def test_shape_primitives_fallback_preserves_ocr_when_unavailable(monkeypatch):
    """If a backend returns `None` for shape primitives, OCR selection falls back safely."""
    doc_backend, page_backend = _load_pdf_bytes(
        ThreadedDoclingParseDocumentBackend, _DECORATIVE_FRAMES_PDF
    )
    model = _make_model()
    monkeypatch.setattr(page_backend, "get_shape_primitives", lambda: None)
    cluster_bbox = BoundingBox(
        l=40, t=50, r=320, b=95, coord_origin=CoordOrigin.TOPLEFT
    )
    try:
        rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, cluster_bbox, label=DocItemLabel.FORM)
        )
        assert len(rects) == 1
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
def test_cluster_order_does_not_change_ocr_rects(
    backend_cls, native_queries, monkeypatch
):
    """Loading refined shapes for one cluster must not change another cluster's result."""
    pdf = _build_synthetic_pdf(
        """
q 0 0 0 RG 0.5 w 50 700 10 10 re S Q
BT /F1 10 Tf 65 701 Td (Hollow checkbox) Tj ET

q 0 0 0 rg 50 500 20 20 re f Q
q 0 0 0 RG 0.5 w 70 505 m 470 505 l S Q
BT /F1 10 Tf 100 510 Td (Text beside square on rule) Tj ET
"""
    )
    cluster_a = Cluster(
        id=0,
        label=DocItemLabel.FORM,
        bbox=BoundingBox(l=40, t=72, r=250, b=102, coord_origin=CoordOrigin.TOPLEFT),
    )
    cluster_b = Cluster(
        id=1,
        label=DocItemLabel.TEXT,
        bbox=BoundingBox(l=40, t=262, r=480, b=302, coord_origin=CoordOrigin.TOPLEFT),
    )
    model = _make_model()
    doc_backend, page_backend = _load_pdf_bytes(backend_cls, pdf)
    if not native_queries:
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)

    try:
        results = []
        for clusters in ([cluster_a, cluster_b], [cluster_b, cluster_a]):
            page = Page(page_no=0)
            page._backend = page_backend
            page.size = page_backend.get_size()
            page.predictions.layout = LayoutPrediction(clusters=clusters)
            results.append(model._find_pdf_aware_layout_ocr_rects(page))
        assert results[0] == []
        assert results[1] == []
    finally:
        doc_backend.unload()


def test_docling_parse_shape_limit_short_circuits_before_export(monkeypatch):
    """docling-parse must check shape/point caps before materializing render JSON."""
    pdf = _build_synthetic_pdf(
        "q 0 0 0 RG 0.5 w 10 10 5 5 re S 20 10 5 5 re S 30 10 5 5 re S Q"
    )
    doc_backend, page_backend = _load_pdf_bytes(
        ThreadedDoclingParseDocumentBackend, pdf
    )
    try:
        real_decoder = page_backend._result._require_page_decoder()

        class _GuardDecoder:
            def __init__(self, shapes):
                self._shapes = shapes

            def get_page_shapes(self):
                return self._shapes

            def export_render_instructions_json(self):
                pytest.fail("export_render_instructions_json must not be called")

        monkeypatch.setattr(docling_parse_backend_mod, "MAX_SHAPE_PRIMITIVES", 2)
        monkeypatch.setattr(
            page_backend._result,
            "_require_page_decoder",
            lambda: _GuardDecoder(real_decoder.get_page_shapes()),
        )
        assert page_backend.get_shape_primitives() is None

        monkeypatch.setattr(
            docling_parse_backend_mod, "MAX_SHAPE_PRIMITIVES", MAX_SHAPE_PRIMITIVES
        )
        monkeypatch.setattr(docling_parse_backend_mod, "MAX_SHAPE_VERTICES", 1)
        monkeypatch.setattr(
            page_backend._result,
            "_require_page_decoder",
            lambda: _GuardDecoder([[0] * (3 * 1 + 1)]),
        )
        assert page_backend.get_shape_primitives() is None
    finally:
        doc_backend.unload()


def test_pypdfium2_shape_limit_short_circuits_before_inspecting_paths(monkeypatch):
    """PDFium must short-circuit excess paths without rejecting text-heavy pages."""
    paths_pdf = _build_synthetic_pdf(
        "q 0 0 0 RG 0.5 w 10 10 5 5 re S 20 10 5 5 re S 30 10 5 5 re S Q"
    )
    text_and_path_pdf = _build_synthetic_pdf(
        "BT /F1 10 Tf 10 10 Td (A) Tj 20 0 Td (B) Tj 20 0 Td (C) Tj ET\n"
        "q 0 0 0 RG 0.5 w 10 30 5 5 re S Q"
    )
    monkeypatch.setattr(pypdfium2_backend_mod, "MAX_SHAPE_PRIMITIVES", 2)

    doc_backend, page_backend = _load_pdf_bytes(PyPdfiumDocumentBackend, paths_pdf)
    try:
        with monkeypatch.context() as ctx:
            ctx.setattr(
                pypdfium2_backend_mod.pdfium_c,
                "FPDFPath_GetDrawMode",
                lambda *args: pytest.fail("FPDFPath_GetDrawMode must not be called"),
            )
            assert page_backend.get_shape_primitives() is None
    finally:
        doc_backend.unload()

    doc_backend, page_backend = _load_pdf_bytes(
        PyPdfiumDocumentBackend, text_and_path_pdf
    )
    try:
        assert (
            pypdfium2_backend_mod.pdfium_c.FPDFPage_CountObjects(
                page_backend._require_page().raw
            )
            > 2
        )
        primitives = page_backend.get_shape_primitives()
        assert primitives is not None and len(primitives) == 1
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "native_queries"),
    [
        (ThreadedDoclingParseDocumentBackend, True),
        (PyPdfiumDocumentBackend, True),
        (ThreadedDoclingParseDocumentBackend, False),
    ],
    ids=["threaded", "pypdfium2", "threaded-spatial-index"],
)
@pytest.mark.parametrize(
    ("content", "cluster_bbox", "label", "needs_ocr"),
    [
        # Open-bottom table with 150pt vertical dividers and a 150pt partial rule.
        (
            """
q 0 0 0 RG 0.5 w
  50 700 m 450 700 l S
  50 700 m 50 550 l S
  200 700 m 200 550 l S
  350 700 m 350 550 l S
  450 700 m 450 550 l S
  50 650 m 200 650 l S
Q
BT /F1 9 Tf 60 670 Td (Header A) Tj 150 0 Td (Header B) Tj ET
BT /F1 9 Tf 60 620 Td (Row 1) Tj ET
""",
            BoundingBox(l=45, t=85, r=455, b=250, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TABLE,
            False,
        ),
        # Standalone 40pt thin-stroked "H" with no longer rule attached.
        (
            """
q 0 0 0 RG 1.0 w
  60 700 m 60 740 l S
  76 700 m 76 740 l S
  60 720 m 76 720 l S
Q
BT /F1 10 Tf 95 715 Td (Beside standalone tall H) Tj ET
""",
            BoundingBox(l=45, t=45, r=280, b=100, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TEXT,
            True,
        ),
        # Cell-by-cell narrow table whose individual strips are all < 36pt.
        (
            "q 0 0 0 rg\n"
            + "\n".join(
                f"{50 + i * 30} {r} 30 0.5 re f"
                for r in (600, 586, 572, 558, 544)
                for i in range(12)
            )
            + "\n"
            + "\n".join(
                f"{50 + i * 30} {r} 0.5 14 re f"
                for r in (600, 586, 572, 558)
                for i in range(13)
            )
            + "\nQ\nBT /F1 9 Tf 55 589 Td (10) Tj 30 0 Td (20) Tj ET",
            BoundingBox(l=45, t=185, r=415, b=255, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TABLE,
            False,
        ),
        # 2-column 1-row borderless-side table (300pt rules, 30pt divider).
        (
            """
q 0 0 0 RG 0.5 w
  50 700 m 350 700 l S
  50 670 m 350 670 l S
  200 670 m 200 700 l S
Q
BT /F1 9 Tf 60 682 Td (Left col) Tj 160 0 Td (Right col) Tj ET
""",
            BoundingBox(l=45, t=85, r=355, b=130, coord_origin=CoordOrigin.TOPLEFT),
            DocItemLabel.TABLE,
            False,
        ),
    ],
    ids=[
        "open-bottom-partial-rule",
        "standalone-tall-h",
        "narrow-cell-by-cell-table",
        "two-col-borderless-sides",
    ],
)
def test_rule_and_glyph_edge_cases(
    content, cluster_bbox, label, needs_ocr, backend_cls, native_queries, monkeypatch
):
    """Open tables, narrow cell-by-cell tables, and standalone tall glyphs classify accurately."""
    doc_backend, page_backend = _load_pdf_bytes(
        backend_cls, _build_synthetic_pdf(content)
    )
    if not native_queries:
        monkeypatch.setattr(page_backend, "has_content_in", lambda **kwargs: None)
    try:
        assert page_backend.get_text_in_rect(cluster_bbox).strip()
        rects = _make_model()._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, cluster_bbox, label=label)
        )
        assert len(rects) == int(needs_ocr)
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("paint_cmd", "extra_objects", "resources", "expect_pattern_ocr"),
    [
        (
            "q 1 1 1 rg /Pattern cs /P1 scn 50 500 400 120 re f Q",
            (
                b"6 0 obj\n<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 "
                b"/BBox [0 0 6 6] /XStep 6 /YStep 6 /Resources << >> /Length 21 >>\n"
                b"stream\n0 0 0 rg 0 0 6 3 re f\nendstream\nendobj\n",
            ),
            "/Pattern << /P1 6 0 R >>",
            True,
        ),
        (
            "q 50 500 400 120 re W n /Sh1 sh Q",
            (
                b"6 0 obj\n<< /ShadingType 2 /ColorSpace /DeviceRGB "
                b"/Coords [50 500 450 500] /Function 7 0 R /Extend [true true] >>\nendobj\n",
                b"7 0 obj\n<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [1 1 1] /N 1 >>\nendobj\n",
            ),
            "/Shading << /Sh1 6 0 R >>",
            False,
        ),
    ],
    ids=["pattern-banner", "shading-banner"],
)
def test_white_page_background_not_recolored_by_inner_pattern_or_shading(
    paint_cmd, extra_objects, resources, expect_pattern_ocr
):
    """A full-page white rect must stay white when a pattern or shading sits inside it."""
    pdf = _build_synthetic_pdf(
        f"""
q 1 1 1 rg 0 0 612 792 re f Q
{paint_cmd}
BT /F1 10 Tf 60 550 Td (Banner text) Tj ET
q 0 0 0 RG 0.5 w
  50 200 200 50 re S
  250 200 200 50 re S
Q
BT /F1 9 Tf 60 220 Td (Table cell) Tj ET
""",
        extra_objects=extra_objects,
        resources=resources,
    )
    banner_box = BoundingBox(
        l=45, t=165, r=455, b=298, coord_origin=CoordOrigin.TOPLEFT
    )
    table_box = BoundingBox(l=45, t=535, r=455, b=600, coord_origin=CoordOrigin.TOPLEFT)
    doc_backend, page_backend = _load_pdf_bytes(
        ThreadedDoclingParseDocumentBackend, pdf
    )
    try:
        model = _make_model()
        assert (
            model._find_pdf_aware_layout_ocr_rects(
                _make_page(page_backend, table_box, label=DocItemLabel.TABLE)
            )
            == []
        )
        banner_rects = model._find_pdf_aware_layout_ocr_rects(
            _make_page(page_backend, banner_box)
        )
        assert len(banner_rects) == int(expect_pattern_ocr)
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    "content",
    [
        "q 1 1 1 rg\n" + "0 0 612 792 re f\n" * 10 + "Q",
        "q 1 1 1 rg 0 0 612 792 re f 0 0 0 rg\n" + "0 0 612 792 re f\n" * 17 + "Q",
    ],
    ids=["excess-white-rects", "white-plus-excess-dark-rects"],
)
def test_recolor_pattern_fills_bounds_pixel_work(content, monkeypatch):
    """Overlapping page-sized rects must fall back to None before reading page pixels."""
    doc_backend, page_backend = _load_pdf_bytes(
        ThreadedDoclingParseDocumentBackend, _build_synthetic_pdf(content)
    )
    try:
        monkeypatch.setattr(
            page_backend,
            "get_page_image",
            lambda **kwargs: pytest.fail("get_page_image must not be called"),
        )
        assert page_backend.get_shape_primitives() is None
    finally:
        doc_backend.unload()


@pytest.mark.parametrize(
    ("backend_cls", "module"),
    [
        (ThreadedDoclingParseDocumentBackend, docling_parse_backend_mod),
        (PyPdfiumDocumentBackend, pypdfium2_backend_mod),
    ],
    ids=["threaded", "pypdfium2"],
)
@pytest.mark.parametrize("limit_name", ["MAX_SHAPE_PRIMITIVES", "MAX_SHAPE_VERTICES"])
def test_shape_limits_return_none_on_fixture_pdf(
    backend_cls, module, limit_name, monkeypatch
):
    """Lowering primitive or vertex caps returns None on a real fixture PDF."""
    fixture = Path("./tests/data/pdf/fixtures/table_example_page_13.pdf")
    doc_backend, page_backend = _load_first_page(backend_cls, fixture)
    try:
        primitives = page_backend.get_shape_primitives()
        assert primitives is not None and len(primitives) > 0
        monkeypatch.setattr(module, limit_name, 1)
        assert page_backend.get_shape_primitives() is None
    finally:
        doc_backend.unload()


@pytest.mark.parametrize("tolerance", [0.0, 0.5])
@pytest.mark.parametrize("seed", range(10))
def test_connected_components_match_pairwise_overlaps(seed, tolerance):
    rng = np.random.default_rng(seed)
    corners = rng.integers(0, 60, (40, 2)).astype(float)
    sizes = rng.integers(0, 12, (40, 2))
    boxes = [
        BoundingBox(l=x, t=y, r=x + w, b=y + h, coord_origin=CoordOrigin.TOPLEFT)
        for (x, y), (w, h) in zip(corners.tolist(), sizes.tolist())
    ]

    groups = [{i} for i in range(len(boxes))]
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes[:i]):
            if (
                max(a.l, b.l) <= min(a.r, b.r) + tolerance
                and max(a.t, b.t) <= min(a.b, b.b) + tolerance
                and groups[i] is not groups[j]
            ):
                groups[i] |= groups[j]
                for k in groups[j]:
                    groups[k] = groups[i]
    expected = sorted({tuple(sorted(group)) for group in groups})

    components = BaseOcrModel._connected_components(boxes, tolerance=tolerance)
    assert [tuple(members) for _, members in components] == expected
    for bbox, members in components:
        assert bbox == BoundingBox.enclosing_bbox([boxes[i] for i in members])


def test_overlapping_shapes_are_not_compared_pair_by_pair():
    """A pile of page-sized shapes must not cost one comparison per pair.

    The limit is loose on purpose: this takes well under a second, against minutes when
    the work grows with the number of overlapping pairs.
    """
    page_box = BoundingBox(l=0, t=0, r=612, b=792, coord_origin=CoordOrigin.TOPLEFT)
    shape = PdfShapePrimitive(
        bbox=page_box,
        is_closed_axis_rect=True,
        is_axis_line=False,
        filled=True,
        stroked=False,
    )
    started = time.process_time()
    assert BaseOcrModel._filter_ocr_relevant_shapes([shape] * 25_000) == [page_box]
    assert time.process_time() - started < 30
