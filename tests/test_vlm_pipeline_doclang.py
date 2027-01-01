# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""DocLang responses in VlmPipeline are mapped from the DocLang grid to the page."""

from pathlib import PurePath
from types import SimpleNamespace

import pytest
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.transforms.serializer.doclang import (
    DocLangDocSerializer,
    DocLangParams,
)
from docling_core.types.doc import CoordOrigin, PictureItem, Size, TextItem
from PIL import Image as PILImage

from docling.datamodel.base_models import Page, PagePredictions, VlmPrediction
from docling.datamodel.pipeline_options_vlm_model import (
    InferenceFramework,
    InlineVlmOptions,
    ResponseFormat,
)
from docling.pipeline.vlm_pipeline import VlmPipeline

_PAGE = Size(width=612, height=792)

# A picture over the bottom-right quarter and a text line at the top-left.
_DOCLANG = (
    '<doclang version="0.7">'
    "<picture>"
    '<location value="256"/><location value="256"/>'
    '<location value="512"/><location value="512"/>'
    "</picture>"
    "<text>"
    '<location value="0"/><location value="0"/>'
    '<location value="128"/><location value="64"/>'
    "Hello</text>"
    "</doclang>"
)


def _pipeline(images_scale: float) -> VlmPipeline:
    pipeline = VlmPipeline.__new__(VlmPipeline)
    pipeline.pipeline_options = SimpleNamespace(
        generate_page_images=False,
        generate_picture_images=True,
        images_scale=images_scale,
        vlm_options=InlineVlmOptions(
            prompt="",
            repo_id="test",
            response_format=ResponseFormat.DOCLANG,
            inference_framework=InferenceFramework.TRANSFORMERS,
            scale=images_scale,
        ),
    )
    pipeline.force_backend_text = False
    return pipeline


def _page(images_scale: float) -> Page:
    page = Page(
        page_no=1,
        size=_PAGE,
        predictions=PagePredictions(vlm_response=VlmPrediction(text=_DOCLANG)),
    )
    image = PILImage.new(
        "RGB",
        (round(_PAGE.width * images_scale), round(_PAGE.height * images_scale)),
        "white",
    )
    page._image_cache = {images_scale: image}
    page._default_image_scale = images_scale
    return page


@pytest.mark.parametrize("images_scale", [1.0, 2.0])
def test_doclang_locations_are_scaled_to_the_page(images_scale: float) -> None:
    pipeline = _pipeline(images_scale)
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")), errors=[]
    )
    page = _page(images_scale)
    assert page.image is not None
    page.image.paste(
        "red",
        (
            round(306 * images_scale),
            round(396 * images_scale),
            page.image.width,
            page.image.height,
        ),
    )

    doc = pipeline._finalize_page_document(conv_res, page)

    assert not conv_res.errors
    assert doc.pages[1].size == _PAGE

    picture = doc.pictures[0]
    assert isinstance(picture, PictureItem)
    bbox = picture.prov[0].bbox
    assert bbox.coord_origin == CoordOrigin.TOPLEFT
    assert (bbox.l, bbox.t, bbox.r, bbox.b) == pytest.approx((306, 396, 612, 792))

    # The crop is the bottom-right quarter of the page image.
    assert picture.image is not None
    assert picture.image.size == Size(
        width=306 * images_scale, height=396 * images_scale
    )
    crop = picture.image.pil_image
    assert crop is not None
    assert crop.getcolors() == [(crop.width * crop.height, (255, 0, 0))]

    text = next(item for item in doc.texts if isinstance(item, TextItem))
    bbox = text.prov[0].bbox
    assert (bbox.l, bbox.t, bbox.r, bbox.b) == pytest.approx((0, 0, 153, 99))


def test_doclang_unescaped_latex_alignment_is_preserved() -> None:
    page = _page(1.0)
    assert page.predictions.vlm_response is not None
    page.predictions.vlm_response.text = (
        r"<doclang><text><formula>\begin{cases}x&y\end{cases}</formula>"
        "</text></doclang>"
    )
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")), errors=[]
    )

    doc = _pipeline(1.0)._finalize_page_document(conv_res, page)

    assert not conv_res.errors
    assert doc.export_to_markdown() == r"$\begin{cases}x&y\end{cases}$"


def test_doclang_unclosed_formula_cdata_keeps_the_next_list_item() -> None:
    page = _page(1.0)
    assert page.predictions.vlm_response is not None
    page.predictions.vlm_response.text = (
        "<doclang><list><ldiv><marker>•</marker></ldiv>"
        "First <formula><![CDATA[x=1</formula><ldiv><marker>•</marker></ldiv>"
        '<location value="10"/><location value="20"/><location value="120"/><location value="40"/>'
        "Second <formula><![CDATA[y=2]]></formula></list></doclang>"
    )
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")), errors=[]
    )
    doc = _pipeline(1.0)._finalize_page_document(conv_res, page)
    assert not conv_res.errors
    assert doc.export_to_markdown() == "- First $x=1$\n- Second $y=2$"


def test_doclang_literal_markup_in_cdata_is_unchanged() -> None:
    page = _page(1.0)
    assert page.predictions.vlm_response is not None
    page.predictions.vlm_response.text = "<doclang><text><![CDATA[Example </formula><ldiv> and <formula><![CDATA[x]]></text></doclang>"
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")), errors=[]
    )
    doc = _pipeline(1.0)._finalize_page_document(conv_res, page)
    assert not conv_res.errors
    assert doc.texts[0].text == "Example </formula><ldiv> and <formula><![CDATA[x"


@pytest.mark.parametrize(
    "body",
    [
        "x=1",
        "x=1]]></formula>",
        "x=1</formula><ldiv><marker>1</marker></ldiv><formula><![CDATA[y]]></formula>",
        'x=1</formula><ldiv><marker>1</marker></ldiv><location value="1"/>'
        '<location value="2"/><location value="3"/><formula><![CDATA[y]]></formula>',
    ],
)
def test_formula_cdata_requires_a_complete_list_boundary(body: str) -> None:
    fragment = f"<doclang><formula><![CDATA[{body}</doclang>"

    assert VlmPipeline._close_doclang_formula_cdata(fragment) == fragment


@pytest.mark.parametrize("suffix", ["<text>", "<text></list>", ""])
def test_caption_repair_rejects_unbalanced_outer_tags(suffix: str) -> None:
    fragment = f"<doclang><picture><caption>Chart</picture>{suffix}"

    assert VlmPipeline._close_doclang_picture_captions(fragment) == fragment


@pytest.mark.parametrize("opener", ["<![CDATA[", "<!--", "<?"])
def test_doclang_unclosed_markup_hides_nested_tags(opener: str) -> None:
    fragment = (
        "<doclang>" + opener * 512 + "<picture><caption>sample</picture></doclang>"
    )

    assert VlmPipeline._close_doclang_picture_captions(fragment) == fragment


def test_doclang_missing_picture_caption_closes_are_repaired() -> None:
    page = _page(1.0)
    assert page.predictions.vlm_response is not None
    locations = (
        '<location value="0"/><location value="0"/>'
        '<location value="256"/><location value="256"/>'
    )
    page.predictions.vlm_response.text = (
        f"<doclang><picture>{locations}<caption>First <formula>x</formula></picture>"
        f"<picture>{locations}<caption>Second <formula>y</formula></picture>"
        f"<picture>{locations}<caption>Third</caption></picture>"
        "<text>Following text</text></doclang>"
    )
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")), errors=[]
    )

    doc = _pipeline(1.0)._finalize_page_document(conv_res, page)
    markdown = doc.export_to_markdown()

    assert not conv_res.errors
    assert len(doc.pictures) == 3
    assert all(len(picture.captions) == 1 for picture in doc.pictures)
    assert markdown.index("First $x$") < markdown.index("Second $y$")
    assert markdown.index("Second $y$") < markdown.index("Third")
    assert markdown.endswith("Following text")


def test_doclang_unrelated_malformed_tags_are_reported() -> None:
    page = _page(1.0)
    assert page.predictions.vlm_response is not None
    page.predictions.vlm_response.text = "<doclang><text>Broken</picture></doclang>"
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")), errors=[]
    )

    doc = _pipeline(1.0)._finalize_page_document(conv_res, page)

    assert not doc.texts
    assert len(conv_res.errors) == 1
    assert "mismatched tag" in conv_res.errors[0].error_message


@pytest.mark.parametrize("grid", [None, Size(width=1024, height=2048)])
@pytest.mark.parametrize("rich_cell", [False, True])
@pytest.mark.parametrize("table_location", [False, True])
def test_doclang_table_cells_keep_their_page_locations(
    grid: Size | None, rich_cell: bool, table_location: bool
) -> None:
    resolution = (
        f'<default_resolution width="{int(grid.width)}" height="{int(grid.height)}"/>'
        if grid is not None
        else ""
    )
    width, height = (512, 512) if grid is None else grid.as_tuple()
    locations = "".join(
        f'<location value="{int(value)}"/>'
        for value in (width / 4, height / 4, width * 3 / 4, height * 3 / 4)
    )
    cell = f"<text>{locations}Cell</text>" if rich_cell else "Cell"
    table_head = locations if table_location else ""
    page = _page(1.0)
    assert page.predictions.vlm_response is not None
    page.predictions.vlm_response.text = (
        f'<doclang version="0.7">{resolution}'
        f"<table>{table_head}<fcel/>{locations}{cell}<ecel/><nl/></table></doclang>"
    )
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")), errors=[]
    )

    doc = _pipeline(1.0)._finalize_page_document(conv_res, page)

    assert not conv_res.errors
    assert doc.pages[1].size == _PAGE
    table = doc.tables[0]
    bbox = table.data.table_cells[0].bbox
    assert bbox is not None
    assert bbox.as_tuple() == pytest.approx((153, 198, 459, 594))
    assert table.data.table_cells[1].bbox is None
    if rich_cell:
        assert doc.texts[0].prov[0].bbox == bbox

    if table_location:
        assert table.prov[0].bbox == bbox
        exported = (
            DocLangDocSerializer(
                doc=doc, params=DocLangParams(add_table_cell_location=True)
            )
            .serialize()
            .text
        )
        reloaded = DocLangDocDeserializer().deserialize_str(exported)
        table = reloaded.tables[0]
        assert table.prov[0].bbox.as_tuple() == pytest.approx((128, 128, 384, 384))
        assert table.data.table_cells[0].bbox == table.prov[0].bbox
