# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Source-authored JATS figure descriptions stay separate from captions."""

import builtins
import io
import socket
from pathlib import Path

import pytest
from docling_core.types.doc import DescriptionMetaField, DoclingDocument, PictureItem
from PIL import Image

from docling.backend.utils.image_resource_loader import ImageResourceLoader
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.backend_options import JatsBackendOptions
from docling.datamodel.pipeline_options import PictureDescriptionBaseOptions
from docling.models.picture_description_base_model import PictureDescriptionBaseModel

from .test_backend_jats import convert_jats_body, get_pictures


def _description(picture: PictureItem) -> DescriptionMetaField:
    assert picture.meta is not None
    assert picture.meta.description is not None
    return picture.meta.description


def test_jats_figure_alt_text_association_and_exports(tmp_path):
    doc = convert_jats_body(
        """
        <sec><title>Results</title>
          <fig id="f1"><label>Figure 1</label>
            <caption><p>Study flow.</p></caption>
            <alt-text>  Eight records\n excluded after review. </alt-text>
            <graphic xlink:href="flow.png"/>
          </fig>
          <fig id="f2"><label>Figure 2</label>
            <caption><p>Outcome chart.</p></caption>
            <alt-text>Risk decreased in the treatment group.</alt-text>
            <graphic xlink:href="https://example.invalid/chart.png"/>
          </fig>
          <p>Following paragraph.</p>
        </sec>
        """
    )
    pictures = get_pictures(doc)
    assert len(pictures) == 2
    expected = [
        "Eight records excluded after review.",
        "Risk decreased in the treatment group.",
    ]
    assert all(picture.meta is not None for picture in pictures)
    assert [_description(picture).text for picture in pictures] == expected
    assert all(_description(picture).created_by is None for picture in pictures)
    assert all(picture.image is None for picture in pictures)
    captions = ["Figure 1 Study flow.", "Figure 2 Outcome chart."]
    assert [picture.caption_text(doc) for picture in pictures] == captions
    heading = next(item for item in doc.texts if item.text == "Results")
    following = next(item for item in doc.texts if item.text == "Following paragraph.")
    # The structure is flat: the pictures and the paragraph follow the heading
    # in the body (see AGENTS.md).
    assert [picture.parent for picture in pictures] == [doc.body.get_ref()] * 2
    assert following.parent == doc.body.get_ref()
    body = [ref.cref for ref in doc.body.children]
    assert body.index(heading.self_ref) < body.index(pictures[0].self_ref)
    assert body.index(pictures[1].self_ref) < body.index(following.self_ref)

    json_path = tmp_path / "figures.json"
    doc.save_as_json(json_path)
    reloaded = DoclingDocument.load_from_json(json_path)
    assert [
        _description(picture).text for picture in get_pictures(reloaded)
    ] == expected
    assert [
        picture.caption_text(reloaded) for picture in get_pictures(reloaded)
    ] == captions

    markdown = reloaded.export_to_markdown()
    for description in expected:
        assert markdown.count(description) == 1
    assert markdown.index(expected[0]) < markdown.index(expected[1])
    allowed = reloaded.export_to_markdown(allowed_meta_names={"description"})
    suppressed = reloaded.export_to_markdown(allowed_meta_names=set())
    for description in expected:
        assert description in allowed
        assert description not in suppressed
    filtered = reloaded.export_to_markdown(blocked_meta_names={"description"})
    for description in expected:
        assert description not in filtered
    for caption in captions:
        assert caption in filtered
    assert "Following paragraph." in filtered


@pytest.mark.parametrize("figure_alt", ["", "<alt-text> \n </alt-text>"])
def test_jats_single_graphic_alt_text_fallback(figure_alt):
    doc = convert_jats_body(
        f'<fig>{figure_alt}<graphic xlink:href="chart.png">'
        "<alt-text>  A steady\n decline. </alt-text></graphic></fig>"
    )
    (picture,) = get_pictures(doc)
    assert picture.meta is not None
    assert _description(picture).text == "A steady decline."
    assert picture.image is None


@pytest.mark.parametrize(
    "graphics",
    [
        "<graphic><alt-text>Graphic text.</alt-text></graphic>",
        "<graphic><alt-text>First rendition.</alt-text></graphic><graphic/>",
    ],
)
def test_jats_figure_alt_text_precedes_graphic_text(graphics):
    doc = convert_jats_body(f"<fig><alt-text>Figure text.</alt-text>{graphics}</fig>")
    (picture,) = get_pictures(doc)
    assert _description(picture).text == "Figure text."


@pytest.mark.parametrize(
    "content",
    [
        "",
        "<alt-text/>",
        "<alt-text> \t\n </alt-text>",
        "<graphic><alt-text> \n </alt-text></graphic>",
        "<long-desc>Not short alternative text.</long-desc>",
        "<caption><p>Caption only.</p><alt-text>Nested text.</alt-text></caption>",
        "<graphic><alt-text>First panel.</alt-text></graphic><graphic/>",
        "<graphic><alt-text>Direct panel.</alt-text></graphic>"
        "<alternatives><graphic/></alternatives>",
        "<alternatives><graphic><alt-text>Alternative.</alt-text></graphic></alternatives>",
        '<alt-text xml:lang="en">English.</alt-text><alt-text xml:lang="fr">French.</alt-text>'
        "<graphic><alt-text>Do not choose this instead.</alt-text></graphic>",
        '<graphic><alt-text xml:lang="en">English.</alt-text>'
        '<alt-text xml:lang="fr">French.</alt-text></graphic>',
    ],
)
def test_jats_figure_does_not_invent_or_choose_a_description(content):
    doc = convert_jats_body(f"<fig>{content}</fig>")
    (picture,) = get_pictures(doc)
    assert picture.meta is None
    assert picture.image is None


def test_jats_image_table_does_not_gain_figure_description():
    doc = convert_jats_body(
        "<table-wrap><label>Table 1</label><alt-text>Table text.</alt-text>"
        "<graphic><alt-text>Graphic text.</alt-text></graphic></table-wrap>"
    )
    (picture,) = get_pictures(doc)
    assert picture.caption_text(doc) == "Table 1"
    assert picture.meta is None


@pytest.mark.parametrize("href", ["figure.png", "https://example.invalid/figure.png"])
@pytest.mark.parametrize("location", ["fig", "graphic"])
def test_jats_alt_text_without_fetch_does_not_access_image(
    tmp_path, monkeypatch, href, location
):
    def unexpected_access(*args, **kwargs):
        raise AssertionError("Description extraction must not access image resources")

    # These are resource-boundary tripwires, not substitutes for conversion.
    for name in (
        "resolve_relative_path",
        "create_image_ref",
        "load_image_data",
        "fetch_remote",
    ):
        monkeypatch.setattr(ImageResourceLoader, name, unexpected_access)
    monkeypatch.setattr(Image, "open", unexpected_access)
    monkeypatch.setattr(socket.socket, "connect", unexpected_access)
    image_path = tmp_path / "figure.png"
    for module in (builtins, io):
        original_open = module.open

        def guarded_open(file, *args, _open=original_open, **kwargs):
            if isinstance(file, (str, Path)) and Path(file) == image_path:
                unexpected_access()
            return _open(file, *args, **kwargs)

        monkeypatch.setattr(module, "open", guarded_open)
    text = "<alt-text>Authored without pixels.</alt-text>"
    graphic = f'<graphic xlink:href="{href}">{text if location == "graphic" else ""}</graphic>'
    doc = convert_jats_body(
        f"<fig>{text if location == 'fig' else ''}{graphic}</fig>",
        # A source URI and local permission do not turn on fetch_images.
        JatsBackendOptions(
            source_uri=(tmp_path / "article.nxml").as_uri(), enable_local_fetch=True
        ),
    )
    (picture,) = get_pictures(doc)
    assert picture.image is None
    assert _description(picture).text == "Authored without pixels."


def test_jats_alt_text_with_explicit_local_image_fetch(tmp_path):
    Image.new("RGB", (7, 5), (0, 255, 0)).save(tmp_path / "figure.png")
    doc = convert_jats_body(
        "<fig><label>Figure 1</label><caption><p>Chart.</p></caption>"
        '<alt-text>A green chart.</alt-text><graphic xlink:href="figure.png"/></fig>',
        JatsBackendOptions(
            fetch_images=True,
            enable_local_fetch=True,
            source_uri=(tmp_path / "article.nxml").as_uri(),
        ),
    )
    (picture,) = get_pictures(doc)
    assert picture.caption_text(doc) == "Figure 1 Chart."
    assert _description(picture).text == "A green chart."
    image = picture.get_image(doc)
    assert image is not None
    assert image.size == (7, 5)
    assert image.getpixel((0, 0)) == (0, 255, 0)


class _DescriptionModel(PictureDescriptionBaseModel):
    @classmethod
    def get_options_type(cls) -> type[PictureDescriptionBaseOptions]:
        return PictureDescriptionBaseOptions


def test_jats_authored_description_is_not_processable_for_enrichment():
    doc = convert_jats_body(
        "<fig><alt-text>Source-authored description.</alt-text></fig><fig/>"
    )
    authored, undescribed = get_pictures(doc)
    model = _DescriptionModel(
        enabled=True,
        enable_remote_services=False,
        artifacts_path=None,
        options=PictureDescriptionBaseOptions(),
        accelerator_options=AcceleratorOptions(),
    )
    # The real predicate rejects authored text before any image or inference work.
    assert not model.is_processable(doc, authored)
    assert model.is_processable(doc, undescribed)
    assert _description(authored).text == "Source-authored description."
