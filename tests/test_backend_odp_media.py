# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for video and audio objects on OpenDocument presentation slides."""

from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument
from PIL import Image

from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter

pytest.importorskip("odfdo")
from odfdo import Document as OdfDocument, DrawPage, Element, Frame


def _plugin(href: str, mime_type: str) -> Element:
    """Return a media object the way LibreOffice Impress writes it."""
    return Element.from_tag(
        f'<draw:plugin xlink:href="{href}" xlink:type="simple" xlink:show="embed"'
        f' xlink:actuate="onLoad" draw:mime-type="{mime_type}">'
        '<draw:param draw:name="Loop" draw:value="false"/></draw:plugin>'
    )


def _preview(odf: OdfDocument, tmp_path: Path) -> str:
    image = tmp_path / "preview.png"
    Image.new("RGB", (32, 18), "blue").save(image)
    return odf.add_file(str(image))


def _convert(odf: OdfDocument, frame: Frame, path: Path) -> DoclingDocument:
    odf.body.clear()
    page = DrawPage("page1", name="Slide One")
    page.append(frame)
    odf.body.append(page)
    odf.save(str(path))
    converter = DocumentConverter(allowed_formats=[InputFormat.ODP])
    return converter.convert(path).document


def test_odp_embedded_video_is_a_track_with_its_media_path(tmp_path: Path):
    """An embedded video becomes a track, with its preview as cover."""
    odf = OdfDocument("presentation")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not decoded by the backend")
    media_path = odf.add_file(str(video))
    frame = Frame.image_frame(_preview(odf, tmp_path), size=("8cm", "4.5cm"))
    frame.insert(_plugin(media_path, "video/mp4"), position=0)
    doc = _convert(odf, frame, tmp_path / "video.odp")

    assert doc.pictures == []
    assert len(doc.tracks) == 1
    track = doc.tracks[0]
    assert track.image is not None
    assert track.video is not None and track.audio is None
    assert (track.video.mimetype, str(track.video.uri)) == ("video/mp4", media_path)


def test_odp_generic_media_type_falls_back_to_the_extension(tmp_path: Path):
    """LibreOffice's generic media type still gives a kind, from the file name.

    A linked file is referenced by its link, and a frame without a preview still
    gets a track, without a cover, so the media keeps its place on the slide.
    """
    odf = OdfDocument("presentation")
    frame = Frame(size=("2cm", "2cm"), position=("1cm", "1cm"))
    frame.append(_plugin("../sounds/tone.mp3", "application/vnd.sun.star.media"))
    doc = _convert(odf, frame, tmp_path / "media.odp")

    assert doc.pictures == []
    assert len(doc.tracks) == 1
    track = doc.tracks[0]
    assert track.image is None
    assert track.audio is not None and track.video is None
    assert (track.audio.mimetype, str(track.audio.uri)) == (
        "audio/mpeg",
        "../sounds/tone.mp3",
    )


@pytest.mark.parametrize(
    ("href", "kind", "mimetype"),
    [
        ("Media/clip.wmv", "video", "video/x-ms-wmv"),
        ("Media/clip.m4v", "video", "video/x-m4v"),
        ("Media/note.wma", "audio", "audio/x-ms-wma"),
    ],
)
def test_odp_media_in_a_legacy_container_is_a_track(
    tmp_path: Path, href: str, kind: str, mimetype: str
):
    """The containers of older decks are tracks like the others."""
    odf = OdfDocument("presentation")
    frame = Frame.image_frame(_preview(odf, tmp_path), size=("8cm", "4.5cm"))
    frame.append(_plugin(href, "application/vnd.sun.star.media"))
    doc = _convert(odf, frame, tmp_path / "legacy.odp")

    assert doc.pictures == []
    ref = getattr(doc.tracks[0], kind)
    assert ref is not None and ref.mimetype == mimetype


def test_odp_media_in_an_unsupported_container_is_no_track(tmp_path: Path):
    """A track cannot reference a .3gp: the preview stays a picture."""
    odf = OdfDocument("presentation")
    frame = Frame.image_frame(_preview(odf, tmp_path), size=("8cm", "4.5cm"))
    frame.append(_plugin("Media/clip.3gp", "application/vnd.sun.star.media"))
    doc = _convert(odf, frame, tmp_path / "unsupported.odp")

    assert doc.tracks == []
    assert len(doc.pictures) == 1


def test_odp_plugin_that_is_not_media_is_ignored(tmp_path: Path):
    """A plugin that is neither video nor audio leaves the preview a picture."""
    odf = OdfDocument("presentation")
    frame = Frame.image_frame(_preview(odf, tmp_path), size=("8cm", "4.5cm"))
    frame.append(_plugin("Objects/applet.swf", "application/x-shockwave-flash"))
    doc = _convert(odf, frame, tmp_path / "plugin.odp")

    assert len(doc.pictures) == 1
    assert doc.tracks == []


@pytest.mark.parametrize("with_preview", [True, False])
def test_odp_media_track_has_the_slide_and_box_of_its_frame(
    tmp_path: Path, with_preview: bool
):
    """A track is located on its slide, whether or not it replaces a preview."""
    odf = OdfDocument("presentation")
    size, position = ("4in", "2in"), ("1in", "0.5in")
    if with_preview:
        frame = Frame.image_frame(_preview(odf, tmp_path), size=size, position=position)
    else:
        frame = Frame(size=size, position=position)
    frame.append(_plugin("Media/clip.mp4", "video/mp4"))
    doc = _convert(odf, frame, tmp_path / "located.odp")

    assert len(doc.tracks) == 1
    assert len(doc.tracks[0].prov) == 1
    prov = doc.tracks[0].prov[0]
    assert prov.page_no == 1
    assert prov.bbox.as_tuple() == pytest.approx((72, 36, 360, 180))
