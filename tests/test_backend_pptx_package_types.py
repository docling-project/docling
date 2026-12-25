# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for PowerPoint slide shows and templates (.ppsx, .potx, .ppsm, .potm)."""

import zipfile
from io import BytesIO
from pathlib import Path

import pytest
from pptx import Presentation

from docling.datamodel.base_models import DocumentStream

from .test_backend_pptx import get_converter

SOURCE = Path("./tests/data/pptx/sources/powerpoint_with_image.pptx")

PRESENTATION_MAIN = (
    "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"
)
MAIN_PART_CONTENT_TYPES = [
    (
        "ppsx",
        "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml",
    ),
    (
        "potx",
        "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml",
    ),
    ("ppsm", "application/vnd.ms-powerpoint.slideshow.macroEnabled.main+xml"),
    ("potm", "application/vnd.ms-powerpoint.template.macroEnabled.main+xml"),
]


def _with_main_content_type(source: Path, content_type: str) -> bytes:
    """Return the package at `source` with its main part declared as `content_type`.

    This is the only difference between a .pptx and the slide show or template
    that PowerPoint saves from it.
    """
    buffer = BytesIO()
    with (
        zipfile.ZipFile(source) as zin,
        zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zout,
    ):
        for info in zin.infolist():
            data = zin.read(info)
            if info.filename == "[Content_Types].xml":
                assert PRESENTATION_MAIN.encode() in data
                data = data.replace(PRESENTATION_MAIN.encode(), content_type.encode())
            zout.writestr(info, data)
    return buffer.getvalue()


@pytest.mark.parametrize(("suffix", "content_type"), MAIN_PART_CONTENT_TYPES)
def test_slide_show_and_template_convert_like_the_presentation(
    tmp_path: Path, suffix: str, content_type: str
):
    data = _with_main_content_type(SOURCE, content_type)
    path = tmp_path / f"deck.{suffix}"
    path.write_bytes(data)

    # python-pptx refuses the package itself, so the backend must handle it.
    with pytest.raises(ValueError, match="is not a PowerPoint file"):
        Presentation(str(path))

    converter = get_converter()
    expected = converter.convert(SOURCE).document.export_to_markdown()
    assert expected

    from_path = converter.convert(path).document
    stream = DocumentStream(name=f"deck.{suffix}", stream=BytesIO(data))
    from_stream = converter.convert(stream).document

    assert from_path.export_to_markdown() == expected
    assert from_stream.export_to_markdown() == expected
    assert from_path.num_pages() == from_stream.num_pages() > 0
