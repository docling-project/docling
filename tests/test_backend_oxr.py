# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Docling conversion tests for the OXR input format."""

from __future__ import annotations

import json
import logging
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from docling.datamodel.backend_options import DeclarativeBackendOptions
from docling.datamodel.base_models import (
    ConversionStatus,
    DocumentStream,
    InputFormat,
)
from docling.document_converter import DocumentConverter, OxrFormatOption
from tests.oxr_samples import adapter_document


@pytest.fixture
def oxr_path(tmp_path: Path) -> Path:
    """Write the sample OXR response to a file the converter can read."""
    target = tmp_path / "self_authored_pages.oxr.json"
    target.write_text(json.dumps(adapter_document()), encoding="utf-8")
    return target


def test_oxr_suffix_selects_the_oxr_format(oxr_path: Path) -> None:
    """Verify that the .oxr.json suffix selects the OXR input format."""
    result = DocumentConverter().convert(oxr_path)

    assert result.status == ConversionStatus.SUCCESS
    assert result.input.format == InputFormat.JSON_OXR
    assert "Adapter Fixture" in result.document.export_to_markdown()


def test_plain_json_with_oxr_markers_selects_the_oxr_format(
    tmp_path: Path, oxr_path: Path
) -> None:
    """Verify that OXR content markers select the OXR input format."""
    target = tmp_path / "result.json"
    target.write_bytes(oxr_path.read_bytes())

    result = DocumentConverter().convert(target)

    assert result.input.format == InputFormat.JSON_OXR
    assert result.status == ConversionStatus.SUCCESS


def test_nested_oxr_markers_do_not_select_the_oxr_format(tmp_path: Path) -> None:
    """Verify that nested markers do not select OXR for a plain JSON file."""
    target = tmp_path / "nested.json"
    target.write_text(
        json.dumps({"outer": {"outputs": {}, "file_name": "x.pdf"}}),
        encoding="utf-8",
    )

    result = DocumentConverter().convert(target, raises_on_error=False)

    assert result.input.format == InputFormat.JSON_DOCLING
    assert result.status == ConversionStatus.FAILURE


def test_nested_oxr_markers_after_bom_do_not_select_the_oxr_format(
    tmp_path: Path,
) -> None:
    """Verify that BOM-prefixed nested markers do not select OXR."""
    target = tmp_path / "nested_bom.json"
    target.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps({"outer": {"outputs": {}, "file_name": "x.pdf"}}).encode()
    )

    result = DocumentConverter().convert(target, raises_on_error=False)

    assert result.input.format == InputFormat.JSON_DOCLING
    assert result.status == ConversionStatus.FAILURE


def test_oxr_stream_name_selects_the_oxr_format(oxr_path: Path) -> None:
    """Verify that an OXR stream name selects the OXR input format."""
    stream = DocumentStream(
        name="result.oxr.json", stream=BytesIO(oxr_path.read_bytes())
    )

    result = DocumentConverter().convert(stream)

    assert result.input.format == InputFormat.JSON_OXR
    assert result.status == ConversionStatus.SUCCESS


def test_plain_docling_json_is_still_docling_json(
    tmp_path: Path, oxr_path: Path
) -> None:
    """Verify that a Docling JSON document keeps the Docling input format."""
    document = DocumentConverter().convert(oxr_path).document
    target = tmp_path / "docling.json"
    document.save_as_json(target)

    result = DocumentConverter().convert(target)

    assert result.input.format == InputFormat.JSON_DOCLING
    assert result.status == ConversionStatus.SUCCESS


def test_invalid_oxr_json_reports_a_conversion_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify that invalid OXR JSON reports a conversion failure."""
    target = tmp_path / "broken.oxr.json"
    target.write_text(
        json.dumps(
            {"code": 0, "data": {"result": {"outputs": {"json": {"pages": []}}}}}
        ),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        result = DocumentConverter().convert(target, raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE
    assert "OXR JSON contains no pages" in result.errors[0].error_message
    assert any(
        "OXR JSON contains no pages" in record.message for record in caplog.records
    )


def test_oxr_format_option_enables_local_pictures(
    tmp_path: Path, oxr_path: Path
) -> None:
    """Verify that the OXR format option enables local pictures."""
    target = tmp_path / "doc.oxr.json"
    target.write_bytes(oxr_path.read_bytes())
    images = tmp_path / "imgs"
    images.mkdir()
    Image.new("RGB", (4, 4), color="white").save(images / "0_6.png")

    default = DocumentConverter().convert(target).document
    assert default.pictures[0].image is None

    with_local_images = (
        DocumentConverter(
            format_options={
                InputFormat.JSON_OXR: OxrFormatOption(
                    backend_options=DeclarativeBackendOptions(enable_local_fetch=True)
                )
            }
        )
        .convert(target)
        .document
    )
    assert with_local_images.pictures[0].image is not None
