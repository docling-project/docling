# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import base64
import json
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import (
    CodeItem,
    CodeLanguageLabel,
    DocItemLabel,
    DoclingDocument,
    PictureItem,
    TableItem,
)
from PIL import Image

from docling.datamodel.backend_options import JupyterNotebookBackendOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult, _DocumentConversionInput
from docling.document_converter import DocumentConverter, JupyterNotebookFormatOption

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

GENERATE = GEN_TEST_DATA
pytestmark = pytest.mark.cross_platform

_SOURCES = Path("./tests/data/ipynb/sources/")


def _converter(
    options: JupyterNotebookBackendOptions | None = None,
) -> DocumentConverter:
    return DocumentConverter(
        allowed_formats=[InputFormat.IPYNB],
        format_options={
            InputFormat.IPYNB: JupyterNotebookFormatOption(backend_options=options)
        },
    )


def _notebook(cells: list[dict], nbformat: int = 4, language: str = "python") -> dict:
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"language": language, "name": language}},
        "nbformat": nbformat,
        "nbformat_minor": 5,
    }


def _stream(payload: dict, name: str = "test.ipynb") -> DocumentStream:
    return DocumentStream(name=name, stream=BytesIO(json.dumps(payload).encode()))


def _convert(
    payload: dict, options: JupyterNotebookBackendOptions | None = None
) -> DoclingDocument:
    result = _converter(options).convert(_stream(payload))
    assert result.status == ConversionStatus.SUCCESS
    return result.document


def _png_base64(width: int, height: int) -> str:
    buf = BytesIO()
    Image.new("RGB", (width, height), "red").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _code_cell(source: str, outputs: list[dict]) -> dict:
    return {"cell_type": "code", "source": source, "outputs": outputs, "metadata": {}}


def _display(data: dict) -> dict:
    return {"output_type": "display_data", "data": data, "metadata": {}}


def test_e2e_ipynb_conversions():
    converter = _converter()
    for path in sorted(_SOURCES.glob("*.ipynb")):
        gt_path = path.parent.parent / "groundtruth" / path.name

        conv_result: ConversionResult = converter.convert(path)
        doc = conv_result.document

        pred_md = doc.export_to_markdown(compact_tables=True)
        assert verify_export(pred_md, str(gt_path) + ".md", GENERATE), "export to md"

        pred_itxt = doc._export_to_indented_text(max_text_len=70, explicit_tables=False)
        assert verify_export(pred_itxt, str(gt_path) + ".itxt", GENERATE), (
            "export to indented-text"
        )

        assert verify_document(doc, str(gt_path) + ".json", GENERATE), "export to json"


def test_ipynb_format_detection():
    dci = _DocumentConversionInput(path_or_stream_iterator=[])

    assert dci._guess_format(_stream(_notebook([]))) == InputFormat.IPYNB
    assert dci._guess_format(_SOURCES / "city_stats.ipynb") == InputFormat.IPYNB


def test_sample_notebook_structure():
    doc = _converter().convert(_SOURCES / "city_stats.ipynb").document

    code_items = [item for item in doc.texts if isinstance(item, CodeItem)]
    languages = {item.text.split("\n")[0]: item.code_language for item in code_items}
    # The kernel language applies to code cells, a cell magic overrides it, and
    # outputs carry no language.
    assert languages["import pandas as pd"] is CodeLanguageLabel.PYTHON
    assert languages["%%bash"] is CodeLanguageLabel.BASH
    assert languages["Loaded 3 rows"] is CodeLanguageLabel.UNKNOWN

    # The attachment of a Markdown cell and the plot output are decoded.
    assert len(doc.pictures) == 2
    assert all(picture.image is not None for picture in doc.pictures)

    # The DataFrame HTML output becomes a table, not its text/plain fallback.
    assert len(doc.tables) == 1
    assert doc.tables[0].data.num_rows == 4
    assert not any("421878" in item.text for item in code_items)

    # A list that continues in the next Markdown cell stays one list.
    list_items = [item for item in doc.texts if item.label == DocItemLabel.LIST_ITEM]
    assert len({item.parent.cref for item in list_items}) == 1
    assert len(list_items) == 3

    # The ANSI color codes of the traceback are removed.
    traceback = next(item for item in code_items if "KeyError" in item.text)
    assert "\x1b" not in traceback.text


def test_include_outputs_false_keeps_only_sources():
    doc = (
        _converter(JupyterNotebookBackendOptions(include_outputs=False))
        .convert(_SOURCES / "city_stats.ipynb")
        .document
    )

    assert len(doc.pictures) == 1  # only the Markdown attachment is left
    assert not doc.tables
    assert not any(item.label == DocItemLabel.FORMULA for item in doc.texts)
    assert not any("Loaded 3 rows" in item.text for item in doc.texts)


def test_raw_cells_can_be_left_out():
    payload = _notebook([{"cell_type": "raw", "source": "raw text", "metadata": {}}])

    assert [item.text for item in _convert(payload).texts] == ["raw text"]
    options = JupyterNotebookBackendOptions(include_raw_cells=False)
    assert not _convert(payload, options).texts


def test_image_over_pixel_limit_falls_back_to_text():
    payload = _notebook(
        [
            _code_cell(
                "plot()",
                [
                    _display(
                        {
                            "image/png": _png_base64(100, 100),
                            "text/plain": "<Figure 100x100>",
                        }
                    )
                ],
            )
        ]
    )
    options = JupyterNotebookBackendOptions(max_image_pixels=50 * 50)

    with pytest.warns(UserWarning):
        doc = _convert(payload, options)

    assert not doc.pictures
    assert doc.texts[-1].text == "<Figure 100x100>"


def test_image_over_byte_limit_is_not_decoded():
    payload = _notebook(
        [_code_cell("plot()", [_display({"image/png": _png_base64(100, 100)})])]
    )
    options = JupyterNotebookBackendOptions(max_image_data_base64_bytes=64)

    with pytest.warns(UserWarning, match="size limit"):
        doc = _convert(payload, options)

    assert not doc.pictures


def test_html_output_image_respects_image_limits():
    html = f'<p>Chart</p><img src="data:image/png;base64,{_png_base64(100, 100)}">'
    payload = _notebook([_code_cell("show()", [_display({"text/html": html})])])
    options = JupyterNotebookBackendOptions(max_image_pixels=50 * 50)

    with pytest.warns(UserWarning):
        doc = _convert(payload, options)

    assert all(picture.image is None for picture in doc.pictures)


def test_long_text_output_is_truncated():
    output = {"output_type": "stream", "name": "stdout", "text": "x" * 1000}
    payload = _notebook([_code_cell("spam()", [output])])

    doc = _convert(payload, JupyterNotebookBackendOptions(max_output_chars=100))

    text = doc.texts[-1].text
    assert text.startswith("x" * 100)
    assert "x" * 101 not in text
    assert text.endswith("[... output truncated ...]")


def test_empty_html_output_falls_back_to_plain_text():
    # A widget or a script-only output renders nothing as HTML.
    data = {
        "text/html": "<script>render()</script>",
        "text/plain": "Widget(value=1)",
    }
    doc = _convert(_notebook([_code_cell("w", [_display(data)])]))

    assert [item.text for item in doc.texts] == ["w", "Widget(value=1)"]


def test_markdown_output_and_error_without_traceback():
    outputs = [
        _display({"text/markdown": "**done**", "text/plain": "<Markdown>"}),
        {
            "output_type": "error",
            "ename": "ValueError",
            "evalue": "bad",
            "traceback": [],
        },
    ]
    doc = _convert(_notebook([_code_cell("run()", outputs)]))

    texts = [item.text for item in doc.texts]
    assert "done" in texts
    assert "<Markdown>" not in texts
    assert texts[-1] == "ValueError: bad"


def test_language_comes_from_kernel_metadata():
    doc = _convert(_notebook([_code_cell("x <- 1", [])], language="julia"))

    assert isinstance(doc.texts[0], CodeItem)
    assert doc.texts[0].code_language is CodeLanguageLabel.JULIA


def test_html_table_output_is_a_table():
    html = "<table><tr><th>a</th></tr><tr><td>1</td></tr></table>"
    doc = _convert(_notebook([_code_cell("df", [_display({"text/html": html})])]))

    assert isinstance(doc.tables[0], TableItem)
    assert isinstance(doc.texts[0], CodeItem)


def test_missing_attachment_is_not_resolved():
    cell = {
        "cell_type": "markdown",
        "source": "![a](attachment:missing.png)",
        "attachments": {"other.png": {"image/png": _png_base64(4, 4)}},
        "metadata": {},
    }
    with pytest.warns(UserWarning):
        doc = _convert(_notebook([cell]))

    assert all(
        picture.image is None
        for picture in doc.iterate_items()
        if isinstance(picture, PictureItem)
    )


@pytest.mark.parametrize(
    "payload",
    [b"", b"{not json", b"[1, 2]", b"42", json.dumps({"metadata": {}}).encode()],
)
def test_invalid_notebook_fails_cleanly(payload: bytes):
    result = _converter().convert(
        DocumentStream(name="bad.ipynb", stream=BytesIO(payload)),
        raises_on_error=False,
    )

    assert result.status == ConversionStatus.FAILURE


def test_old_nbformat_reports_unsupported():
    legacy = {"nbformat": 3, "worksheets": [{"cells": []}], "metadata": {}}
    result = _converter().convert(_stream(legacy), raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE
    assert any("nbformat 3" in err.error_message for err in result.errors)
