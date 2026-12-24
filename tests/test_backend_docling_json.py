# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Test methods in module docling.backend.json.docling_json_backend.py."""

import base64
import re
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    ImageRef,
    ImageRefMode,
    Size,
)
from PIL import Image
from pydantic import ValidationError

from docling.backend.json.docling_json_backend import DoclingJSONBackend
from docling.datamodel.backend_options import (
    DeclarativeBackendOptions,
    DoclingJSONBackendOptions,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import DoclingDocument, InputDocument
from docling.document_converter import DoclingJSONFormatOption, DocumentConverter

GT_PATH = Path("tests/data/pdf/groundtruth/2305.03393v1.json")
LEGACY_PATH = GT_PATH.with_name("2206.01062.json")
pytestmark = pytest.mark.cross_platform


def test_convert_valid_docling_json():
    """Test ingestion of valid Docling JSON."""
    cls = DoclingJSONBackend
    path_or_stream = GT_PATH
    in_doc = InputDocument(
        path_or_stream=path_or_stream,
        format=InputFormat.JSON_DOCLING,
        backend=cls,
    )
    backend = cls(
        in_doc=in_doc,
        path_or_stream=path_or_stream,
    )
    assert backend.is_valid()

    act_doc = backend.convert()
    act_data = act_doc.export_to_dict()

    exp_doc = DoclingDocument.load_from_json(GT_PATH)
    exp_data = exp_doc.export_to_dict()

    assert act_data == exp_data


def test_import_preserves_legacy_document_except_for_missing_figure() -> None:
    expected = DoclingDocument.load_from_json(LEGACY_PATH)
    caption = next(
        t
        for t in expected.texts
        if t.label == DocItemLabel.CAPTION and t.text.startswith("Figure 4:")
    )
    expected.insert_picture(sibling=caption, caption=caption, after=False)
    actual = DocumentConverter().convert(LEGACY_PATH).document
    assert actual.export_to_dict() == expected.export_to_dict()


def test_import_links_legacy_table_caption_without_adding_a_picture() -> None:
    path = GT_PATH.with_name("elsevier-00.json")
    expected = DoclingDocument.load_from_json(path)
    caption = next(
        t
        for t in expected.texts
        if t.label == DocItemLabel.CAPTION and t.text == "Table 4"
    )
    expected.tables[3].captions.append(caption.get_ref())
    actual = DocumentConverter().convert(path).document
    assert actual.export_to_dict() == expected.export_to_dict()


def test_invalid_docling_json():
    """Test ingestion of invalid Docling JSON."""
    cls = DoclingJSONBackend
    path_or_stream = BytesIO(b"{}")
    in_doc = InputDocument(
        path_or_stream=path_or_stream,
        format=InputFormat.JSON_DOCLING,
        backend=cls,
        filename="foo",
    )
    backend = cls(
        in_doc=in_doc,
        path_or_stream=path_or_stream,
    )

    assert not backend.is_valid()

    with pytest.raises(ValidationError):
        backend.convert()


def test_utf8_bom_does_not_fail_the_load(tmp_path):
    """A leading UTF-8 BOM must not reach model_validate_json.

    It is rejected as an unexpected character, so the document failed to load
    outright. The path branch decodes and the stream branch hands raw bytes
    over, so both are covered.
    """
    json_bytes = b"\xef\xbb\xbf" + GT_PATH.read_bytes()
    exp_data = DoclingDocument.load_from_json(GT_PATH).export_to_dict()

    json_file = tmp_path / "bom.json"
    json_file.write_bytes(json_bytes)

    for path_or_stream in (json_file, BytesIO(json_bytes)):
        in_doc = InputDocument(
            path_or_stream=path_or_stream,
            format=InputFormat.JSON_DOCLING,
            backend=DoclingJSONBackend,
            filename="bom.json",
        )
        backend = DoclingJSONBackend(in_doc=in_doc, path_or_stream=path_or_stream)

        assert backend.is_valid()
        assert backend.convert().export_to_dict() == exp_data


def _write_image(path: Path) -> bytes:
    """Write a small PNG with distinctive pixels and return those pixels."""
    img = Image.new("RGB", (7, 5))
    img.putdata([(i * 37 % 256, i * 91 % 256, i * 13 % 256) for i in range(35)])
    img.save(path)
    return img.tobytes()


def _embedded_pixels(exported: str) -> list[bytes]:
    """Decode every base64 PNG embedded in an export to its RGB pixels."""
    return [
        Image.open(BytesIO(base64.b64decode(data))).convert("RGB").tobytes()
        for data in re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", exported)
    ]


def _image_ref(uri: str | Path) -> ImageRef:
    return ImageRef(mimetype="image/png", dpi=72, size=Size(width=7, height=5), uri=uri)


def _json_converter(
    options: DoclingJSONBackendOptions | DeclarativeBackendOptions,
) -> DocumentConverter:
    return DocumentConverter(
        format_options={
            InputFormat.JSON_DOCLING: DoclingJSONFormatOption(backend_options=options)
        }
    )


def _convert(
    tmp_path: Path, doc: DoclingDocument, converter: DocumentConverter
) -> DoclingDocument:
    json_file = tmp_path / "input.json"
    json_file.write_text(doc.model_dump_json(), encoding="utf-8")
    return converter.convert(json_file).document


def _embedded_exports(tmp_path: Path, doc: DoclingDocument) -> list[str]:
    out_json = tmp_path / "out.json"
    doc.save_as_json(out_json, image_mode=ImageRefMode.EMBEDDED)
    return [
        doc.export_to_markdown(image_mode=ImageRefMode.EMBEDDED),
        doc.export_to_html(image_mode=ImageRefMode.EMBEDDED),
        out_json.read_text(encoding="utf-8"),
    ]


@pytest.mark.parametrize("uri_kind", ["absolute", "relative", "file_uri"])
def test_local_picture_uri_is_not_embedded_by_default(tmp_path, monkeypatch, uri_kind):
    image_file = tmp_path / "local.png"
    pixels = _write_image(image_file)
    monkeypatch.chdir(tmp_path)
    uri: str | Path = {
        "absolute": image_file,
        "relative": Path("local.png"),
        "file_uri": image_file.as_uri(),
    }[uri_kind]
    doc = DoclingDocument(name="pic")
    doc.add_picture(image=_image_ref(uri))

    result = _convert(tmp_path, doc, DocumentConverter())

    assert result.pictures[0].image is None
    for exported in _embedded_exports(tmp_path, result):
        assert pixels not in _embedded_pixels(exported)


def test_local_page_image_is_not_embedded_by_default(tmp_path):
    image_file = tmp_path / "page.png"
    pixels = _write_image(image_file)
    doc = DoclingDocument(name="page")
    doc.add_page(page_no=1, size=Size(width=7, height=5), image=_image_ref(image_file))

    result = _convert(tmp_path, doc, DocumentConverter())

    assert result.pages[1].image is None
    for exported in _embedded_exports(tmp_path, result):
        assert pixels not in _embedded_pixels(exported)


def test_local_image_uri_is_embedded_with_enable_local_fetch(tmp_path):
    image_file = tmp_path / "local.png"
    pixels = _write_image(image_file)
    doc = DoclingDocument(name="pic")
    doc.add_picture(image=_image_ref(image_file))
    doc.add_page(page_no=1, size=Size(width=7, height=5), image=_image_ref(image_file))
    converter = _json_converter(DeclarativeBackendOptions(enable_local_fetch=True))

    result = _convert(tmp_path, doc, converter)

    assert result.pictures[0].image is not None
    assert result.pages[1].image is not None
    assert pixels in _embedded_pixels(
        result.export_to_markdown(image_mode=ImageRefMode.EMBEDDED)
    )


def test_data_and_remote_image_uris_are_kept(tmp_path):
    image_file = tmp_path / "local.png"
    pixels = _write_image(image_file)
    with Image.open(image_file) as img:
        embedded = ImageRef.from_pil(img, dpi=72)
    remote = "https://example.com/figure.png"
    doc = DoclingDocument(name="pic")
    doc.add_picture(image=embedded)
    doc.add_picture(image=_image_ref(remote))

    result = _convert(tmp_path, doc, DocumentConverter())

    assert result.pictures[0].image == embedded
    assert result.pictures[1].image is not None
    assert str(result.pictures[1].image.uri) == remote
    assert pixels in _embedded_pixels(
        result.export_to_markdown(image_mode=ImageRefMode.EMBEDDED)
    )


@pytest.mark.parametrize("normalize", [True, False])
def test_json_normalization_keeps_local_fetch_disabled(
    tmp_path: Path, normalize: bool
) -> None:
    image = tmp_path / "local.png"
    _write_image(image)
    doc = DoclingDocument(name="legacy")
    doc.add_text(label=DocItemLabel.PARAGRAPH, text="Body")
    doc.add_picture(image=_image_ref(image))
    converter = _json_converter(DoclingJSONBackendOptions(normalize=normalize))
    result = _convert(tmp_path, doc, converter)
    assert result.pictures[0].image is None
    assert result.texts[0].label == (
        DocItemLabel.TEXT if normalize else DocItemLabel.PARAGRAPH
    )


def test_legacy_caption_and_paragraph_import(tmp_path: Path) -> None:
    doc = DoclingDocument(name="legacy")
    doc.add_text(label=DocItemLabel.PARAGRAPH, text="Body")
    holder = doc.add_group()
    cap = doc.add_text(
        parent=holder,
        label=DocItemLabel.CAPTION,
        text="Missing",
        content_layer=ContentLayer.FURNITURE,
    )
    owned = doc.add_text(parent=holder, label=DocItemLabel.CAPTION, text="Existing")
    original = doc.add_picture(parent=holder, caption=owned)
    duplicate = doc.add_picture(parent=holder, caption=owned)
    duplicate.captions.append(doc.texts[0].get_ref())
    nested = doc.add_text(parent=duplicate, label=DocItemLabel.CAPTION, text="Nested")
    preserve = _json_converter(DoclingJSONBackendOptions(normalize=False))
    assert _convert(tmp_path, doc, preserve).export_to_dict() == doc.export_to_dict()

    result = _convert(tmp_path, doc, DocumentConverter())
    assert result.texts[0].label == DocItemLabel.TEXT
    assert result.groups[0].children[1] == cap.get_ref()
    owner = result.groups[0].children[0].resolve(result)
    assert owner.parent == holder.get_ref()
    assert owner.content_layer == cap.content_layer
    assert owner.captions == [cap.get_ref()]
    assert result.pictures[0].get_ref() == original.get_ref()
    assert result.pictures[0].captions == [owned.get_ref()]
    assert result.pictures[1].captions == [nested.get_ref()]
    assert [r for p in result.pictures for r in p.captions].count(owned.get_ref()) == 1
    assert (tmp_path / "input.json").read_text(
        encoding="utf-8"
    ) == doc.model_dump_json()
    assert (
        _convert(tmp_path, result, DocumentConverter()).export_to_dict()
        == result.export_to_dict()
    )
