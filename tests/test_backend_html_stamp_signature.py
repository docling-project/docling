# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for HTML <stamp> and <signature> block handling."""

from io import BytesIO

import pytest
from bs4 import BeautifulSoup
from docling_core.types.doc import ContentLayer, PictureItem, TextItem

from docling.backend.html_backend import HTMLDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument


def _convert_html(html: str):
    stream = BytesIO(html.encode("utf-8"))
    in_doc = InputDocument(
        path_or_stream=stream,
        filename="sample.html",
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
    )
    assert in_doc.valid
    assert isinstance(in_doc._backend, HTMLDocumentBackend)
    return in_doc._backend.convert()


@pytest.mark.parametrize(
    ("tag", "text", "expected_class"),
    [
        ("stamp", "CONFIDENTIAL", "stamp"),
        ("signature", "Jane Doe", "signature"),
    ],
)
@pytest.mark.parametrize(
    "wrapper",
    [
        "<footer>{block}</footer>",
        "<footer><p>Footer note</p>{block}</footer>",
    ],
)
def test_stamp_and_signature_inherit_furniture_content_layer(
    tag: str, text: str, expected_class: str, wrapper: str
) -> None:
    """Stamp and signature text inside a footer inherits ContentLayer.FURNITURE."""
    html = f"<html><body>{wrapper.format(block=f'<{tag}>{text}</{tag}>')}</body></html>"
    doc = _convert_html(html)

    assert len(doc.pictures) == 1
    picture = doc.pictures[0]
    assert isinstance(picture, PictureItem)
    assert picture.content_layer == ContentLayer.FURNITURE
    assert picture.meta is not None
    assert picture.meta.classification is not None
    assert picture.meta.classification.predictions[0].class_name == expected_class

    stamp_texts = [t for t in doc.texts if t.text == text]
    assert len(stamp_texts) == 1
    text_item = stamp_texts[0]
    assert isinstance(text_item, TextItem)
    assert text_item.parent == picture.get_ref()
    assert text_item.content_layer == ContentLayer.FURNITURE


@pytest.mark.parametrize(
    ("tag", "text", "expected_class"),
    [
        ("stamp", "PUBLIC", "stamp"),
        ("signature", "John Smith", "signature"),
    ],
)
def test_stamp_and_signature_in_body_keep_body_content_layer(
    tag: str, text: str, expected_class: str
) -> None:
    """Stamp and signature tags in the body keep ContentLayer.BODY on picture and text."""
    doc = _convert_html(f"<html><body><{tag}>{text}</{tag}></body></html>")

    assert len(doc.pictures) == 1
    picture = doc.pictures[0]
    assert picture.content_layer == ContentLayer.BODY
    assert picture.meta is not None
    assert picture.meta.classification is not None
    assert picture.meta.classification.predictions[0].class_name == expected_class

    assert len(doc.texts) == 1
    text_item = doc.texts[0]
    assert text_item.text == text
    assert text_item.parent == picture.get_ref()
    assert text_item.content_layer == ContentLayer.BODY


@pytest.mark.parametrize("tag", ["stamp", "signature"])
@pytest.mark.parametrize("inner", ["", "   \n\t  "])
def test_empty_stamp_and_signature_do_not_emit_empty_text_item(
    tag: str, inner: str
) -> None:
    """Empty or whitespace-only stamp/signature tags emit only the picture placeholder."""
    doc = _convert_html(f"<html><body><{tag}>{inner}</{tag}></body></html>")

    assert len(doc.pictures) == 1
    picture = doc.pictures[0]
    assert picture.children == []
    assert doc.texts == []


def test_stamp_and_signature_handle_block_returns_picture_ref() -> None:
    """_handle_block returns the created picture RefItem for stamp and signature."""
    stream = BytesIO(b"<html><body></body></html>")
    in_doc = InputDocument(
        path_or_stream=stream,
        filename="empty.html",
        format=InputFormat.HTML,
        backend=HTMLDocumentBackend,
    )
    backend = HTMLDocumentBackend(in_doc=in_doc, path_or_stream=stream)

    soup = BeautifulSoup(
        "<div><stamp>DRAFT</stamp><signature>A. Reviewer</signature></div>",
        features="html.parser",
    )
    stamp_tag = soup.find("stamp")
    sig_tag = soup.find("signature")
    assert stamp_tag is not None and sig_tag is not None

    doc = _convert_html("<html><body></body></html>")
    backend.parents = {0: doc.body}
    backend.level = 0
    backend.content_layer = ContentLayer.BODY

    stamp_refs = backend._handle_block(stamp_tag, doc)
    sig_refs = backend._handle_block(sig_tag, doc)

    assert len(stamp_refs) == 1
    assert len(sig_refs) == 1
    assert stamp_refs[0].resolve(doc) is doc.pictures[0]
    assert sig_refs[0].resolve(doc) is doc.pictures[1]
