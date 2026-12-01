# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Opt-in extraction of the JSON-LD data blocks of an HTML page."""

import logging
from io import BytesIO
from typing import Any

import pytest
from docling_core.types.doc import DoclingDocument

from docling.datamodel.backend_options import HTMLBackendOptions
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.document_converter import DocumentConverter, HTMLFormatOption

_KEY = "docling__json_ld"

_PRODUCT = {
    "@context": "https://schema.org",
    "@type": "Product",
    "name": "Acme Kettle",
    "sku": "AK-1",
    "gtin13": "0012345678905",
    "offers": {"@type": "Offer", "price": "49.90", "priceCurrency": "EUR"},
}
_FAQ = {
    "@context": "https://schema.org",
    "@type": "FAQPage",
    "mainEntity": [
        {
            "@type": "Question",
            "name": "Is it dishwasher safe?",
            "acceptedAnswer": {"@type": "Answer", "text": "No."},
        }
    ],
}
_PRODUCT_PAGE = """<!DOCTYPE html>
<html lang="en"><head><title>Acme Kettle</title>
<script type="application/ld+json">
{"@context": "https://schema.org", "@type": "Product", "name": "Acme Kettle",
 "sku": "AK-1", "gtin13": "0012345678905",
 "offers": {"@type": "Offer", "price": "49.90", "priceCurrency": "EUR"}}
</script>
<script>var tracking = {"@type": "NotData"};</script>
</head>
<body><h1>Acme Kettle</h1><p>A kettle.</p>
<script type="application/ld+json">{"@context": "https://schema.org", "@type": "FAQPage",
 "mainEntity": [{"@type": "Question", "name": "Is it dishwasher safe?",
 "acceptedAnswer": {"@type": "Answer", "text": "No."}}]}</script>
</body></html>
"""


def _convert(html: str, **options: Any) -> DoclingDocument:
    converter = DocumentConverter(
        format_options={
            InputFormat.HTML: HTMLFormatOption(
                backend_options=HTMLBackendOptions(**options)
            )
        }
    )
    stream = DocumentStream(name="page.html", stream=BytesIO(html.encode("utf-8")))
    return converter.convert(stream).document


def _json_ld(doc: DoclingDocument) -> list[Any] | None:
    if doc.body.meta is None:
        return None
    return doc.body.meta.get_custom_part().get(_KEY)


def _page(*scripts: str) -> str:
    blocks = "".join(
        f'<script type="application/ld+json">{s}</script>' for s in scripts
    )
    return f"<html><head>{blocks}</head><body><p>Text.</p></body></html>"


def test_json_ld_blocks_are_kept_in_document_order() -> None:
    doc = _convert(_PRODUCT_PAGE, extract_json_ld=True)

    assert _json_ld(doc) == [_PRODUCT, _FAQ]
    reloaded = DoclingDocument.model_validate_json(doc.model_dump_json())
    assert _json_ld(reloaded) == [_PRODUCT, _FAQ]


def test_json_ld_is_not_kept_by_default_and_body_is_unchanged() -> None:
    default = _convert(_PRODUCT_PAGE)
    extracted = _convert(_PRODUCT_PAGE, extract_json_ld=True)

    assert default.body.meta is None
    # The scripts are still removed from the text, with or without the option.
    assert (
        extracted.export_to_markdown(blocked_meta_names={_KEY})
        == default.export_to_markdown()
        == "# Acme Kettle\n\nA kettle."
    )


def test_only_json_ld_script_types_are_read() -> None:
    html = (
        "<html><head>"
        '<script type="Application/LD+JSON; charset=utf-8">{"kept": 1}</script>'
        '<script type="application/json">{"plain json": 2}</script>'
        '<script type="text/javascript">{"code": 3}</script>'
        '<script>{"no type": 4}</script>'
        '<script type=" application/ld+json ">{"kept": 5}</script>'
        "</head><body><p>Text.</p></body></html>"
    )

    assert _json_ld(_convert(html, extract_json_ld=True)) == [{"kept": 1}, {"kept": 5}]


def test_page_without_usable_block_leaves_metadata_unset() -> None:
    doc = _convert(_page("", "   "), extract_json_ld=True)

    assert doc.body.meta is None


def test_invalid_blocks_are_skipped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    html = _page(
        '{"a": 1}',
        '{"broken": ',
        '{"nan": NaN}',
        '{"inf": -Infinity}',
        '{"price": 1e999}',
        "[2.5]",
    )

    with caplog.at_level(logging.WARNING):
        doc = _convert(html, extract_json_ld=True)

    assert _json_ld(doc) == [{"a": 1}, [2.5]]
    skipped = [r for r in caplog.records if "JSON-LD block" in r.getMessage()]
    assert [r.getMessage().split(":")[0] for r in skipped] == [
        "JSON-LD block 2 is skipped",
        "JSON-LD block 3 is skipped",
        "JSON-LD block 4 is skipped",
        "JSON-LD block 5 is skipped",
    ]
    # Saving keeps every stored value; nothing turns into null.
    reloaded = DoclingDocument.model_validate_json(doc.model_dump_json())
    assert _json_ld(reloaded) == [{"a": 1}, [2.5]]


@pytest.mark.parametrize("max_json_ld_depth", [64, 1_000_000])
def test_deeply_nested_block_never_fails_the_conversion(
    max_json_ld_depth: int,
) -> None:
    # json.loads raises RecursionError on this input. The default limit skips
    # it before parsing; a limit raised above the input depth still must not
    # fail the conversion.
    deep = "[" * 100_000 + "]" * 100_000

    doc = _convert(
        _page(deep, '{"after": true}'),
        extract_json_ld=True,
        max_json_ld_depth=max_json_ld_depth,
    )

    assert _json_ld(doc) == [{"after": True}]


@pytest.mark.parametrize(
    ("block", "kept"),
    [
        ('{"a": {"b": 1}}', True),
        ('{"a": {"b": {"c": 1}}}', False),
        # Brackets and escaped quotes inside strings do not count.
        ('{"a": {"b": "[[[{{{ \\" [[[ {{{"}}', True),
    ],
)
def test_nesting_depth_limit(block: str, kept: bool) -> None:
    doc = _convert(_page(block), extract_json_ld=True, max_json_ld_depth=2)

    assert (_json_ld(doc) is not None) is kept


def test_oversized_block_is_skipped() -> None:
    small = '{"a": 1}'
    large = '{"a": "' + "x" * 100 + '"}'
    # 49 characters, but 89 bytes in UTF-8: the limit is in bytes.
    multibyte = '{"a": "' + "é" * 40 + '"}'

    doc = _convert(
        _page(large, multibyte, small), extract_json_ld=True, max_json_ld_bytes=64
    )

    assert _json_ld(doc) == [{"a": 1}]


def test_blocks_over_the_page_budget_are_not_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Each block is 8 bytes and under the per-block limit; together they are
    # over the page budget of 20 bytes.
    with caplog.at_level(logging.WARNING):
        doc = _convert(
            _page('{"n": 1}', '{"n": 2}', '{"n": 3}', '{"n": 4}'),
            extract_json_ld=True,
            max_json_ld_bytes=10,
            max_json_ld_total_bytes=20,
        )

    assert _json_ld(doc) == [{"n": 1}, {"n": 2}]
    warnings = [
        r.getMessage() for r in caplog.records if "total limit" in r.getMessage()
    ]
    assert warnings == [
        "JSON-LD blocks from block 3 on are skipped: the page is over the total "
        "limit of 20 bytes."
    ]


def test_blocks_over_the_count_limit_are_not_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        doc = _convert(
            _page('{"n": 1}', '{"n": 2}', '{"n": 3}'),
            extract_json_ld=True,
            max_json_ld_blocks=2,
        )

    assert _json_ld(doc) == [{"n": 1}, {"n": 2}]
    assert any("more than 2 JSON-LD blocks" in r.getMessage() for r in caplog.records)
