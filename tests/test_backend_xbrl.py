# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Test module for the XBRL backend parser.

The data used in this test is in the public domain. It has been downloaded from the
U.S. Securities and Exchange Commission (SEC)'s Electronic Data Gathering, Analysis,
and Retrieval (EDGAR) system.
"""

import os
import shutil
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument, GraphCellLabel, GraphLinkLabel

from docling.backend.xml.xbrl_backend import (
    XBRLDocumentBackend,
    _absolutize_missing_refs,
)
from docling.datamodel.backend_options import XBRLBackendOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult, InputDocument
from docling.document_converter import DocumentConverter, XBRLFormatOption
from docling.exceptions import DocumentLoadError, OperationNotAllowed

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

GENERATE = GEN_TEST_DATA


@pytest.fixture(scope="module")
def xbrl_paths() -> list[tuple[Path, Path]]:
    directory = Path(os.path.dirname(__file__) + "/data/xbrl/sources/")
    xml_files = sorted(
        [
            item
            for item in directory.iterdir()
            if item.is_file() and item.suffix.lower() in {".xml", ".xbrl"}
        ],
        key=lambda p: p.name.lower(),
    )
    taxonomy_dir = sorted(
        [
            item
            for item in directory.iterdir()
            if item.is_dir() and str(item).endswith("-taxonomy")
        ],
        key=lambda p: p.name.lower(),
    )
    assert len(xml_files) == len(taxonomy_dir), (
        "Mismatch in XBRL instance reports and taxonomy directories"
    )

    return list(zip(xml_files, taxonomy_dir))


@pytest.fixture(scope="module")
def documents(xbrl_paths) -> list[tuple[Path, DoclingDocument]]:
    documents: list[tuple[Path, DoclingDocument]] = []
    for report, taxonomy in xbrl_paths:
        gt_path = report.parent.parent / "groundtruth" / report.name

        backend_options = XBRLBackendOptions(enable_local_fetch=True, taxonomy=taxonomy)
        # set enable_remote_fetch to download the necessary external taxonomy files in web cache
        # backend_options = XBRLBackendOptions(enable_local_fetch=True, enable_remote_fetch=True, taxonomy=taxonomy)
        converter = DocumentConverter(
            allowed_formats=[InputFormat.XML_XBRL],
            format_options={
                InputFormat.XML_XBRL: XBRLFormatOption(backend_options=backend_options)
            },
        )
        conv_result: ConversionResult = converter.convert(report)
        doc: DoclingDocument = conv_result.document

        assert doc, f"Failed to convert document from file {report}"
        documents.append((gt_path, doc))

    return documents


def test_e2e_xbrl_conversions(documents):
    for gt_path, doc in documents:
        pred_md: str = doc.export_to_markdown(compact_tables=True)
        assert verify_export(pred_md, str(gt_path) + ".md", generate=GENERATE), (
            "export to md"
        )

        pred_itxt: str = doc._export_to_indented_text(
            max_text_len=70, explicit_tables=False
        )
        assert verify_export(pred_itxt, str(gt_path) + ".itxt", generate=GENERATE), (
            "export to indented-text"
        )

        assert verify_document(doc, str(gt_path) + ".json", GENERATE), "export to json"


def _convert_with_taxonomy(
    report: Path | DocumentStream, taxonomy: Path
) -> DoclingDocument:
    converter = DocumentConverter(
        allowed_formats=[InputFormat.XML_XBRL],
        format_options={
            InputFormat.XML_XBRL: XBRLFormatOption(
                backend_options=XBRLBackendOptions(
                    enable_local_fetch=True, taxonomy=taxonomy
                )
            )
        },
    )
    return converter.convert(report).document


def _fact_rows(doc: DoclingDocument) -> list[tuple[str, str, list[str]]]:
    """Return the key, its concept and the texts of its value cells, for each fact."""
    assert doc.key_value_items, "document has no key_value_items"
    graph = doc.key_value_items[0].graph
    cells = {cell.cell_id: cell for cell in graph.cells}
    targets: dict[int, list[str]] = {}
    for link in graph.links:
        if link.label == GraphLinkLabel.TO_VALUE:
            targets.setdefault(link.source_cell_id, []).append(
                cells[link.target_cell_id].text
            )
    return [
        (cell.text, cell.orig, targets[cell.cell_id])
        for cell in graph.cells
        if cell.cell_id in targets
        and cells[cell.cell_id].label == GraphCellLabel.KEY
        and targets[cell.cell_id][0].startswith("value: ")
    ]


def test_xbrl_keeps_explicit_period_times(tmp_path: Path) -> None:
    """An explicit midnight denotes the start of that day, unlike a date-only instant."""
    report = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrl xmlns="http://www.xbrl.org/2003/instance"
      xmlns:us-gaap="http://fasb.org/us-gaap/2025"
      xmlns:iso4217="http://www.xbrl.org/2003/iso4217"
      xmlns:link="http://www.xbrl.org/2003/linkbase"
      xmlns:xlink="http://www.w3.org/1999/xlink">
      <link:schemaRef xlink:type="simple" xlink:href="mlac-20251231.xsd"/>
      <context id="opening">
        <entity><identifier scheme="https://example.org/entity">demo</identifier></entity>
        <period><instant>2025-01-01T00:00:00Z</instant></period>
      </context>
      <context id="interval">
        <entity><identifier scheme="https://example.org/entity">demo</identifier></entity>
        <period>
          <startDate>2025-02-03T10:00:00+08:00</startDate>
          <endDate>2025-02-03T16:00:00+08:00</endDate>
        </period>
      </context>
      <unit id="usd"><measure>iso4217:USD</measure></unit>
      <us-gaap:Assets contextRef="opening" unitRef="usd" decimals="0">301</us-gaap:Assets>
      <us-gaap:NetIncomeLoss contextRef="interval" unitRef="usd" decimals="0">302</us-gaap:NetIncomeLoss>
    </xbrl>"""
    document = _convert_with_taxonomy(
        DocumentStream(name="times.xml", stream=BytesIO(report)),
        Path(__file__).parent / "data/xbrl/sources/mlac-taxonomy",
    )
    saved = tmp_path / "times.json"
    document.save_as_json(saved)
    for doc in (document, DoclingDocument.load_from_json(saved)):
        periods = {concept: values[1] for _, concept, values in _fact_rows(doc)}
        assert periods == {
            "us-gaap:Assets": "period: 2025-01-01T00:00:00Z",
            "us-gaap:NetIncomeLoss": "period: 2025-02-03T10:00:00+08:00 - 2025-02-03T16:00:00+08:00",
        }


def test_mlac_share_class_dimension_survives_json(tmp_path: Path) -> None:
    """Keep the real filing's share-class member on its complete numeric fact."""
    sources = Path(__file__).parent / "data" / "xbrl" / "sources"
    document = _convert_with_taxonomy(
        sources / "mlac-20251231.xml", sources / "mlac-taxonomy"
    )
    saved = tmp_path / "mlac.json"
    document.save_as_json(saved)
    concept = "us-gaap:CommonStockSharesOutstanding"
    metadata = [
        "value: 805000",
        "period: 2025-12-31",
        "currency: shares",
        "decimals: INF",
    ]
    # Source context c9 expands both QNames through the filing's us-gaap binding.
    dimension = (
        "dimension: {http://fasb.org/us-gaap/2025}StatementClassOfStockAxis = "
        "{http://fasb.org/us-gaap/2025}CommonClassAMember"
    )
    for doc in (document, DoclingDocument.load_from_json(saved)):
        rows = [
            row
            for row in _fact_rows(doc)
            if row[1] == concept and row[2][:4] == metadata
        ]
        assert len(rows) == 1
        assert rows[0][2] == [*metadata, dimension]

        graph = doc.key_value_items[0].graph
        cells = {cell.cell_id: cell for cell in graph.cells}
        links = [link for link in graph.links if link.label == GraphLinkLabel.TO_VALUE]
        owners = [
            cell
            for cell in graph.cells
            if cell.label == GraphCellLabel.KEY
            and cell.orig == concept
            and [
                cells[link.target_cell_id].text
                for link in links
                if link.source_cell_id == cell.cell_id
            ]
            == rows[0][2]
        ]
        assert len(owners) == 1
        dimensions = [
            cells[link.target_cell_id]
            for link in links
            if link.source_cell_id == owners[0].cell_id
            and cells[link.target_cell_id].orig == "dimension"
        ]
        assert len(dimensions) == 1
        member = dimensions[0]
        assert member.label == GraphCellLabel.VALUE and member.text == dimension
        assert [
            link.source_cell_id
            for link in links
            if link.target_cell_id == member.cell_id
        ] == [owners[0].cell_id]


def test_text_blocks_do_not_reindex_earlier_disclosures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the actual concatenation path and count visits to the filing title."""
    sources = Path(__file__).parent / "data" / "xbrl" / "sources"
    concatenate = DoclingDocument.concatenate
    visits = 0

    def track(docs: list[DoclingDocument]) -> DoclingDocument:
        nonlocal visits
        visits += sum(doc.name.startswith("mlac-20251231") for doc in docs)
        return concatenate(docs=docs)

    monkeypatch.setattr(DoclingDocument, "concatenate", staticmethod(track))
    doc = _convert_with_taxonomy(
        sources / "mlac-20251231.xml", sources / "mlac-taxonomy"
    )
    assert doc.name == "mlac-20251231"
    assert len(_fact_rows(doc)) == 319
    assert "cybersecurity" in doc.export_to_markdown().lower()
    assert visits <= 1


def test_ixbrl_report_keeps_html_text_and_facts_of_xbrl_instance():
    """The iXBRL report converts as its HTML text plus the facts of the filing.

    `mlac-20251231.htm` is the inline XBRL report of the filing whose XBRL
    instance is `sources/mlac-20251231.xml`. The facts are the same. Only the
    values that need an inline transformation that Arelle does not implement
    (`ixt-sec:numwordsen`, "one") differ. The text that is not tagged as a fact,
    such as the risk factors, is only in the iXBRL report.
    """
    data_dir = Path(__file__).parent / "data" / "xbrl"
    taxonomy = data_dir / "sources" / "mlac-taxonomy"

    xbrl_doc = _convert_with_taxonomy(
        data_dir / "sources" / "mlac-20251231.xml", taxonomy
    )
    ixbrl_doc = _convert_with_taxonomy(
        data_dir / "ixbrl" / "mlac-20251231.htm", taxonomy
    )

    assert "Item 1A. Risk Factors" in ixbrl_doc.export_to_markdown()
    assert "Item 1A. Risk Factors" not in xbrl_doc.export_to_markdown()

    xbrl_rows = _fact_rows(xbrl_doc)
    ixbrl_rows = _fact_rows(ixbrl_doc)
    assert len(ixbrl_rows) == len(xbrl_rows) == 319
    assert [row[:2] for row in ixbrl_rows] == [row[:2] for row in xbrl_rows]
    differences = [
        (xbrl_row[1], xbrl_row[2][0], ixbrl_row[2][0])
        for xbrl_row, ixbrl_row in zip(xbrl_rows, ixbrl_rows)
        if xbrl_row != ixbrl_row
    ]
    assert [(concept, xbrl) for concept, xbrl, _ in differences] == [
        ("us-gaap:StockIssuedDuringPeriodSharesConversionOfUnits", "value: 1"),
        ("mlac:NumberOfOrdinaryShares", "value: 1"),
        ("us-gaap:NumberOfReportableSegments", "value: 1"),
    ]
    assert {ixbrl for _, _, ixbrl in differences} == {"value: (ixTransformValueError)"}

    entity_float = next(row for row in ixbrl_rows if row[1] == "dei:EntityPublicFloat")
    assert entity_float == (
        "EntityPublicFloat",
        "dei:EntityPublicFloat",
        ["value: 239160600", "period: 2025-06-30", "currency: USD", "decimals: 0"],
    )


def test_ixbrl_custom_transform_is_local_to_the_converter():
    """Resolve the three SEC number words, even with a different prefix."""
    root = Path(__file__).parent / "data" / "xbrl"
    taxonomy = root / "sources" / "mlac-taxonomy"
    report = root / "ixbrl" / "mlac-20251231.htm"
    namespace = "http://www.sec.gov/inlineXBRL/transformation/2015-08-31"
    options = XBRLBackendOptions(
        enable_local_fetch=True,
        taxonomy=taxonomy,
        inline_transforms={(namespace, "numwordsen"): {"one": "1"}.__getitem__},
    )
    fmt = XBRLFormatOption(backend_options=options)
    converter = DocumentConverter(
        allowed_formats=[InputFormat.XML_XBRL],
        format_options={InputFormat.XML_XBRL: fmt},
    )
    expected = _fact_rows(
        _convert_with_taxonomy(root / "sources" / "mlac-20251231.xml", taxonomy)
    )
    assert len(expected) == 319
    data = (
        report.read_bytes()
        .replace(b"ixt-sec:", b"other:")
        .replace(b"xmlns:ixt-sec=", b"xmlns:other=")
    )
    stream = DocumentStream(name=report.name, stream=BytesIO(data))
    doc = converter.convert(stream).document
    assert _fact_rows(doc) == expected
    assert (
        _fact_rows(DoclingDocument.model_validate_json(doc.model_dump_json()))
        == expected
    )

    other = DocumentStream(
        name=report.name,
        stream=BytesIO(data.replace(namespace.encode(), b"urn:other")),
    )
    for actual in (
        converter.convert(other).document,
        _convert_with_taxonomy(report, taxonomy),
    ):
        assert (
            sum(
                values[0] == "value: (ixTransformValueError)"
                for _, _, values in _fact_rows(actual)
            )
            == 3
        )


def test_xbrl_format_option_keeps_python_transforms_for_url():
    key = ("urn:example", "upper")
    options = XBRLBackendOptions(inline_transforms={key: str.upper})
    fmt = XBRLFormatOption(backend_options=options)
    resolved = fmt.backend_options_for_input("https://www.sec.gov/report.htm")
    assert resolved is not None
    assert str(resolved.source_uri) == "https://www.sec.gov/report.htm"
    assert resolved.inline_transforms[key] is str.upper
    assert "inline_transforms" not in resolved.model_dump_json()
    assert (
        "inline_transforms" not in XBRLBackendOptions.model_json_schema()["properties"]
    )


def test_ixbrl_warns_when_taxonomy_is_not_found(tmp_path, caplog, no_taxonomy_packages):
    """A package without the extension taxonomy leaves the facts unresolved.

    The package maps every ``https://`` URL to its own files. The extension
    taxonomy of the report is not among them, and it is not fetched remotely.
    """
    data_dir = Path(__file__).parent / "data" / "xbrl"
    shutil.copy(
        data_dir / "sources" / "mlac-taxonomy" / "taxonomy_package.zip", tmp_path
    )

    with caplog.at_level("WARNING", logger="docling.backend.xml.xbrl_backend"):
        doc = _convert_with_taxonomy(data_dir / "ixbrl" / "mlac-20251231.htm", tmp_path)

    assert not doc.key_value_items
    assert "Item 1A. Risk Factors" in doc.export_to_markdown()
    assert "480 of 480 facts could not be linked to a concept" in caplog.text


def test_ixbrl_report_converts_as_html_without_fetch_options(caplog):
    """With the default options, the taxonomy cannot load, and the HTML text stays."""
    report = Path(__file__).parent / "data" / "xbrl" / "ixbrl" / "mlac-20251231.htm"

    with caplog.at_level("WARNING", logger="docling.backend.xml.xbrl_backend"):
        result = DocumentConverter().convert(report)

    assert result.input.format == InputFormat.XML_XBRL
    assert result.status == ConversionStatus.SUCCESS
    assert not result.document.key_value_items
    assert "Item 1A. Risk Factors" in result.document.export_to_markdown()
    assert "converted as HTML, without its XBRL facts" in caplog.text


def test_multi_entity_facts_retain_scheme_and_identifier(tmp_path: Path) -> None:
    """Two schemes can assign the same number to different reporting entities."""
    sources = Path(__file__).parent / "data" / "xbrl" / "sources"
    contexts = "".join(
        f'<context id="c{i}"><entity><identifier scheme="urn:registry:{registry}">'
        f"{number}</identifier></entity><period><instant>2025-12-31</instant></period></context>"
        for i, (registry, number) in enumerate(
            [("a", "007"), ("b", "007"), ("a", "008")]
        )
    )
    facts = "".join(
        f'<us-gaap:Assets contextRef="c{i}" unitRef="usd" decimals="0">100</us-gaap:Assets>'
        for i in (2, 0, 1)
    )
    report = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<xbrl xmlns="http://www.xbrl.org/2003/instance" '
        'xmlns:us-gaap="http://fasb.org/us-gaap/2025" '
        'xmlns:iso4217="http://www.xbrl.org/2003/iso4217" '
        'xmlns:link="http://www.xbrl.org/2003/linkbase" '
        'xmlns:xlink="http://www.w3.org/1999/xlink">'
        '<link:schemaRef xlink:href="mlac-20251231.xsd" xlink:type="simple"/>'
        f'{contexts}<unit id="usd"><measure>iso4217:USD</measure></unit>{facts}</xbrl>'
    )
    doc = _convert_with_taxonomy(
        DocumentStream(name="entities.xml", stream=BytesIO(report.encode())),
        sources / "mlac-taxonomy",
    )
    saved = tmp_path / "entities.json"
    doc.save_as_json(saved)
    for result in (doc, DoclingDocument.load_from_json(saved)):
        rows = [
            values
            for _, concept, values in _fact_rows(result)
            if concept == "us-gaap:Assets"
        ]
        assert rows == [
            [
                "value: 100",
                "period: 2025-12-31",
                "currency: USD",
                "decimals: 0",
                f"entity: {entity}",
            ]
            for entity in (
                "{urn:registry:a}008",
                "{urn:registry:a}007",
                "{urn:registry:b}007",
            )
        ]


def test_xbrl_divide_unit_keeps_denominator(documents):
    """A fact measured in a divide unit must report both of its measures.

    XBRL 2.1 (sections 4.8.3-4.8.4) defines a ``<divide>`` unit as the ratio of its
    numerator and denominator measures. In ``grve_10q_htm.xml`` the per-share facts
    use the unit ``USDPShares`` (``iso4217:USD`` divided by ``shares``), which must
    not be reported as a plain ``USD`` amount.
    """
    name = "grve_10q_htm.xml"
    doc = next(item[1] for item in documents if item[0].name == name)

    unit_texts: dict[str, set[str]] = {}
    for kv_item in doc.key_value_items:
        cells = {cell.cell_id: cell for cell in kv_item.graph.cells}
        for link in kv_item.graph.links:
            target = cells[link.target_cell_id]
            if target.orig == "unit":
                concept = cells[link.source_cell_id].orig
                unit_texts.setdefault(concept, set()).add(target.text)

    for concept in (
        "us-gaap:EarningsPerShareDiluted",
        "us-gaap:CommonStockParOrStatedValuePerShare",
        "us-gaap:PreferredStockParOrStatedValuePerShare",
    ):
        assert unit_texts.get(concept) == {"currency: USD / shares"}, concept
    assert unit_texts.get("us-gaap:Assets") == {"currency: USD"}


def test_xbrl_source_uri_rejects_credentials():
    with pytest.raises(ValueError):
        XBRLBackendOptions(source_uri="https://user:pass@www.sec.gov/report.htm")


def test_xbrl_format_option_does_not_keep_url_with_credentials():
    option = XBRLFormatOption(
        backend_options=XBRLBackendOptions(enable_remote_fetch=True)
    )

    options = option.backend_options_for_input(
        "https://user:pass@www.sec.gov/Archives/report.htm"
    )

    assert options is not None
    assert options.source_uri is None


def test_xbrl_source_uri_does_not_bypass_fetch_policy(
    no_taxonomy_packages, local_server
):
    """A `source_uri` on a non-public host must not be fetched from."""
    base_url, requests = local_server
    stream = _instance_with_schema_ref("relative.xsd")

    message = _load_refused(
        stream,
        XBRLBackendOptions(
            enable_remote_fetch=True, source_uri=f"{base_url}/dir/report.xbrl"
        ),
    )

    assert f"{base_url}/dir/relative.xsd" in message
    assert "restricted IP address" in message
    assert requests == []


def test_xbrl_source_uri_resolves_relative_references(
    no_taxonomy_packages, local_server
):
    """Missing relative references stay on the origin of `source_uri`."""
    base_url, requests = local_server

    message = _load_refused(
        _instance_with_schema_ref(
            "relative.xsd",
            "/absolute.xsd",
            "../parent.xsd",
            "a&amp;b.xsd",
            "a&quot; onload=&quot;x.xsd",
        ),
        XBRLBackendOptions(
            enable_remote_fetch=True, source_uri=f"{base_url}/dir/report.xbrl"
        ),
    )

    for url in (
        f"{base_url}/dir/relative.xsd",
        f"{base_url}/absolute.xsd",
        f"{base_url}/parent.xsd",
        f"{base_url}/dir/a&b.xsd",
        f"{base_url}/dir/a%22%20onload=%22x.xsd",
    ):
        assert f"{url} (Access to restricted IP address" in message
    assert requests == []


def test_xbrl_source_uri_does_not_rewrite_other_origins(
    no_taxonomy_packages, local_server
):
    base_url, _ = local_server

    message = _load_refused(
        _instance_with_schema_ref("//other.example/x.xsd"),
        XBRLBackendOptions(
            enable_remote_fetch=True, source_uri=f"{base_url}/dir/report.xbrl"
        ),
    )

    assert "fetch options: //other.example/x.xsd (" in message


def test_xbrl_source_uri_keeps_malformed_references(tmp_path):
    content = (
        b'<link:schemaRef xlink:href="http://[broken/x.xsd"/>'
        b'<link:linkbaseRef xlink:href="relative.xml"/>'
    )

    result = _absolutize_missing_refs(
        content, tmp_path, "https://example.com/reports/report.xbrl"
    )

    assert result == (
        b'<link:schemaRef xlink:href="http://[broken/x.xsd"/>'
        b'<link:linkbaseRef xlink:href="https://example.com/reports/relative.xml"/>'
    )


def test_xbrl_source_uri_keeps_local_taxonomy_files(
    no_taxonomy_packages, local_server, tmp_path
):
    """A reference found in the `taxonomy` folder is loaded from there."""
    base_url, requests = local_server
    (tmp_path / "local.xsd").write_text(
        '<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"/>'
    )
    stream = _instance_with_schema_ref("local.xsd")
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.XML_XBRL,
        backend=XBRLDocumentBackend,
        filename="instance.xbrl",
    )
    options = XBRLBackendOptions(
        enable_local_fetch=True,
        enable_remote_fetch=True,
        source_uri=f"{base_url}/dir/report.xbrl",
        taxonomy=tmp_path,
    )

    backend = XBRLDocumentBackend(in_doc, stream, options)
    backend.unload()

    assert requests == []


def test_xbrl_conversion_does_not_keep_taxonomy_packages(
    no_taxonomy_packages, tmp_path
):
    """The taxonomy package of one conversion does not affect the next one."""
    sources = Path(__file__).parent / "data" / "xbrl" / "sources"
    extension_only = tmp_path / "mlac-taxonomy"
    shutil.copytree(
        sources / "mlac-taxonomy",
        extension_only,
        ignore=shutil.ignore_patterns("*.zip"),
    )

    def count_cells(report: str, taxonomy: Path) -> int:
        converter = DocumentConverter(
            allowed_formats=[InputFormat.XML_XBRL],
            format_options={
                InputFormat.XML_XBRL: XBRLFormatOption(
                    backend_options=XBRLBackendOptions(
                        enable_local_fetch=True, taxonomy=taxonomy
                    )
                )
            },
        )
        doc = converter.convert(sources / report).document
        return len(doc.key_value_items[0].graph.cells)

    expected = count_cells("mlac-20251231.xml", extension_only)
    count_cells("grve_10q_htm.xml", sources / "grve-taxonomy")

    assert expected > 0
    assert count_cells("mlac-20251231.xml", extension_only) == expected


_SOURCE_URL = "https://www.sec.gov/Archives/edgar/data/1/2/report-20260930.htm"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (_SOURCE_URL, _SOURCE_URL),
        (Path("report.htm"), None),
        ("local/report.htm", None),
        (DocumentStream(name="report.htm", stream=BytesIO(b"")), None),
    ],
)
def test_xbrl_format_option_keeps_remote_source_uri(source, expected):
    option = XBRLFormatOption(
        backend_options=XBRLBackendOptions(enable_remote_fetch=True)
    )

    options = option.backend_options_for_input(source)

    assert options is not None
    assert (str(options.source_uri) if options.source_uri else None) == expected
    assert options.enable_remote_fetch


def _instance_with_schema_ref(*hrefs: str) -> BytesIO:
    refs = "".join(
        f'<link:schemaRef xlink:type="simple" xlink:href="{href}"/>' for href in hrefs
    )
    return BytesIO(
        (
            '<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"'
            ' xmlns:link="http://www.xbrl.org/2003/linkbase"'
            ' xmlns:xlink="http://www.w3.org/1999/xlink">'
            f"{refs}</xbrli:xbrl>"
        ).encode()
    )


def _load_refused(stream: BytesIO, options: XBRLBackendOptions) -> str:
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.XML_XBRL,
        backend=XBRLDocumentBackend,
        filename="instance.xbrl",
    )
    with pytest.raises(DocumentLoadError) as exc_info:
        XBRLDocumentBackend(in_doc, stream, options)
    cause = exc_info.value.__cause__
    assert isinstance(cause, OperationNotAllowed)
    return str(cause)


@pytest.fixture
def no_taxonomy_packages() -> None:
    """Drop the taxonomy packages that earlier loads registered.

    Arelle keeps the packages and their URL mappings in a process-wide registry.
    The packages of the test data map every http(s) URL to their own files.
    """
    from arelle import PackageManager  # type: ignore

    PackageManager.reset()


@pytest.mark.parametrize("source_uri", [None, "https://example.com/dir/report.xbrl"])
def test_xbrl_remote_fetch_refuses_malformed_url(no_taxonomy_packages, source_uri):
    url = "http://[broken/x.xsd"

    message = _load_refused(
        _instance_with_schema_ref(url),
        XBRLBackendOptions(enable_remote_fetch=True, source_uri=source_uri),
    )

    assert f"{url} (Malformed URL)" in message


@pytest.fixture
def local_server() -> Iterator[tuple[str, list[str]]]:
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            body = b'<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"/>'
            self.send_response(200)
            self.send_header("Content-Type", "application/xml")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()


def test_xbrl_remote_fetch_refuses_non_public_address(
    no_taxonomy_packages, local_server
):
    base_url, requests = local_server
    url = f"{base_url}/x.xsd"

    message = _load_refused(
        _instance_with_schema_ref(url),
        XBRLBackendOptions(enable_remote_fetch=True),
    )

    assert url in message
    assert "restricted IP address" in message
    assert requests == []


def test_xbrl_file_reference_needs_local_fetch(no_taxonomy_packages, tmp_path):
    schema = tmp_path / "local.xsd"
    schema.write_text('<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"/>')

    message = _load_refused(
        _instance_with_schema_ref(schema.as_uri()),
        XBRLBackendOptions(enable_remote_fetch=True, enable_local_fetch=False),
    )

    assert "enable_local_fetch=True" in message


def _offline_web_cache(cache_dir: Path):
    from arelle.Cntlr import Cntlr  # type: ignore

    from docling.backend.xml.xbrl_web_cache import FetchPolicyWebCache

    web_cache = FetchPolicyWebCache(
        Cntlr(),
        enable_local_fetch=False,
        enable_remote_fetch=False,
        local_roots=[],
    )
    web_cache.cacheDir = str(cache_dir)
    return web_cache


@pytest.mark.parametrize(
    ("url", "base"),
    [
        ("http://example.com/../../../outside.xsd", None),
        ("http://../../outside.xsd", None),
        ("http://example.com/%2e%2e/%2e%2e/%2e%2e/outside.xsd", None),
        ("http://example.com/..%5c..%5c..%5coutside.xsd", None),
        ("https://user@../../outside.xsd", None),
        ("../../../../outside.xsd", "http://example.com/a.xsd"),
    ],
)
def test_xbrl_web_cache_keeps_files_inside_cache_dir(tmp_path, url, base):
    outside = tmp_path / "outside.xsd"
    outside.write_text('<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"/>')
    web_cache = _offline_web_cache(tmp_path / "cache")

    assert web_cache.getfilename(url, base) is None
    assert len(web_cache.refused) == 1
    assert "not allowed in the web cache" in web_cache.refused[0]
    assert sorted(tmp_path.iterdir()) == [outside]


def test_xbrl_web_cache_maps_url_inside_cache_dir(tmp_path):
    cache_dir = tmp_path / "cache"
    web_cache = _offline_web_cache(cache_dir)

    filename = web_cache.getfilename(
        "../common/types.xsd", "https://example.com/taxonomy/2024/entry.xsd"
    )

    assert filename == str(
        cache_dir / "https" / "example.com" / "taxonomy" / "common" / "types.xsd"
    )
    assert web_cache.refused == []
