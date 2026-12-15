# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Synthetic, offline reports for numeric fact dimensions."""

import shutil
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import pytest
from arelle import Cntlr, PackageManager, Validate
from arelle.ModelFormulaObject import FormulaOptions
from docling_core.types.doc import DoclingDocument, GraphCellLabel, GraphLinkLabel
from lxml import etree

from docling.backend.xml.xbrl_web_cache import FetchPolicyWebCache
from docling.datamodel.base_models import DocumentStream
from tests.test_backend_xbrl import _convert_with_taxonomy, _fact_rows


@pytest.fixture(params=["xbrl", "ixbrl"])
def dimensional_report(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[Path, Path]:
    taxonomy = tmp_path / "taxonomy"
    taxonomy.mkdir()
    shutil.copy(
        Path(__file__).parent / "data/xbrl/sources/mlac-taxonomy/taxonomy_package.zip",
        taxonomy,
    )
    (taxonomy / "dimensions.xsd").write_text(
        """<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
 xmlns:xbrli="http://www.xbrl.org/2003/instance"
 xmlns:xbrldt="http://xbrl.org/2005/xbrldt" xmlns:d="urn:docling:dimensions"
 targetNamespace="urn:docling:dimensions" elementFormDefault="qualified">
 <xs:import namespace="http://www.xbrl.org/2003/instance" schemaLocation="http://www.xbrl.org/2003/xbrl-instance-2003-12-31.xsd"/>
 <xs:import namespace="http://xbrl.org/2005/xbrldt" schemaLocation="http://www.xbrl.org/2005/xbrldt-2005.xsd"/>
 <xs:element name="Revenue" id="Revenue" type="xbrli:monetaryItemType" substitutionGroup="xbrli:item" xbrli:periodType="instant" nillable="true"/>
 <xs:element name="RegionAxis" id="RegionAxis" type="xbrli:stringItemType" substitutionGroup="xbrldt:dimensionItem" xbrli:periodType="duration" abstract="true"/>
 <xs:element name="ChannelAxis" id="ChannelAxis" type="xbrli:stringItemType" substitutionGroup="xbrldt:dimensionItem" xbrli:periodType="duration" abstract="true"/>
 <xs:element name="North" id="North" type="xbrli:stringItemType" substitutionGroup="xbrli:item" xbrli:periodType="duration" abstract="true"/>
 <xs:element name="South" id="South" type="xbrli:stringItemType" substitutionGroup="xbrli:item" xbrli:periodType="duration" abstract="true"/>
 <xs:element name="Retail" id="Retail" type="xbrli:stringItemType" substitutionGroup="xbrli:item" xbrli:periodType="duration" abstract="true"/>
 <xs:element name="Code" id="Code" type="xs:string"/>
 <xs:element name="CodeAxis" id="CodeAxis" type="xbrli:stringItemType" substitutionGroup="xbrldt:dimensionItem" xbrli:periodType="duration" abstract="true" xbrldt:typedDomainRef="#Code"/>
 <xs:element name="Address" id="Address"><xs:complexType><xs:sequence>
 <xs:element name="City" type="xs:string"/>
 </xs:sequence><xs:attribute name="code" type="xs:string" use="required"/><xs:anyAttribute namespace="##other" processContents="lax"/></xs:complexType></xs:element>
 <xs:element name="AddressAxis" id="AddressAxis" type="xbrli:stringItemType" substitutionGroup="xbrldt:dimensionItem" xbrli:periodType="duration" abstract="true" xbrldt:typedDomainRef="#Address"/>
</xs:schema>""",
        encoding="utf-8",
    )
    contexts = []
    for context_id, container, members in (
        (
            "north",
            "segment",
            '<xbrldi:explicitMember dimension="d:RegionAxis">d:North</xbrldi:explicitMember><xbrldi:explicitMember dimension="d:ChannelAxis">d:Retail</xbrldi:explicitMember>',
        ),
        (
            "south",
            "scenario",
            '<xbrldi:explicitMember dimension="d:RegionAxis">d:South</xbrldi:explicitMember><xbrldi:explicitMember dimension="d:ChannelAxis">d:Retail</xbrldi:explicitMember>',
        ),
        ("plain", "segment", ""),
        (
            "simple",
            "segment",
            '<xbrldi:typedMember dimension="d:CodeAxis"><d:Code>North</d:Code></xbrldi:typedMember>',
        ),
        (
            "complex",
            "scenario",
            '<xbrldi:typedMember dimension="d:AddressAxis"><d:Address xmlns:a="urn:docling:attributes" a:zone="domestic" code="N"><d:City>North</d:City></d:Address></xbrldi:typedMember>',
        ),
        (
            "simple_south",
            "scenario",
            '<xbrldi:typedMember dimension="d:CodeAxis"><d:Code>South</d:Code></xbrldi:typedMember>',
        ),
        (
            "complex_south",
            "segment",
            '<xbrldi:typedMember dimension="d:AddressAxis"><d:Address xmlns:a="urn:docling:attributes" a:zone="domestic" code="S"><d:City>North</d:City></d:Address></xbrldi:typedMember>',
        ),
    ):
        dimension_xml = f"<{container}>{members}</{container}>" if members else ""
        contexts.append(
            f'<context id="{context_id}"><entity><identifier scheme="https://example.org/entity">synthetic</identifier>'
            + (dimension_xml if container == "segment" else "")
            + "</entity><period><instant>2026-01-01</instant></period>"
            + (dimension_xml if container == "scenario" else "")
            + "</context>"
        )
    report = tmp_path / "dimensions.xbrl"
    report.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi" xmlns:d="urn:docling:dimensions" xmlns:link="http://www.xbrl.org/2003/linkbase" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:iso4217="http://www.xbrl.org/2003/iso4217">'
        '<link:schemaRef xlink:type="simple" xlink:href="dimensions.xsd"/>'
        + "".join(contexts)
        + '<unit id="usd"><measure>iso4217:USD</measure></unit>'
        + "".join(
            f'<d:Revenue contextRef="{c}" unitRef="usd" decimals="0">123</d:Revenue>'
            for c in (
                "north",
                "south",
                "plain",
                "simple",
                "complex",
                "simple_south",
                "complex_south",
            )
        )
        + "</xbrl>",
        encoding="utf-8",
    )
    if request.param == "ixbrl":
        parser = etree.XMLParser(
            resolve_entities=False, load_dtd=False, no_network=True
        )
        instance = etree.fromstring(report.read_bytes(), parser)
        ix = "http://www.xbrl.org/2013/inlineXBRL"
        xhtml = "http://www.w3.org/1999/xhtml"
        html = etree.Element(
            f"{{{xhtml}}}html",
            nsmap={
                **instance.nsmap,
                None: xhtml,
                "xbrli": instance.nsmap[None],
                "ix": ix,
            },
        )
        head = etree.SubElement(html, f"{{{xhtml}}}head")
        etree.SubElement(head, f"{{{xhtml}}}title").text = "Synthetic dimensions"
        body = etree.SubElement(html, f"{{{xhtml}}}body")
        hidden = etree.SubElement(body, f"{{{xhtml}}}div", style="display:none")
        header = etree.SubElement(hidden, f"{{{ix}}}header")
        references = etree.SubElement(header, f"{{{ix}}}references")
        resources = etree.SubElement(header, f"{{{ix}}}resources")
        for child in instance:
            if etree.QName(child).localname == "schemaRef":
                references.append(child)
            elif etree.QName(child).localname in {"context", "unit"}:
                resources.append(child)
            else:
                fact = etree.SubElement(
                    body, f"{{{ix}}}nonFraction", name="d:Revenue", **dict(child.attrib)
                )
                fact.text = child.text
        report = tmp_path / "dimensions.xhtml"
        report.write_bytes(etree.tostring(html, xml_declaration=True, encoding="UTF-8"))
    return report, taxonomy


def _assert_valid_dimensions(report: Path, taxonomy: Path) -> None:
    # Match the backend's offline package and fetch policy, but run the validator too.
    for schema in taxonomy.glob("*.xsd"):
        shutil.copy(schema, report.parent)
    PackageManager.reset()
    controller = Cntlr.Cntlr(logFileName="logToBuffer")
    controller.modelManager.formulaOptions = FormulaOptions()
    controller.webCache = FetchPolicyWebCache(
        controller,
        enable_local_fetch=True,
        enable_remote_fetch=False,
        local_roots=[report.parent],
    )
    model = controller.modelManager.load(
        str(report), taxonomyPackages=[str(taxonomy / "taxonomy_package.zip")]
    )
    try:
        Validate.validate(model)
        assert controller.webCache.refused == []
        assert model.errors == [], controller.logHandler.getXml()
        assert len(model.facts) == 7
    finally:
        model.close()
        controller.close()
        PackageManager.reset()


def test_synthetic_dimensions_are_valid(dimensional_report: tuple[Path, Path]) -> None:
    _assert_valid_dimensions(*dimensional_report)


@pytest.fixture(params=["path", "stream"])
def converted_dimensions(
    dimensional_report: tuple[Path, Path],
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> tuple[DoclingDocument, DoclingDocument]:
    report, taxonomy = dimensional_report
    source = (
        report
        if request.param == "path"
        else DocumentStream(name=report.name, stream=BytesIO(report.read_bytes()))
    )
    doc = _convert_with_taxonomy(source, taxonomy)
    saved = tmp_path / "converted.json"
    doc.save_as_json(saved)
    return doc, DoclingDocument.load_from_json(saved)


def test_explicit_dimensions_stay_on_their_own_fact(
    converted_dimensions: tuple[DoclingDocument, DoclingDocument],
) -> None:
    for doc in converted_dimensions:
        rows = _fact_rows(doc)
        assert len(rows) == 7
        assert {row[1] for row in rows} == {"d:Revenue"}
        assert all(
            row[2][:4]
            == ["value: 123", "period: 2026-01-01", "currency: USD", "decimals: 0"]
            for row in rows
        )
        assert rows[0][2][4:] == [
            "dimension: {urn:docling:dimensions}RegionAxis = {urn:docling:dimensions}North",
            "dimension: {urn:docling:dimensions}ChannelAxis = {urn:docling:dimensions}Retail",
        ]
        assert rows[1][2][4:] == [
            "dimension: {urn:docling:dimensions}RegionAxis = {urn:docling:dimensions}South",
            "dimension: {urn:docling:dimensions}ChannelAxis = {urn:docling:dimensions}Retail",
        ]
        assert rows[2][2][4:] == []
        graph = doc.key_value_items[0].graph
        keys = {
            link.source_cell_id
            for link in graph.links
            if link.label == GraphLinkLabel.TO_VALUE
        }
        assert len(keys) == 7
        # Every metadata VALUE belongs to exactly one numeric fact KEY.
        targets = [
            link.target_cell_id
            for link in graph.links
            if link.label == GraphLinkLabel.TO_VALUE
        ]
        assert len(targets) == len(set(targets))
        cells = {cell.cell_id: cell for cell in graph.cells}
        assert all(cells[key].label == GraphCellLabel.KEY for key in keys)
        assert all(cells[target].label == GraphCellLabel.VALUE for target in targets)
        assert all(
            cell.orig == "dimension"
            for cell in graph.cells
            if cell.text.startswith("dimension: ")
        )


def test_typed_dimensions_keep_xml_structure(
    converted_dimensions: tuple[DoclingDocument, DoclingDocument],
) -> None:
    for doc in converted_dimensions:
        rows = _fact_rows(doc)
        for index, expected in ((3, "North"), (5, "South")):
            assert len(rows[index][2][4:]) == 1
            simple = ElementTree.fromstring(
                rows[index][2][4].removeprefix(
                    "dimension: {urn:docling:dimensions}CodeAxis = "
                )
            )
            assert simple.tag == "{urn:docling:dimensions}Code"
            assert simple.text == expected
        for index, code in ((4, "N"), (6, "S")):
            assert len(rows[index][2][4:]) == 1
            complex_member = ElementTree.fromstring(
                rows[index][2][4].removeprefix(
                    "dimension: {urn:docling:dimensions}AddressAxis = "
                )
            )
            assert complex_member.tag == "{urn:docling:dimensions}Address"
            assert complex_member.attrib == {
                "code": code,
                "{urn:docling:attributes}zone": "domestic",
            }
            assert [(child.tag, child.text) for child in complex_member] == [
                ("{urn:docling:dimensions}City", "North")
            ]
        assert rows[4][2][4] != rows[6][2][4]


def test_unresolved_explicit_member_does_not_invent_dimensions(
    dimensional_report: tuple[Path, Path],
) -> None:
    report, taxonomy = dimensional_report
    report.write_bytes(report.read_bytes().replace(b">d:North<", b">undefined:North<"))
    rows = _fact_rows(_convert_with_taxonomy(report, taxonomy))
    assert len(rows) == 7
    # Arelle leaves memberQname as None for the undeclared prefix. Do not
    # dereference it or invent a dimension, and keep the other reported axis.
    assert rows[0][2][4:] == [
        "dimension: {urn:docling:dimensions}ChannelAxis = {urn:docling:dimensions}Retail"
    ]
    assert rows[1][2][4:] == [
        "dimension: {urn:docling:dimensions}RegionAxis = {urn:docling:dimensions}South",
        "dimension: {urn:docling:dimensions}ChannelAxis = {urn:docling:dimensions}Retail",
    ]


@pytest.mark.parametrize(
    ("original", "replacement", "index", "period"),
    [
        (b'contextRef="plain"', b'contextRef="missing"', 2, ""),
        (b"<d:Code>North</d:Code>", b"", 3, "period: 2026-01-01"),
    ],
)
def test_incomplete_context_does_not_leak_dimensions(
    dimensional_report: tuple[Path, Path],
    *,
    original: bytes,
    replacement: bytes,
    index: int,
    period: str,
) -> None:
    report, taxonomy = dimensional_report
    report.write_bytes(report.read_bytes().replace(original, replacement))
    rows = _fact_rows(_convert_with_taxonomy(report, taxonomy))
    assert len(rows) == 7
    assert rows[index][2] == ["value: 123", period, "currency: USD", "decimals: 0"]
    assert rows[1][2][4:] == [
        "dimension: {urn:docling:dimensions}RegionAxis = {urn:docling:dimensions}South",
        "dimension: {urn:docling:dimensions}ChannelAxis = {urn:docling:dimensions}Retail",
    ]


@pytest.fixture
def date_text_report(dimensional_report: tuple[Path, Path]) -> tuple[Path, Path]:
    report, taxonomy = dimensional_report
    schema = taxonomy / "dimensions.xsd"
    # Both xs:date and xs:string derive from anySimpleType, so xsi:type can
    # distinguish equal lexical values on the same typed dimension legally.
    schema.write_text(
        schema.read_text(encoding="utf-8").replace(
            'name="Code" id="Code" type="xs:string"',
            'name="Code" id="Code" type="xs:anySimpleType"',
        ),
        encoding="utf-8",
    )
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    document = etree.parse(report, parser)
    for member, type_name in zip(
        document.findall(".//{urn:docling:dimensions}Code"), ("date", "string")
    ):
        replacement = etree.Element(
            member.tag,
            nsmap={"xs": "http://www.w3.org/2001/XMLSchema"},
        )
        replacement.set(
            "{http://www.w3.org/2001/XMLSchema-instance}type", f"xs:{type_name}"
        )
        replacement.text = "2026-01-01"
        member.getparent().replace(member, replacement)
        container = replacement.getparent().getparent()
        if etree.QName(container).localname == "scenario":
            context = container.getparent()
            context.remove(container)
            container.tag = "{http://www.xbrl.org/2003/instance}segment"
            context.find("{http://www.xbrl.org/2003/instance}entity").append(container)
    report.write_bytes(etree.tostring(document, encoding="utf-8", xml_declaration=True))
    return report, taxonomy


def test_date_text_dimensions_are_valid(date_text_report: tuple[Path, Path]) -> None:
    _assert_valid_dimensions(*date_text_report)
    # Check xsi:type derivation and lexical validity with an XML Schema validator
    # too: Arelle's instance validator uses the declared domain's base type.
    report, taxonomy = date_text_report
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    schema = etree.parse(taxonomy / "dimensions.xsd", parser)
    for declaration in list(schema.getroot()):
        if declaration.get("name") != "Code":
            schema.getroot().remove(declaration)
    domain_schema = etree.XMLSchema(schema)
    members = etree.parse(report, parser).findall(".//{urn:docling:dimensions}Code")
    assert len(members) == 2
    for member in members:
        domain_schema.assertValid(member)


@pytest.mark.parametrize("source_kind", ["path", "stream"])
def test_date_text_dimensions_keep_type(
    date_text_report: tuple[Path, Path],
    *,
    source_kind: str,
    tmp_path: Path,
) -> None:
    report, taxonomy = date_text_report
    source = (
        report
        if source_kind == "path"
        else DocumentStream(name=report.name, stream=BytesIO(report.read_bytes()))
    )
    document = _convert_with_taxonomy(source, taxonomy)
    saved = tmp_path / "date-text.json"
    document.save_as_json(saved)
    for doc in (document, DoclingDocument.load_from_json(saved)):
        rows = _fact_rows(doc)
        assert len(rows) == 7
        assert {row[1] for row in rows} == {"d:Revenue"}
        assert all(
            row[2][:4]
            == ["value: 123", "period: 2026-01-01", "currency: USD", "decimals: 0"]
            for row in rows
        )
        graph = doc.key_value_items[0].graph
        cells = {cell.cell_id: cell for cell in graph.cells}
        links = [link for link in graph.links if link.label == GraphLinkLabel.TO_VALUE]
        prefix = "dimension: {urn:docling:dimensions}CodeAxis = "
        dimensions = [cell for cell in graph.cells if cell.text.startswith(prefix)]
        assert len(dimensions) == 2
        owners = {}
        for cell in dimensions:
            assert cell.label == GraphCellLabel.VALUE and cell.orig == "dimension"
            owner_links = [
                link for link in links if link.target_cell_id == cell.cell_id
            ]
            assert len(owner_links) == 1
            owner = cells[owner_links[0].source_cell_id]
            assert owner.label == GraphCellLabel.KEY and owner.orig == "d:Revenue"
            member = etree.fromstring(
                cell.text.removeprefix(prefix).encode(),
                etree.XMLParser(
                    resolve_entities=False, load_dtd=False, no_network=True
                ),
            )
            assert member.tag == "{urn:docling:dimensions}Code"
            assert member.text == "2026-01-01"
            type_name = member.get("{http://www.w3.org/2001/XMLSchema-instance}type")
            assert type_name is not None
            type_prefix, local_name = type_name.split(":")
            assert member.nsmap[type_prefix] == "http://www.w3.org/2001/XMLSchema"
            assert local_name not in owners
            owners[local_name] = owner.cell_id
        assert set(owners) == {"date", "string"}
        assert len(set(owners.values())) == 2
        assert dimensions[0].text != dimensions[1].text
