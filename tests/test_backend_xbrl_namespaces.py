# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Expanded-name identity for reported dimensions in synthetic offline reports."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument, GraphCellLabel
from lxml import etree

from docling.datamodel.base_models import DocumentStream
from tests.test_backend_xbrl import _convert_with_taxonomy, _fact_rows
from tests.test_backend_xbrl_dimensions import (
    _assert_valid_dimensions,
    dimensional_report,
)


@pytest.fixture
def namespace_report(dimensional_report: tuple[Path, Path]) -> tuple[Path, Path]:
    report, taxonomy = dimensional_report
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    schema = etree.parse(taxonomy / "dimensions.xsd", parser)
    xs = "http://www.w3.org/2001/XMLSchema"
    xbrli = "http://www.xbrl.org/2003/instance"
    xbrldi = "http://xbrl.org/2006/xbrldi"
    for name in ("one", "two"):
        schema.getroot().insert(
            0,
            etree.Element(
                f"{{{xs}}}import",
                namespace=f"urn:{name}",
                schemaLocation=f"{name}.xsd",
            ),
        )
        (taxonomy / f"{name}.xsd").write_text(
            f"""<xs:schema xmlns:xs="{xs}" xmlns:xbrli="{xbrli}"
 xmlns:xbrldt="http://xbrl.org/2005/xbrldt" targetNamespace="urn:{name}">
 <xs:import namespace="{xbrli}" schemaLocation="http://www.xbrl.org/2003/xbrl-instance-2003-12-31.xsd"/>
 <xs:import namespace="http://xbrl.org/2005/xbrldt" schemaLocation="http://www.xbrl.org/2005/xbrldt-2005.xsd"/>
 <xs:element name="RegionAxis" id="RegionAxis" substitutionGroup="xbrldt:dimensionItem" type="xbrli:stringItemType" abstract="true" xbrli:periodType="duration"/>
 <xs:element name="North" id="North" substitutionGroup="xbrli:item" type="xbrli:stringItemType" abstract="true" xbrli:periodType="duration"/>
</xs:schema>""",
            encoding="utf-8",
        )
    schema.write(taxonomy / "dimensions.xsd", encoding="utf-8", xml_declaration=True)

    document = etree.parse(report, parser)
    contexts = document.findall(f".//{{{xbrli}}}context")
    context_parent = contexts[0].getparent()
    context_position = context_parent.index(contexts[0])
    plain = next(context for context in contexts if context.get("id") == "plain")
    template = deepcopy(plain)
    for context in contexts:
        context_parent.remove(context)
    # Rebind identical prefixes/local names to distinct namespace URIs. Aliases
    # then select the same expanded names with different prefixes as controls.
    cases = (
        ("member_one", "d", "urn:docling:dimensions", "m", "urn:one"),
        ("member_two", "d", "urn:docling:dimensions", "m", "urn:two"),
        ("member_alias", "alias", "urn:docling:dimensions", "other", "urn:one"),
        ("axis_one", "a", "urn:one", "d", "urn:docling:dimensions"),
        ("axis_two", "a", "urn:two", "d", "urn:docling:dimensions"),
        ("axis_alias", "other", "urn:one", "alias", "urn:docling:dimensions"),
        ("plain", "", "", "", ""),
    )
    for index, (
        context_id,
        axis_prefix,
        axis_uri,
        member_prefix,
        member_uri,
    ) in enumerate(cases):
        context = deepcopy(template)
        context.set("id", context_id)
        context_parent.insert(context_position + index, context)
        if axis_prefix:
            entity = context.find(f"{{{xbrli}}}entity")
            segment = etree.SubElement(entity, f"{{{xbrli}}}segment")
            member = etree.SubElement(
                segment,
                f"{{{xbrldi}}}explicitMember",
                nsmap={axis_prefix: axis_uri, member_prefix: member_uri},
                dimension=f"{axis_prefix}:RegionAxis",
            )
            member.text = f"{member_prefix}:North"
    facts = document.findall(".//{urn:docling:dimensions}Revenue")
    if not facts:
        facts = document.findall(".//{http://www.xbrl.org/2013/inlineXBRL}nonFraction")
    for fact, case in zip(facts, cases):
        fact.set("contextRef", case[0])
    report.write_bytes(etree.tostring(document, encoding="utf-8", xml_declaration=True))
    return report, taxonomy


def test_namespace_reports_are_valid(namespace_report: tuple[Path, Path]) -> None:
    _assert_valid_dimensions(*namespace_report)


@pytest.mark.parametrize("source_kind", ["path", "stream"])
@pytest.mark.parametrize(("left", "right"), [(0, 1), (3, 4)])
def test_dimensions_preserve_expanded_names(
    namespace_report: tuple[Path, Path],
    *,
    source_kind: str,
    tmp_path: Path,
    left: int,
    right: int,
) -> None:
    report, taxonomy = namespace_report
    source = (
        report
        if source_kind == "path"
        else DocumentStream(name=report.name, stream=BytesIO(report.read_bytes()))
    )
    document = _convert_with_taxonomy(source, taxonomy)
    saved = tmp_path / "namespaces.json"
    document.save_as_json(saved)
    for doc in (document, DoclingDocument.load_from_json(saved)):
        rows = _fact_rows(doc)
        assert len(rows) == 7
        assert all(row[2][:4] == rows[0][2][:4] for row in rows)
        dimensions = [row[2][4:] for row in rows]
        assert dimensions[left] != dimensions[right], (
            "distinct namespace URIs collapsed"
        )
        assert dimensions[0] == dimensions[2]
        assert dimensions[3] == dimensions[5]
        assert dimensions == [
            ["dimension: {urn:docling:dimensions}RegionAxis = {urn:one}North"],
            ["dimension: {urn:docling:dimensions}RegionAxis = {urn:two}North"],
            ["dimension: {urn:docling:dimensions}RegionAxis = {urn:one}North"],
            ["dimension: {urn:one}RegionAxis = {urn:docling:dimensions}North"],
            ["dimension: {urn:two}RegionAxis = {urn:docling:dimensions}North"],
            ["dimension: {urn:one}RegionAxis = {urn:docling:dimensions}North"],
            [],
        ]
        dimension_cells = [
            cell
            for cell in doc.key_value_items[0].graph.cells
            if cell.text.startswith("dimension: ")
        ]
        assert len(dimension_cells) == 6
        assert all(
            cell.label == GraphCellLabel.VALUE and cell.orig == "dimension"
            for cell in dimension_cells
        )
