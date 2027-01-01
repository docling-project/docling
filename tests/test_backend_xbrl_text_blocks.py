# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for XBRL text blocks whose concept types derive from textBlockItemType."""

from __future__ import annotations

import shutil
from io import BytesIO
from pathlib import Path

from docling_core.types.doc import DoclingDocument

from docling.datamodel.backend_options import XBRLBackendOptions
from docling.datamodel.base_models import DocumentStream
from tests.test_backend_xbrl import _convert_with_taxonomy

_SCHEMA = """<?xml version="1.0" encoding="UTF-8"?>
<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
           xmlns:xbrli="http://www.xbrl.org/2003/instance"
           xmlns:dtr="http://www.xbrl.org/dtr/type/2024-01-31"
           xmlns:test="http://example.com/textblocks"
           targetNamespace="http://example.com/textblocks"
           elementFormDefault="qualified">
  <xs:import namespace="http://www.xbrl.org/2003/instance"
             schemaLocation="http://www.xbrl.org/2003/xbrl-instance-2003-12-31.xsd"/>
  <xs:import namespace="http://www.xbrl.org/dtr/type/2024-01-31"
             schemaLocation="https://www.xbrl.org/dtr/type/2024-01-31/types.xsd"/>

  <xs:complexType name="CustomTextBlockType">
    <xs:simpleContent>
      <xs:extension base="dtr:textBlockItemType">
        <xs:attribute name="lang" type="xs:string" use="optional"/>
      </xs:extension>
    </xs:simpleContent>
  </xs:complexType>

  <xs:complexType name="RestrictedTextBlockType">
    <xs:simpleContent>
      <xs:restriction base="test:CustomTextBlockType">
        <xs:maxLength value="10000"/>
      </xs:restriction>
    </xs:simpleContent>
  </xs:complexType>

  <xs:element id="test_DirectNote" name="DirectNote"
              type="dtr:textBlockItemType"
              xbrli:periodType="duration"
              substitutionGroup="xbrli:item"/>
  <xs:element id="test_CustomNote" name="CustomNote"
              type="test:CustomTextBlockType"
              xbrli:periodType="duration"
              substitutionGroup="xbrli:item"/>
  <xs:element id="test_RestrictedNote" name="RestrictedNote"
              type="test:RestrictedTextBlockType"
              xbrli:periodType="duration"
              substitutionGroup="xbrli:item"/>
  <xs:element id="test_AnonymousNote" name="AnonymousNote"
              xbrli:periodType="duration"
              substitutionGroup="xbrli:item">
    <xs:complexType>
      <xs:simpleContent>
        <xs:extension base="dtr:textBlockItemType">
          <xs:attribute name="lang" type="xs:string" use="optional"/>
        </xs:extension>
      </xs:simpleContent>
    </xs:complexType>
  </xs:element>
  <xs:element id="test_PlainString" name="PlainString"
              type="xbrli:stringItemType"
              xbrli:periodType="duration"
              substitutionGroup="xbrli:item"/>
</xs:schema>
"""

_INSTANCE = """<?xml version="1.0" encoding="UTF-8"?>
<xbrl xmlns="http://www.xbrl.org/2003/instance"
      xmlns:link="http://www.xbrl.org/2003/linkbase"
      xmlns:xlink="http://www.w3.org/1999/xlink"
      xmlns:test="http://example.com/textblocks">
  <link:schemaRef xlink:type="simple" xlink:href="textblocks.xsd"/>
  <context id="fy2025">
    <entity><identifier scheme="https://example.org/entity">demo</identifier></entity>
    <period><startDate>2025-01-01</startDate><endDate>2025-12-31</endDate></period>
  </context>
  <test:DirectNote contextRef="fy2025">&lt;p&gt;Direct disclosure note.&lt;/p&gt;</test:DirectNote>
  <test:CustomNote contextRef="fy2025">&lt;p&gt;Custom extension note.&lt;/p&gt;</test:CustomNote>
  <test:RestrictedNote contextRef="fy2025">&lt;p&gt;Restricted subtype note.&lt;/p&gt;</test:RestrictedNote>
  <test:AnonymousNote contextRef="fy2025">&lt;p&gt;Anonymous inline type note.&lt;/p&gt;</test:AnonymousNote>
  <test:PlainString contextRef="fy2025">Plain string item.</test:PlainString>
</xbrl>
"""


def test_xbrl_extracts_derived_text_block_types(tmp_path: Path) -> None:
    """Concepts derived from textBlockItemType convert as HTML text blocks."""
    taxonomy = tmp_path / "taxonomy"
    taxonomy.mkdir()
    shutil.copy(
        Path(__file__).parent / "data/xbrl/sources/mlac-taxonomy/taxonomy_package.zip",
        taxonomy,
    )
    (taxonomy / "textblocks.xsd").write_text(_SCHEMA, encoding="utf-8")

    doc: DoclingDocument = _convert_with_taxonomy(
        DocumentStream(name="notes.xml", stream=BytesIO(_INSTANCE.encode("utf-8"))),
        taxonomy,
    )

    text_values = [item.text for item in doc.texts]
    assert "Direct disclosure note." in text_values
    assert "Custom extension note." in text_values
    assert "Restricted subtype note." in text_values
    assert "Anonymous inline type note." in text_values
    # Non-text-block stringItemType facts must remain excluded from text blocks.
    assert "Plain string item." not in text_values
