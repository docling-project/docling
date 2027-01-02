# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO

from docling_core.types.doc import ContentLayer
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from docling.datamodel.base_models import DocumentStream
from docling.datamodel.document import TextItem
from docling.document_converter import DocumentConverter


def test_docx_header_and_footer_hyperlinks_use_their_own_part():
    source = Document()
    section = source.sections[0]
    links = [
        (source.add_paragraph(), source.part, "Body link", "https://example.org/body"),
        (
            section.header.paragraphs[0],
            section.header.part,
            "Header link",
            "https://example.org/header",
        ),
        (
            section.footer.paragraphs[0],
            section.footer.part,
            "Footer link",
            "https://example.org/footer",
        ),
    ]
    relationship_ids = []
    for paragraph, part, text, url in links:
        relationship_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
        relationship_ids.append(relationship_id)
        hyperlink = OxmlElement("w:hyperlink")
        hyperlink.set(qn("r:id"), relationship_id)
        run = OxmlElement("w:r")
        text_element = OxmlElement("w:t")
        text_element.text = text
        run.append(text_element)
        hyperlink.append(run)
        paragraph._p.append(hyperlink)

    # Header and footer relationships have the same ID but different targets.
    assert relationship_ids[1] == relationship_ids[2]
    document_stream = BytesIO()
    source.save(document_stream)
    document_stream.seek(0)
    document = (
        DocumentConverter()
        .convert(DocumentStream(name="headers.docx", stream=document_stream))
        .document
    )
    targets = {
        item.text: str(item.hyperlink)
        for item, _ in document.iterate_items(
            included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}
        )
        if isinstance(item, TextItem) and item.hyperlink is not None
    }

    assert targets == {text: url for _, _, text, url in links}
