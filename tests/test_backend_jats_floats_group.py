# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for `<floats-group>` handling of the JATS backend.

Publishers can group figures and tables in a `floats-group` that appears
after the back matter, both for the main article and inside a response;
see https://jats.nlm.nih.gov/archiving/tag-library/1.3/element/floats-group.html
"""

from io import BytesIO

from docling_core.types.doc import DocItemLabel, DoclingDocument, TextItem

from docling.datamodel.base_models import DocumentStream

from .test_backend_jats import get_converter


def convert_jats_article(content: str) -> DoclingDocument:
    xml = f"""<!DOCTYPE article
PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Publishing DTD v1.3 20210610//EN" "JATS-journalpublishing1-3.dtd">
<article xmlns:xlink="http://www.w3.org/1999/xlink" article-type="research-article">
  <front>
    <article-meta>
      <title-group><article-title>Main</article-title></title-group>
    </article-meta>
  </front>
  {content}
</article>
"""
    stream = DocumentStream(name="floats-group-test.nxml", stream=BytesIO(xml.encode()))
    return get_converter().convert(stream).document


def _captions(doc: DoclingDocument) -> list[str]:
    """Return the text of caption items, in document order."""
    return [
        item.text
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem) and item.label == DocItemLabel.CAPTION
    ]


def test_floats_group_after_body_is_preserved():
    doc = convert_jats_article(
        """
  <body><p>See Table 1 and Figure 1.</p></body>
  <floats-group>
    <table-wrap><label>Table 1</label>
      <table><tbody><tr><td>Samples</td><td>24</td></tr></tbody></table>
    </table-wrap>
    <fig><label>Figure 1</label><caption><p>Sampling sites.</p></caption>
      <graphic xlink:href="sites.png"/>
    </fig>
  </floats-group>
"""
    )

    assert len(doc.tables) == 1
    assert len(doc.pictures) == 1
    assert [cell.text for cell in doc.tables[0].data.table_cells] == ["Samples", "24"]
    assert _captions(doc) == ["Table 1", "Figure 1 Sampling sites."]


def test_floats_group_in_response_is_preserved():
    doc = convert_jats_article(
        """
  <body><p>Main paragraph.</p></body>
  <sub-article article-type="decision-letter" id="sa1">
    <front-stub>
      <title-group><article-title>Decision letter</article-title></title-group>
    </front-stub>
    <body><p>Reviewer paragraph.</p></body>
    <response response-type="reply" id="sa1-r1">
      <front-stub>
        <title-group><article-title>Author response</article-title></title-group>
      </front-stub>
      <body><p>Reply paragraph.</p></body>
      <floats-group>
        <table-wrap><label>Table S1</label>
          <table><tbody><tr><td>Cohort</td><td>12</td></tr></tbody></table>
        </table-wrap>
      </floats-group>
    </response>
  </sub-article>
"""
    )

    assert len(doc.tables) == 1
    assert [cell.text for cell in doc.tables[0].data.table_cells] == ["Cohort", "12"]
    assert _captions(doc) == ["Table S1"]
