# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from docling_core.types.doc.document import DoclingDocument, ListItem, TextItem
from docling_core.types.doc.labels import DocItemLabel

from docling.models.postprocessing.list_marker_processor import (
    ListItemMarkerProcessor,
)


def test_update_list_items_in_place_replaces_text_items_when_allowed():
    doc = DoclingDocument(name="test")
    doc.add_text(label=DocItemLabel.TEXT, text="Intro paragraph")
    doc.add_text(label=DocItemLabel.TEXT, text="- first bullet item")
    doc.add_text(label=DocItemLabel.TEXT, text="1. numbered item")
    doc.add_text(label=DocItemLabel.TEXT, text="Closing paragraph")

    processor = ListItemMarkerProcessor()
    processor.update_list_items_in_place(doc, allow_textitem=True)

    items = [item for item, _ in doc.iterate_items()]
    assert len(items) == 4

    assert isinstance(items[0], TextItem)
    assert not isinstance(items[0], ListItem)
    assert items[0].text == "Intro paragraph"

    assert isinstance(items[1], ListItem)
    assert items[1].marker == "-"
    assert items[1].text == "first bullet item"
    assert items[1].enumerated is False

    assert isinstance(items[2], ListItem)
    assert items[2].marker == "1."
    assert items[2].text == "numbered item"
    assert items[2].enumerated is True

    assert isinstance(items[3], TextItem)
    assert not isinstance(items[3], ListItem)
    assert items[3].text == "Closing paragraph"


def test_update_list_items_in_place_keeps_text_items_by_default():
    doc = DoclingDocument(name="test")
    doc.add_text(label=DocItemLabel.TEXT, text="- should stay text")

    processor = ListItemMarkerProcessor()
    processor.update_list_items_in_place(doc)

    items = [item for item, _ in doc.iterate_items()]
    assert len(items) == 1
    assert isinstance(items[0], TextItem)
    assert not isinstance(items[0], ListItem)
    assert items[0].text == "- should stay text"


def test_update_list_items_in_place_updates_existing_list_items():
    doc = DoclingDocument(name="test")
    doc.add_list_item(text="- existing bullet")
    doc.add_list_item(text="2. existing numbered")

    processor = ListItemMarkerProcessor()
    processor.update_list_items_in_place(doc, allow_textitem=False)

    items = [item for item, _ in doc.iterate_items()]
    assert len(items) == 2

    assert isinstance(items[0], ListItem)
    assert items[0].marker == "-"
    assert items[0].text == "existing bullet"
    assert items[0].enumerated is False

    assert isinstance(items[1], ListItem)
    assert items[1].marker == "2."
    assert items[1].text == "existing numbered"
    assert items[1].enumerated is True
