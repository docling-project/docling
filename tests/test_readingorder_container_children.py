# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import PurePath

import pytest
from docling_core.types.doc import (
    BoundingBox,
    CodeItem,
    DocItemLabel,
    GroupLabel,
    RichTableCell,
    Size,
    TableCell,
)
from docling_core.types.doc.document import (
    ContentLayer,
    GroupItem,
    PictureItem,
    TableItem,
    TextItem,
)
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.base_models import (
    AssembledUnit,
    Cluster,
    ContainerElement,
    FigureElement,
    InputFormat,
    Page,
    PageElement,
    Table,
    TextElement,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.models.stages.reading_order.readingorder_model import (
    ReadingOrderModel,
    ReadingOrderOptions,
)


def _cluster(cid: int, label: DocItemLabel, bbox: tuple[float, ...]) -> Cluster:
    left, top, right, bottom = bbox
    return Cluster(
        id=cid,
        label=label,
        bbox=BoundingBox(l=left, t=top, r=right, b=bottom),
    )


def _conversion_result(elements: list[PageElement]) -> ConversionResult:
    input_doc = InputDocument.model_construct(
        file=PurePath("input.pdf"),
        document_hash="0" * 64,
        valid=True,
        format=InputFormat.PDF,
    )
    return ConversionResult(
        input=input_doc,
        pages=[Page(page_no=1, size=Size(width=500, height=500))],
        assembled=AssembledUnit(elements=elements, body=elements),
    )


def test_container_orders_mixed_children_uniformly() -> None:
    table_cluster = _cluster(2, DocItemLabel.TABLE, (10, 10, 150, 100))
    picture_cluster = _cluster(3, DocItemLabel.PICTURE, (200, 200, 300, 300))
    text_cluster = _cluster(4, DocItemLabel.TEXT, (10, 120, 150, 160))
    container_cluster = _cluster(1, DocItemLabel.FORM, (0, 0, 400, 400))
    container_cluster.children = [picture_cluster, text_cluster, table_cluster]

    table = Table(
        label=DocItemLabel.TABLE,
        id=2,
        page_no=1,
        cluster=table_cluster,
        otsl_seq=[],
        num_rows=1,
        num_cols=1,
        table_cells=[
            TableCell(
                text="value",
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
            )
        ],
    )
    picture = FigureElement(
        label=DocItemLabel.PICTURE,
        id=3,
        page_no=1,
        cluster=picture_cluster,
    )
    text = TextElement(
        label=DocItemLabel.TEXT,
        id=4,
        text="middle",
        page_no=1,
        cluster=text_cluster,
    )
    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=1,
        page_no=1,
        cluster=container_cluster,
    )
    conv_res = _conversion_result([container, picture, text, table])
    doc = ReadingOrderModel(ReadingOrderOptions())(conv_res)

    form = next(
        item
        for item in doc.groups
        if isinstance(item, GroupItem) and item.label == GroupLabel.FORM_AREA
    )
    children = [child.resolve(doc) for child in form.children]
    assert [type(child) for child in children] == [
        TableItem,
        TextItem,
        PictureItem,
    ]
    assert len(doc.body.children) == 1
    assert len(doc.tables) == 1
    assert doc.tables[0].data.table_cells[0].text == "value"
    assert len(doc.pictures) == 1
    assert [item.text for item in doc.texts] == ["middle"]


def test_container_table_owns_picture_matched_to_rich_cell() -> None:
    container_cluster = _cluster(1, DocItemLabel.FORM, (0, 0, 400, 400))
    table_cluster = _cluster(2, DocItemLabel.TABLE, (10, 10, 300, 300))
    picture_cluster = _cluster(3, DocItemLabel.PICTURE, (40, 40, 80, 80))
    container_cluster.children = [table_cluster, picture_cluster]

    table = Table(
        label=DocItemLabel.TABLE,
        id=2,
        page_no=1,
        cluster=table_cluster,
        otsl_seq=[],
        num_rows=1,
        num_cols=1,
        table_cells=[
            TableCell(
                text="diagram",
                bbox=BoundingBox(l=20, t=20, r=120, b=120),
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
            )
        ],
    )
    picture = FigureElement(
        label=DocItemLabel.PICTURE,
        id=3,
        page_no=1,
        cluster=picture_cluster,
    )
    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=1,
        page_no=1,
        cluster=container_cluster,
    )
    conv_res = _conversion_result([container, table, picture])
    doc = ReadingOrderModel(ReadingOrderOptions())(conv_res)

    form = next(group for group in doc.groups if group.label == GroupLabel.FORM_AREA)
    form_children = [child.resolve(doc) for child in form.children]
    assert [type(child) for child in form_children] == [TableItem]

    rich_cell = doc.tables[0].data.table_cells[0]
    assert isinstance(rich_cell, RichTableCell)
    group = rich_cell.ref.resolve(doc)
    group_children = [child.resolve(doc) for child in group.children]
    assert [type(child) for child in group_children] == [TextItem, PictureItem]
    assert group_children[0].text == "diagram"
    assert len(doc.pictures) == 1
    assert group_children[1].parent == group.get_ref()
    doc.validate_document()


@pytest.mark.parametrize("caption_is_child", [False, True])
def test_container_does_not_interrupt_caption_assignment(
    caption_is_child: bool,
) -> None:
    container_bottom = 490 if caption_is_child else 460
    container_cluster = _cluster(0, DocItemLabel.FORM, (0, 330, 160, container_bottom))
    table_cluster = _cluster(1, DocItemLabel.TABLE, (10, 350, 150, 450))
    caption_cluster = _cluster(2, DocItemLabel.CAPTION, (10, 465, 150, 480))
    container_cluster.children = [table_cluster]
    if caption_is_child:
        container_cluster.children.append(caption_cluster)

    table = Table(
        label=DocItemLabel.TABLE,
        id=1,
        page_no=1,
        cluster=table_cluster,
        otsl_seq=[],
        num_rows=1,
        num_cols=1,
        table_cells=[],
    )
    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=0,
        page_no=1,
        cluster=container_cluster,
    )
    caption = TextElement(
        label=DocItemLabel.CAPTION,
        id=2,
        text="Table caption",
        page_no=1,
        cluster=caption_cluster,
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([container, table, caption])
    )

    assert len(doc.tables) == 1
    assert [item.resolve(doc).text for item in doc.tables[0].captions] == [
        "Table caption"
    ]
    assert len([text for text in doc.texts if text.label == DocItemLabel.CAPTION]) == 1


def test_container_children_follow_predicted_reading_order() -> None:
    container_cluster = _cluster(1, DocItemLabel.FORM, (0, 0, 300, 300))
    lower_cluster = _cluster(2, DocItemLabel.PICTURE, (10, 200, 100, 250))
    upper_cluster = _cluster(3, DocItemLabel.PICTURE, (10, 10, 100, 60))
    container_cluster.children = [lower_cluster, upper_cluster]

    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=1,
        page_no=1,
        cluster=container_cluster,
    )
    lower = FigureElement(
        label=DocItemLabel.PICTURE,
        id=2,
        page_no=1,
        cluster=lower_cluster,
    )
    upper = FigureElement(
        label=DocItemLabel.PICTURE,
        id=3,
        page_no=1,
        cluster=upper_cluster,
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([container, lower, upper])
    )

    form = next(group for group in doc.groups if group.label == GroupLabel.FORM_AREA)
    children = [child.resolve(doc) for child in form.children]
    assert [child.prov[0].bbox.t for child in children] == [490, 300]


def test_container_regular_children_follow_predicted_order() -> None:
    container_cluster = _cluster(1, DocItemLabel.FORM, (0, 0, 300, 300))
    lower_cluster = _cluster(2, DocItemLabel.TEXT, (10, 200, 100, 250))
    upper_cluster = _cluster(3, DocItemLabel.TEXT, (10, 10, 100, 60))
    container_cluster.children = [lower_cluster, upper_cluster]

    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=1,
        page_no=1,
        cluster=container_cluster,
    )
    lower = TextElement(
        label=DocItemLabel.TEXT,
        id=2,
        text="lower",
        page_no=1,
        cluster=lower_cluster,
    )
    upper = TextElement(
        label=DocItemLabel.TEXT,
        id=3,
        text="upper",
        page_no=1,
        cluster=upper_cluster,
    )

    model = ReadingOrderModel(ReadingOrderOptions())
    doc = model(_conversion_result([container, lower, upper]))
    unwrapped = model(_conversion_result([lower, upper]))

    form = next(group for group in doc.groups if group.label == GroupLabel.FORM_AREA)
    children = [child.resolve(doc) for child in form.children]
    assert (
        [child.text for child in children]
        == [item.text for item in unwrapped.texts]
        == ["upper", "lower"]
    )


def test_container_uses_normal_text_materialization() -> None:
    specs = [
        (2, DocItemLabel.TEXT, "linked", (10, 10, 200, 30)),
        (3, DocItemLabel.FORMULA, "x+y", (10, 40, 200, 60)),
        (4, DocItemLabel.SECTION_HEADER, "Heading", (10, 70, 200, 90)),
        (5, DocItemLabel.LIST_ITEM, "- first", (10, 100, 200, 120)),
        (6, DocItemLabel.LIST_ITEM, "- second", (10, 130, 200, 150)),
        (7, DocItemLabel.PAGE_FOOTER, "Footer", (10, 280, 200, 300)),
    ]
    child_clusters = [_cluster(cid, label, bbox) for cid, label, _, bbox in specs]
    container_cluster = _cluster(1, DocItemLabel.FORM, (0, 0, 300, 320))
    container_cluster.children = child_clusters
    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=1,
        page_no=1,
        cluster=container_cluster,
    )
    children = [
        TextElement(
            label=label,
            id=cid,
            text=text,
            hyperlink="https://example.com" if text == "linked" else None,
            page_no=1,
            cluster=cluster,
        )
        for (cid, label, text, _), cluster in zip(specs, child_clusters)
    ]

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([container, *children])
    )

    form = next(group for group in doc.groups if group.label == GroupLabel.FORM_AREA)
    linked = next(item for item in doc.texts if item.text == "linked")
    formula = next(item for item in doc.texts if item.label == DocItemLabel.FORMULA)
    heading = next(
        item for item in doc.texts if item.label == DocItemLabel.SECTION_HEADER
    )
    footer = next(item for item in doc.texts if item.label == DocItemLabel.PAGE_FOOTER)
    list_group = next(group for group in doc.groups if group.label == GroupLabel.LIST)

    assert str(linked.hyperlink) == "https://example.com/"
    assert formula.text == ""
    assert formula.orig == "x+y"
    assert heading.parent == form.get_ref()
    assert footer.content_layer == ContentLayer.FURNITURE
    assert list_group.parent == form.get_ref()
    assert [item.resolve(doc).text for item in list_group.children] == [
        "first",
        "second",
    ]


def test_table_interrupts_only_form_list() -> None:
    container_cluster = _cluster(1, DocItemLabel.FORM, (0, 0, 300, 200))
    first_cluster = _cluster(2, DocItemLabel.LIST_ITEM, (10, 10, 200, 30))
    table_cluster = _cluster(3, DocItemLabel.TABLE, (10, 40, 200, 100))
    second_cluster = _cluster(4, DocItemLabel.LIST_ITEM, (10, 110, 200, 130))
    container_cluster.children = [first_cluster, table_cluster, second_cluster]

    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=1,
        page_no=1,
        cluster=container_cluster,
    )
    first = TextElement(
        label=DocItemLabel.LIST_ITEM,
        id=2,
        text="- first",
        page_no=1,
        cluster=first_cluster,
    )
    table = Table(
        label=DocItemLabel.TABLE,
        id=3,
        page_no=1,
        cluster=table_cluster,
        otsl_seq=[],
        num_rows=1,
        num_cols=1,
        table_cells=[],
    )
    second = TextElement(
        label=DocItemLabel.LIST_ITEM,
        id=4,
        text="- second",
        page_no=1,
        cluster=second_cluster,
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([container, first, table, second])
    )

    form = next(group for group in doc.groups if group.label == GroupLabel.FORM_AREA)
    children = [child.resolve(doc) for child in form.children]
    assert [child.label for child in children] == [
        GroupLabel.LIST,
        DocItemLabel.TABLE,
        GroupLabel.LIST,
    ]
    assert [child.children[0].resolve(doc).text for child in children[::2]] == [
        "first",
        "second",
    ]

    flat_doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([first, table, second])
    )
    flat_children = [child.resolve(flat_doc) for child in flat_doc.body.children]
    assert [child.label for child in flat_children] == [
        GroupLabel.LIST,
        DocItemLabel.TABLE,
    ]
    assert isinstance(flat_children[0], GroupItem)
    assert [child.resolve(flat_doc).text for child in flat_children[0].children] == [
        "first",
        "second",
    ]


def test_container_children_merge_within_their_sibling_level() -> None:
    container_cluster = _cluster(1, DocItemLabel.FORM, (0, 0, 300, 100))
    left_cluster = _cluster(2, DocItemLabel.TEXT, (10, 10, 100, 50))
    right_cluster = _cluster(3, DocItemLabel.TEXT, (120, 10, 220, 50))
    container_cluster.children = [left_cluster, right_cluster]
    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=1,
        page_no=1,
        cluster=container_cluster,
    )
    left = TextElement(
        label=DocItemLabel.TEXT,
        id=2,
        text="hello",
        page_no=1,
        cluster=left_cluster,
    )
    right = TextElement(
        label=DocItemLabel.TEXT,
        id=3,
        text="world",
        page_no=1,
        cluster=right_cluster,
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([container, left, right])
    )

    assert [item.text for item in doc.texts] == ["hello world"]


def test_container_boundary_prevents_text_merge() -> None:
    external_cluster = _cluster(1, DocItemLabel.TEXT, (10, 10, 100, 50))
    container_cluster = _cluster(2, DocItemLabel.FORM, (140, 0, 260, 60))
    child_cluster = _cluster(3, DocItemLabel.TEXT, (150, 10, 250, 50))
    container_cluster.children = [child_cluster]

    external = TextElement(
        label=DocItemLabel.TEXT,
        id=1,
        text="hello",
        page_no=1,
        cluster=external_cluster,
    )
    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=2,
        page_no=1,
        cluster=container_cluster,
    )
    child = TextElement(
        label=DocItemLabel.TEXT,
        id=3,
        text="world",
        page_no=1,
        cluster=child_cluster,
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([external, container, child])
    )

    assert [text.text for text in doc.texts] == ["hello", "world"]


def test_container_is_one_root_sibling() -> None:
    container_cluster = _cluster(0, DocItemLabel.FORM, (0, 150, 400, 400))
    table_cluster = _cluster(1, DocItemLabel.TABLE, (20, 300, 80, 380))
    outside_cluster = _cluster(2, DocItemLabel.TEXT, (350, 100, 410, 140))
    container_cluster.children = [table_cluster]

    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=0,
        page_no=1,
        cluster=container_cluster,
    )
    table = Table(
        label=DocItemLabel.TABLE,
        id=1,
        page_no=1,
        cluster=table_cluster,
        otsl_seq=[],
        num_rows=1,
        num_cols=1,
        table_cells=[],
    )
    outside = TextElement(
        label=DocItemLabel.TEXT,
        id=2,
        text="outside",
        page_no=1,
        cluster=outside_cluster,
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([container, table, outside])
    )

    body_items = [child.resolve(doc) for child in doc.body.children]
    assert [item.label for item in body_items] == [
        DocItemLabel.TEXT,
        GroupLabel.FORM_AREA,
    ]
    assert [child.resolve(doc).label for child in body_items[1].children] == [
        DocItemLabel.TABLE
    ]


def test_container_code_preserves_caption() -> None:
    container_cluster = _cluster(0, DocItemLabel.FORM, (0, 330, 160, 490))
    code_cluster = _cluster(1, DocItemLabel.CODE, (10, 350, 150, 450))
    caption_cluster = _cluster(2, DocItemLabel.CAPTION, (10, 465, 150, 480))
    container_cluster.children = [code_cluster, caption_cluster]

    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=0,
        page_no=1,
        cluster=container_cluster,
    )
    code = TextElement(
        label=DocItemLabel.CODE,
        id=1,
        text="print('x')",
        page_no=1,
        cluster=code_cluster,
    )
    caption = TextElement(
        label=DocItemLabel.CAPTION,
        id=2,
        text="Example",
        page_no=1,
        cluster=caption_cluster,
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([container, code, caption])
    )

    code_item = next(item for item in doc.texts if item.label == DocItemLabel.CODE)
    assert isinstance(code_item, CodeItem)
    assert [item.resolve(doc).text for item in code_item.captions] == ["Example"]


def test_container_between_texts_prevents_merge() -> None:
    left_cluster = _cluster(0, DocItemLabel.TEXT, (0, 350, 100, 400))
    container_cluster = _cluster(1, DocItemLabel.FORM, (120, 340, 200, 410))
    right_cluster = _cluster(2, DocItemLabel.TEXT, (220, 350, 300, 400))

    left = TextElement(
        label=DocItemLabel.TEXT,
        id=0,
        text="foo",
        page_no=1,
        cluster=left_cluster,
    )
    container = ContainerElement(
        label=DocItemLabel.FORM,
        id=1,
        page_no=1,
        cluster=container_cluster,
    )
    right = TextElement(
        label=DocItemLabel.TEXT,
        id=2,
        text="bar",
        page_no=1,
        cluster=right_cluster,
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([left, container, right])
    )

    assert [text.text for text in doc.texts] == ["foo", "bar"]


def test_picture_child_text_is_normalized_like_body_text() -> None:
    """Text inside a picture gets the same ligature and quote normalization."""
    text_cluster = _cluster(2, DocItemLabel.TEXT, (20, 20, 180, 40))
    text_cluster.cells = [
        TextCell(
            index=i,
            text=text,
            orig=text,
            from_ocr=False,
            rect=BoundingRectangle.from_bounding_box(text_cluster.bbox),
        )
        for i, text in enumerate(["\ufb01 eld", "\u201cview\u201d"])
    ]
    picture_cluster = _cluster(1, DocItemLabel.PICTURE, (10, 10, 200, 200))
    picture_cluster.children = [text_cluster]
    picture = FigureElement(
        label=DocItemLabel.PICTURE, id=1, page_no=1, cluster=picture_cluster
    )

    doc = ReadingOrderModel(ReadingOrderOptions())(_conversion_result([picture]))

    child = doc.pictures[0].children[0].resolve(doc)
    assert child.text == 'field "view"'


def _key_value_doc(specs: list[tuple[int, DocItemLabel, str, tuple[float, ...]]]):
    """Convert one key-value region holding the given text children."""
    clusters = [_cluster(cid, label, bbox) for cid, label, _, bbox in specs]
    region_cluster = _cluster(1, DocItemLabel.KEY_VALUE_REGION, (0, 0, 300, 300))
    region_cluster.children = clusters
    region = ContainerElement(
        label=DocItemLabel.KEY_VALUE_REGION,
        id=1,
        page_no=1,
        cluster=region_cluster,
    )
    children = [
        TextElement(label=label, id=cid, text=text, page_no=1, cluster=cluster)
        for (cid, label, text, _), cluster in zip(specs, clusters)
    ]
    return ReadingOrderModel(ReadingOrderOptions())(
        _conversion_result([region, *children])
    )


def test_key_value_region_keeps_each_key_beside_its_value() -> None:
    doc = _key_value_doc(
        [
            (2, DocItemLabel.TEXT, "Born", (10, 10, 60, 20)),
            (
                3,
                DocItemLabel.TEXT,
                "Augusta Ada Byron 10 December 1815",
                (100, 10, 250, 40),
            ),
            (4, DocItemLabel.TEXT, "Died", (10, 50, 60, 60)),
            (5, DocItemLabel.TEXT, "27 November 1852", (100, 50, 250, 60)),
        ]
    )

    region = next(g for g in doc.groups if g.label == GroupLabel.KEY_VALUE_AREA)
    assert [child.resolve(doc).text for child in region.children] == [
        "Born Augusta Ada Byron 10 December 1815",
        "Died 27 November 1852",
    ]


def test_key_value_tall_box_does_not_join_the_keys_of_later_rows() -> None:
    doc = _key_value_doc(
        [
            (2, DocItemLabel.TEXT, "Name", (10, 12, 60, 22)),
            (3, DocItemLabel.TEXT, "Ada Lovelace, Countess", (100, 10, 250, 70)),
            (4, DocItemLabel.TEXT, "Title", (10, 35, 60, 45)),
            (5, DocItemLabel.TEXT, "Born", (10, 58, 60, 68)),
        ]
    )

    assert [item.text for item in doc.texts] == [
        "Name Ada Lovelace, Countess",
        "Title",
        "Born",
    ]


def test_key_value_row_merges_only_plain_text() -> None:
    doc = _key_value_doc(
        [
            (2, DocItemLabel.TEXT, "Married", (10, 10, 60, 20)),
            (3, DocItemLabel.CHECKBOX_SELECTED, "", (100, 10, 110, 20)),
        ]
    )

    assert [item.label for item in doc.texts] == [
        DocItemLabel.TEXT,
        DocItemLabel.CHECKBOX_SELECTED,
    ]
    assert doc.texts[0].text == "Married"


def test_key_value_text_of_several_lines_is_not_a_key() -> None:
    doc = _key_value_doc(
        [
            (2, DocItemLabel.TEXT, "John Doe 81 Brown Street", (10, 10, 150, 60)),
            (3, DocItemLabel.TEXT, "10 March 2023", (200, 12, 300, 24)),
            (4, DocItemLabel.TEXT, "Account Type:", (10, 80, 60, 90)),
            (5, DocItemLabel.TEXT, "Current Account", (100, 80, 200, 90)),
        ]
    )

    assert [item.text for item in doc.texts] == [
        "John Doe 81 Brown Street",
        "10 March 2023",
        "Account Type: Current Account",
    ]


def test_empty_key_value_region_is_kept() -> None:
    doc = _key_value_doc([])

    assert [group.label for group in doc.groups] == [GroupLabel.KEY_VALUE_AREA]


def test_key_value_key_of_two_lines_keeps_its_value() -> None:
    doc = _key_value_doc(
        [
            (2, DocItemLabel.TEXT, "Died", (10, 10, 60, 22)),
            (3, DocItemLabel.TEXT, "4 July 1934", (100, 10, 250, 22)),
            (4, DocItemLabel.TEXT, "Cause of death", (10, 30, 60, 54)),
            (5, DocItemLabel.TEXT, "Aplastic anaemia", (100, 30, 250, 42)),
        ]
    )

    assert [item.text for item in doc.texts] == [
        "Died 4 July 1934",
        "Cause of death Aplastic anaemia",
    ]
