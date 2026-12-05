# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the text of SmartArt diagrams in PowerPoint decks.

A SmartArt diagram is a ``p:graphicFrame`` whose ``dgm:relIds`` link to a
data part (``r:dm``). The data part holds the items (``dgm:pt``) and the
parent-child connections (``dgm:cxn``) of the diagram. python-pptx cannot
write SmartArt, so the decks here add the frame and the data part by hand.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Optional, Union

import pytest
from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    GroupItem,
    ListItem,
    TextItem,
)

from docling.backend import mspowerpoint_backend
from docling.backend.utils import smartart

from .test_backend_pptx import get_converter

_DGM = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
_NAMESPACES = (
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    f'xmlns:dgm="{_DGM}"'
)
_EMU_PER_INCH = 914400

Paragraph = Union[str, Sequence[str]]
"""A paragraph of a node: a text, or a list of runs. ``"<br>"`` is a line break."""

Node = tuple[Union[Paragraph, Sequence[Paragraph]], "Sequence[Node]"]
"""A node: its paragraphs (one text is one paragraph) and its child nodes."""


def _paragraph(paragraph: Paragraph) -> str:
    runs = [paragraph] if isinstance(paragraph, str) else paragraph
    return (
        "<a:p>"
        + "".join(
            "<a:br/>"
            if run == "<br>"
            else f'<a:r><a:rPr lang="en-US"/><a:t>{run}</a:t></a:r>'
            for run in runs
        )
        + '<a:endParaRPr lang="en-US"/></a:p>'
    )


def _text_body(paragraphs: Union[Paragraph, Sequence[Paragraph]]) -> str:
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    return (
        "<dgm:t><a:bodyPr/><a:lstStyle/>"
        + "".join(_paragraph(p) for p in paragraphs)
        + "</dgm:t>"
    )


def _data_model(nodes: Sequence[Node], *, reverse_xml_order: bool = False) -> bytes:
    """Return a SmartArt data part with the given tree under the ``doc`` point.

    Each connection gets its ``parTrans`` and ``sibTrans`` helper points, and
    each node a ``pres`` point, as PowerPoint writes them. These carry no text
    of the diagram. With ``reverse_xml_order`` the points and the connections
    are written in the reverse order; ``srcOrd`` still gives the item order.
    """
    points = [
        f'<dgm:pt modelId="doc" type="doc"><dgm:prSet loTypeId="process"/>{_text_body("")}</dgm:pt>'
    ]
    connections: list[str] = []
    counter = 0

    def add(parent_id: str, children: Sequence[Node]) -> None:
        nonlocal counter
        for order, (paragraphs, grandchildren) in enumerate(children):
            counter += 1
            node_id, cxn_id = f"n{counter}", f"c{counter}"
            points.append(
                f'<dgm:pt modelId="{node_id}">{_text_body(paragraphs)}</dgm:pt>'
            )
            points.append(
                f'<dgm:pt modelId="p{counter}" type="pres">'
                f'<dgm:prSet presAssocID="{node_id}" presName="node"/></dgm:pt>'
            )
            for kind in ("parTrans", "sibTrans"):
                points.append(
                    f'<dgm:pt modelId="{kind}{counter}" type="{kind}" cxnId="{cxn_id}">'
                    f"{_text_body('')}</dgm:pt>"
                )
            connections.append(
                f'<dgm:cxn modelId="{cxn_id}" srcId="{parent_id}" destId="{node_id}" '
                f'srcOrd="{order}" destOrd="0" parTransId="parTrans{counter}" '
                f'sibTransId="sibTrans{counter}"/>'
            )
            connections.append(
                f'<dgm:cxn modelId="pc{counter}" type="presOf" srcId="{node_id}" '
                f'destId="p{counter}" srcOrd="0" destOrd="0"/>'
            )
            add(node_id, grandchildren)

    add("doc", nodes)
    if reverse_xml_order:
        points.reverse()
        connections.reverse()
    return _raw_data_model("".join(points), "".join(connections))


def _raw_data_model(points: str, connections: str) -> bytes:
    return (
        f"<dgm:dataModel {_NAMESPACES}><dgm:ptLst>{points}</dgm:ptLst>"
        f"<dgm:cxnLst>{connections}</dgm:cxnLst><dgm:bg/><dgm:whole/></dgm:dataModel>"
    ).encode()


_PROCESS: Sequence[Node] = [
    ("Collect telemetry", []),
    ("Clean records", [("Validate accuracy", [])]),
    ("Train classifier", []),
]


def _save_smartart_deck(
    path: Path,
    data_models: Sequence[Optional[bytes]],
    *,
    in_group: bool = False,
    hidden: bool = False,
    relationship_id: Optional[str] = None,
    shared_data: bool = False,
) -> None:
    """Save a deck with a text box, SmartArt diagrams and a second text box.

    Each diagram frame is 1 in from the left and 1.5 in from the top, 6 in wide
    and 4 in high. A ``None`` data model gives a frame whose ``dgm:relIds`` has
    no ``r:dm``. With
    ``in_group`` the frames are in a group with no transform of its own.
    ``relationship_id`` replaces the ``r:dm`` of each frame. With
    ``shared_data`` all frames link to the part of the first data model.
    """
    from pptx import Presentation
    from pptx.opc.package import Part
    from pptx.opc.packuri import PackURI
    from pptx.oxml import parse_xml
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.shapes.add_textbox(
        Inches(1), Inches(0.3), Inches(6), Inches(1)
    ).text_frame.text = "Before"

    container = slide.shapes._spTree
    if in_group:
        group = parse_xml(
            f'<p:grpSp {_NAMESPACES}><p:nvGrpSpPr><p:cNvPr id="30" name="Group"/>'
            "<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:grpSp>"
        )
        container.append(group)
        container = group

    rid = None
    for index, data_model in enumerate(data_models, start=1):
        rel_ids = '<dgm:relIds r:lo="" r:qs="" r:cs=""/>'
        if data_model is not None:
            if rid is None or not shared_data:
                part = Part(
                    PackURI(f"/ppt/diagrams/data{index}.xml"),
                    "application/vnd.openxmlformats-officedocument.drawingml.diagramData+xml",
                    prs.part.package,
                    data_model,
                )
                rid = slide.part.relate_to(
                    part,
                    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/diagramData",
                )
            rel_ids = (
                f'<dgm:relIds r:dm="{relationship_id or rid}" r:lo="" r:qs="" r:cs=""/>'
            )
        hidden_attribute = ' hidden="1"' if hidden else ""
        container.append(
            parse_xml(
                f"<p:graphicFrame {_NAMESPACES}><p:nvGraphicFramePr>"
                f'<p:cNvPr id="{20 + index}" name="Diagram {index}"{hidden_attribute}/>'
                "<p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>"
                f'<p:xfrm><a:off x="{Inches(1)}" y="{Inches(1.5)}"/>'
                f'<a:ext cx="{Inches(6)}" cy="{Inches(4)}"/></p:xfrm>'
                f'<a:graphic><a:graphicData uri="{_DGM}">{rel_ids}'
                "</a:graphicData></a:graphic></p:graphicFrame>"
            )
        )

    slide.shapes.add_textbox(
        Inches(1), Inches(6), Inches(6), Inches(1)
    ).text_frame.text = "After"
    prs.save(path)


def _convert(path: Path) -> DoclingDocument:
    return get_converter().convert(path).document


def _outline(doc: DoclingDocument, group: GroupItem) -> list:
    """Return the items of a list group as nested ``(text, children)`` pairs."""
    outline = []
    for ref in group.children:
        item = ref.resolve(doc)
        assert isinstance(item, ListItem)
        children: list = []
        for child_ref in item.children:
            child = child_ref.resolve(doc)
            assert isinstance(child, GroupItem)
            children.extend(_outline(doc, child))
        outline.append((item.text, children))
    return outline


def _smartart_groups(doc: DoclingDocument) -> list[GroupItem]:
    """Return the top list groups that hold SmartArt text, in reading order."""
    return [
        item
        for item, _ in doc.iterate_items(with_groups=True)
        if isinstance(item, GroupItem) and item.name == "smartart"
    ]


def _outlines(doc: DoclingDocument) -> list[list]:
    return [_outline(doc, group) for group in _smartart_groups(doc)]


def test_smartart_text_becomes_a_nested_list(tmp_path: Path):
    """The text of a SmartArt diagram was lost with its graphic frame.

    It now gives a list between the two text boxes. A child node is a nested
    list under its parent item, and each item gets the box of the frame.
    """
    path = tmp_path / "process.pptx"
    _save_smartart_deck(path, [_data_model(_PROCESS)])

    doc = _convert(path)

    order = [
        item.text
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem)
        and item.label in (DocItemLabel.PARAGRAPH, DocItemLabel.LIST_ITEM)
    ]
    assert order == [
        "Before",
        "Collect telemetry",
        "Clean records",
        "Validate accuracy",
        "Train classifier",
        "After",
    ]
    assert _outlines(doc) == [
        [
            ("Collect telemetry", []),
            ("Clean records", [("Validate accuracy", [])]),
            ("Train classifier", []),
        ]
    ]
    for item in doc.texts:
        if isinstance(item, ListItem):
            assert item.enumerated is False
            bbox = item.prov[0].bbox
            assert (bbox.l, bbox.t, bbox.r, bbox.b) == (
                1 * _EMU_PER_INCH,
                1.5 * _EMU_PER_INCH,
                7 * _EMU_PER_INCH,
                5.5 * _EMU_PER_INCH,
            )


def test_order_comes_from_the_connections_not_the_xml(tmp_path: Path):
    """PowerPoint can write the points and connections in any order.

    The ``srcOrd`` of each parent-child connection gives the item order.
    """
    path = tmp_path / "reversed.pptx"
    _save_smartart_deck(path, [_data_model(_PROCESS, reverse_xml_order=True)])

    assert _outlines(_convert(path)) == [
        [
            ("Collect telemetry", []),
            ("Clean records", [("Validate accuracy", [])]),
            ("Train classifier", []),
        ]
    ]


def test_node_paragraphs_join_like_slide_text(tmp_path: Path):
    """A node is one list item, also when it has many paragraphs and runs.

    The paragraphs join with a space. A line break is a space, as in other
    slide text. The runs of a paragraph join with no space, and empty
    paragraphs and the outer spaces are dropped.
    """
    nodes: Sequence[Node] = [
        (["Manager", "", "Second paragraph"], []),
        ([["Line one", "<br>", "line two"]], []),
        ([["Split", "Across", "Runs"]], []),
        ("   R&amp;D &lt;budget&gt;   ", []),
    ]
    path = tmp_path / "paragraphs.pptx"
    _save_smartart_deck(path, [_data_model(nodes)])

    assert _outlines(_convert(path)) == [
        [
            ("Manager Second paragraph", []),
            ("Line one line two", []),
            ("SplitAcrossRuns", []),
            ("R&D <budget>", []),
        ]
    ]


def test_formula_in_a_node_stays_inline(tmp_path: Path):
    """A formula in an item is LaTeX in the item text, with single spaces."""
    math = (
        '<a14:m xmlns:a14="http://schemas.microsoft.com/office/drawing/2010/main" '
        'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        "<m:oMathPara><m:oMath><m:sSup><m:e><m:r><m:t>r</m:t></m:r></m:e>"
        "<m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup></m:oMath></m:oMathPara>"
        "</a14:m>"
    )
    body = (
        "<dgm:t><a:bodyPr/><a:p><a:r><a:t>Area is </a:t></a:r>"
        f"{math}<a:r><a:t> square units</a:t></a:r></a:p></dgm:t>"
    )
    points = f'<dgm:pt modelId="doc" type="doc"/><dgm:pt modelId="n1">{body}</dgm:pt>'
    connections = '<dgm:cxn modelId="c1" srcId="doc" destId="n1" srcOrd="0"/>'
    path = tmp_path / "formula.pptx"
    _save_smartart_deck(path, [_raw_data_model(points, connections)])

    assert _outlines(_convert(path)) == [[("Area is r^{2} square units", [])]]


def test_empty_nodes_are_dropped_but_their_children_stay(tmp_path: Path):
    """An empty node gives no item. Its child nodes move up to its place."""
    nodes: Sequence[Node] = [
        ("Plan", []),
        ("", [("Build", []), ("Test", [])]),
        ("   ", []),
        ("Ship", []),
    ]
    path = tmp_path / "empty_nodes.pptx"
    _save_smartart_deck(path, [_data_model(nodes)])

    assert _outlines(_convert(path)) == [
        [("Plan", []), ("Build", []), ("Test", []), ("Ship", [])]
    ]


def test_diagram_without_text_adds_nothing(tmp_path: Path):
    path = tmp_path / "no_text.pptx"
    _save_smartart_deck(path, [_data_model([("", [("", [])]), ("", [])])])

    doc = _convert(path)

    assert _smartart_groups(doc) == []
    assert [item.text for item in doc.texts] == ["Before", "After"]


def test_assistant_nodes_are_kept_and_helper_points_are_not(tmp_path: Path):
    """An ``asst`` point is a node of the diagram, as in an org chart.

    The ``parTrans``, ``sibTrans`` and ``pres`` points only describe the
    drawing, so their text is not part of the diagram text.
    """
    points = (
        '<dgm:pt modelId="doc" type="doc"/>'
        f'<dgm:pt modelId="ceo">{_text_body("Chief executive")}</dgm:pt>'
        f'<dgm:pt modelId="pa" type="asst">{_text_body("Assistant")}</dgm:pt>'
        f'<dgm:pt modelId="cto">{_text_body("Chief technology officer")}</dgm:pt>'
        f'<dgm:pt modelId="tr" type="parTrans" cxnId="c3">{_text_body("connector text")}</dgm:pt>'
        f'<dgm:pt modelId="pr" type="pres">{_text_body("drawing text")}</dgm:pt>'
    )
    connections = (
        '<dgm:cxn modelId="c1" srcId="doc" destId="ceo" srcOrd="0"/>'
        '<dgm:cxn modelId="c2" srcId="ceo" destId="pa" srcOrd="0"/>'
        '<dgm:cxn modelId="c3" type="parOf" srcId="ceo" destId="cto" srcOrd="1"/>'
        '<dgm:cxn modelId="c4" type="presOf" srcId="ceo" destId="pr"/>'
        '<dgm:cxn modelId="c5" type="presParOf" srcId="pr" destId="tr"/>'
        # A bad part can also link helper points as children. They stay out.
        '<dgm:cxn modelId="c6" srcId="ceo" destId="tr" srcOrd="2"/>'
        '<dgm:cxn modelId="c7" srcId="cto" destId="pr" srcOrd="0"/>'
    )
    path = tmp_path / "org_chart.pptx"
    _save_smartart_deck(path, [_raw_data_model(points, connections)])

    assert _outlines(_convert(path)) == [
        [
            (
                "Chief executive",
                [("Assistant", []), ("Chief technology officer", [])],
            )
        ]
    ]


def test_smartart_in_a_group_is_found(tmp_path: Path):
    path = tmp_path / "group.pptx"
    _save_smartart_deck(path, [_data_model(_PROCESS)], in_group=True)

    assert len(_outlines(_convert(path))) == 1


def test_hidden_smartart_goes_to_invisible_layer(tmp_path: Path):
    path = tmp_path / "hidden.pptx"
    _save_smartart_deck(path, [_data_model(_PROCESS)], hidden=True)

    doc = _convert(path)

    items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert len(items) == 4
    assert {item.content_layer for item in items} == {ContentLayer.INVISIBLE}


@pytest.mark.parametrize(
    ("data_model", "relationship_id"),
    [
        pytest.param(None, None, id="no-data-link"),
        pytest.param(_data_model(_PROCESS), "rId999", id="unknown-relationship"),
        pytest.param(b"<dgm:dataModel", None, id="broken-xml"),
        pytest.param(b"<notADiagram/>", None, id="not-a-data-model"),
        pytest.param(
            _raw_data_model(
                f'<dgm:pt modelId="n1">{_text_body("No root")}</dgm:pt>', ""
            ),
            None,
            id="no-doc-point",
        ),
    ],
)
def test_unreadable_diagram_is_skipped(
    tmp_path: Path,
    data_model: Optional[bytes],
    relationship_id: Optional[str],
):
    """A diagram that cannot be read adds nothing, and the slide text stays."""
    path = tmp_path / "unreadable.pptx"
    _save_smartart_deck(path, [data_model], relationship_id=relationship_id)

    doc = _convert(path)

    assert _smartart_groups(doc) == []
    assert [item.text for item in doc.texts] == ["Before", "After"]


def test_connection_cycle_gives_each_node_once(tmp_path: Path):
    """A hostile part can connect the nodes in a circle.

    Each node is read one time, so the walk stops and adds no copies.
    """
    points = (
        '<dgm:pt modelId="doc" type="doc"/>'
        f'<dgm:pt modelId="a">{_text_body("Alpha")}</dgm:pt>'
        f'<dgm:pt modelId="b">{_text_body("Beta")}</dgm:pt>'
    )
    connections = (
        '<dgm:cxn modelId="c1" srcId="doc" destId="a" srcOrd="0"/>'
        '<dgm:cxn modelId="c2" srcId="a" destId="b" srcOrd="0"/>'
        '<dgm:cxn modelId="c3" srcId="b" destId="a" srcOrd="0"/>'
        '<dgm:cxn modelId="c4" srcId="b" destId="b" srcOrd="1"/>'
        '<dgm:cxn modelId="c5" srcId="b" destId="doc" srcOrd="2"/>'
    )
    path = tmp_path / "cycle.pptx"
    _save_smartart_deck(path, [_raw_data_model(points, connections)])

    assert _outlines(_convert(path)) == [[("Alpha", [("Beta", [])])]]


def test_deep_nodes_are_cut_at_the_depth_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A hostile part can nest the nodes very deep. Deeper nodes are dropped."""
    monkeypatch.setattr(smartart, "MAX_SMARTART_DEPTH", 3)
    chain: Node = ("Level 6", [])
    for level in range(5, 0, -1):
        chain = (f"Level {level}", [chain])
    path = tmp_path / "deep.pptx"
    _save_smartart_deck(path, [_data_model([chain])])

    assert _outlines(_convert(path)) == [
        [("Level 1", [("Level 2", [("Level 3", [])])])]
    ]


def test_node_limit_counts_for_the_whole_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A hostile deck can have many diagrams with many nodes.

    The limit is for the document, so the second diagram gets only the nodes
    that the first one left, and the third one gets none. The limit stops at
    an item with child items, and no empty nested list is left behind.
    """
    monkeypatch.setattr(mspowerpoint_backend, "_MAX_SMARTART_NODES", 5)
    nodes: Sequence[Node] = [
        ("Step 1", [("Detail", [])]),
        ("Step 2", []),
        ("Step 3", []),
    ]
    path = tmp_path / "many.pptx"
    _save_smartart_deck(path, [_data_model(nodes)] * 3)

    doc = _convert(path)

    assert _outlines(doc) == [
        [("Step 1", [("Detail", [])]), ("Step 2", []), ("Step 3", [])],
        [("Step 1", [])],
    ]
    assert all(
        group.children for group in doc.groups if group.name in ("smartart", "list")
    )


def test_shared_data_part_is_read_one_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Many frames can link to one data part. The part is parsed one time."""
    calls = []
    original = mspowerpoint_backend.read_smartart

    def counting_read(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(mspowerpoint_backend, "read_smartart", counting_read)
    path = tmp_path / "shared.pptx"
    _save_smartart_deck(path, [_data_model(_PROCESS)] * 3, shared_data=True)

    assert len(_outlines(_convert(path))) == 3
    assert len(calls) == 1
