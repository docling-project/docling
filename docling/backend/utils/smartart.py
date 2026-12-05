# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Read the text tree of a SmartArt diagram from its data part.

Office keeps the content of a SmartArt diagram in a data part
(``diagrams/dataN.xml``) that the diagram's ``dgm:relIds`` link to with
``r:dm``. The part holds a list of points (``dgm:pt``) and a list of
connections (``dgm:cxn``):

- The ``doc`` point is the root of the diagram. It has no text.
- A point with no ``type``, or with ``type="node"``, is an item of the
  diagram. An ``asst`` point is an assistant item, as in an org chart. The
  text of an item is in its ``dgm:t``, as DrawingML paragraphs (``a:p``).
- The other points (``parTrans``, ``sibTrans``, ``pres``) only describe how
  the diagram is drawn.
- A connection with no ``type``, or with ``type="parOf"``, links a parent
  (``srcId``) to a child (``destId``). ``srcOrd`` is the place of the child
  among the children of its parent. The XML order of the points and the
  connections is not the visual order.

The other parts of a diagram (layout, style, colors and the cached drawing)
do not hold text of their own, so this module does not read them.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

from lxml import etree

DIAGRAM_NAMESPACE: Final = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
"""The namespace of the SmartArt elements. It is also the ``uri`` of the
``a:graphicData`` element that holds a SmartArt diagram in a drawing."""

_DRAWINGML_NAMESPACE: Final = "http://schemas.openxmlformats.org/drawingml/2006/main"

MAX_SMARTART_DEPTH: Final = 32
"""The deepest nesting level of the items that are read. A deeper item is
dropped with the items below it."""

_ITEM_TYPES: Final = frozenset({"node", "asst"})
_LAST: Final = float("inf")


@dataclass
class SmartArtNode:
    """One item of a SmartArt diagram, with its child items in ``srcOrd`` order."""

    text: str
    children: list["SmartArtNode"] = field(default_factory=list)


def _dgm(name: str) -> str:
    return f"{{{DIAGRAM_NAMESPACE}}}{name}"


def _order(value: str | None) -> float:
    """Return the ``srcOrd`` of a connection. A bad value sorts last."""
    try:
        return int(value or "0")
    except ValueError:
        return _LAST


def read_smartart(
    data_model: etree._Element,
    paragraph_text: Callable[[etree._Element], str],
    max_nodes: int,
) -> list[SmartArtNode]:
    """Read the items of a SmartArt diagram as a tree.

    An item gets the text of its paragraphs, joined with a space; empty
    paragraphs are dropped. An item without text is dropped, and its child
    items move up to its place. Each point is read one time, so a connection
    cycle or a point with two parents gives no copies.

    Args:
        data_model: The root ``dgm:dataModel`` element of a data part.
        paragraph_text: Returns the text of one ``a:p`` paragraph, trimmed.
        max_nodes: The largest number of items to return. The walk stops at
            this number.

    Returns:
        The top items of the diagram, in ``srcOrd`` order. A part that is not a
        data model, or that has no ``doc`` point, gives no items.
    """
    if data_model.tag != _dgm("dataModel") or max_nodes <= 0:
        return []

    points: dict[str, etree._Element] = {}
    root_id = None
    for point in data_model.iterfind(f"{_dgm('ptLst')}/{_dgm('pt')}"):
        model_id = point.get("modelId")
        if model_id is None or model_id in points:
            continue
        points[model_id] = point
        if root_id is None and point.get("type") == "doc":
            root_id = model_id
    if root_id is None:
        return []

    children: dict[str, list[tuple[float, int, str]]] = {}
    for index, cxn in enumerate(data_model.iterfind(f"{_dgm('cxnLst')}/{_dgm('cxn')}")):
        source, target = cxn.get("srcId"), cxn.get("destId")
        if cxn.get("type", "parOf") != "parOf" or source is None or target is None:
            continue
        children.setdefault(source, []).append(
            (_order(cxn.get("srcOrd")), index, target)
        )
    for links in children.values():
        links.sort()

    top: list[SmartArtNode] = []
    count = 0
    visited = {root_id}
    # Each entry: a point to read, the list its item goes in, and the depth of
    # that list. The stack keeps the walk in ``srcOrd`` order without recursion.
    stack = [(target, top, 0) for _, _, target in reversed(children.get(root_id, []))]
    while stack:
        point_id, siblings, depth = stack.pop()
        point = points.get(point_id)
        if point_id in visited or point is None:
            continue
        visited.add(point_id)
        if point.get("type", "node") not in _ITEM_TYPES:
            continue

        text = _point_text(point, paragraph_text)
        if text:
            if depth >= MAX_SMARTART_DEPTH:
                continue
            if count >= max_nodes:
                break
            count += 1
            node = SmartArtNode(text=text)
            siblings.append(node)
            siblings, depth = node.children, depth + 1
        stack.extend(
            (target, siblings, depth)
            for _, _, target in reversed(children.get(point_id, []))
        )
    return top


def _point_text(
    point: etree._Element, paragraph_text: Callable[[etree._Element], str]
) -> str:
    texts = (
        paragraph_text(paragraph)
        for paragraph in point.iterfind(f"{_dgm('t')}/{{{_DRAWINGML_NAMESPACE}}}p")
    )
    return " ".join(text for text in texts if text)
