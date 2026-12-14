# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from docling.utils.pdf_outline import extract_outline_from_docling_parse


class _MockTocNode:
    """Duck-typed stand-in for docling_parse's PdfTableOfContents node.

    A lightweight mock is sufficient and avoids a
    dependency on constructing a real PDF with an outline.
    """

    def __init__(self, text="", children=None, destination=None):
        self.text = text
        self.orig = text
        self.children = children or []
        self.destination = destination

    def iterate(self):
        stack = [(child, 0) for child in reversed(self.children)]
        while stack:
            node, level = stack.pop()
            yield level, node
            stack.extend((child, level + 1) for child in reversed(node.children))


class _MockDestination:
    def __init__(self, page_no, y):
        self.page_no = page_no
        self.point = type("Point", (), {"y": y})()

    def to_top_left_origin(self):
        return self


def _build_chain(depth: int) -> _MockTocNode:
    """Build a linear chain of nested nodes depth levels deep:
    root -> child -> child -> ... (depth - 1 named children below root)."""
    root = _MockTocNode("level_0")
    current = root
    for i in range(1, depth):
        child = _MockTocNode(f"level_{i}")
        current.children = [child]
        current = child
    return root


def test_outline_no_toc_returns_empty_list():
    assert extract_outline_from_docling_parse(None) == []


def test_outline_flat_structure():
    root = _MockTocNode(
        "root",
        children=[_MockTocNode("First"), _MockTocNode("Second"), _MockTocNode("Third")],
    )
    items = extract_outline_from_docling_parse(root)
    assert [(item.title, item.level) for item in items] == [
        ("First", 0),
        ("Second", 0),
        ("Third", 0),
    ]


def test_outline_nested_structure_preserves_order_and_levels():
    root = _MockTocNode(
        "root",
        children=[
            _MockTocNode(
                "Chapter 1",
                children=[_MockTocNode("1.1"), _MockTocNode("1.2")],
            ),
            _MockTocNode("Chapter 2"),
        ],
    )
    items = extract_outline_from_docling_parse(root)
    assert [(item.title, item.level) for item in items] == [
        ("Chapter 1", 0),
        ("1.1", 1),
        ("1.2", 1),
        ("Chapter 2", 0),
    ]


def test_outline_blank_and_whitespace_titles_are_excluded():
    root = _MockTocNode(
        "root",
        children=[
            _MockTocNode(""),
            _MockTocNode("   "),
            _MockTocNode("  Real Title  "),
        ],
    )
    items = extract_outline_from_docling_parse(root)
    assert [(item.title, item.level) for item in items] == [("Real Title", 0)]


def test_outline_deep_chain_does_not_raise_recursion_error():
    """Regression test: a naive recursive walk over the outline tree raises
    RecursionError once the tree is deeper than Python's call-stack limit
    (default 1000). Large real-world documents can legitimately have this
    many nested heading levels. Use a depth well past the default limit to
    make sure this is actually exercised regardless of interpreter
    settings."""
    depth = 5000
    root = _build_chain(depth)

    items = extract_outline_from_docling_parse(root)

    assert len(items) == depth - 1
    assert items[0].title == "level_1"
    assert items[0].level == 0
    assert items[-1].title == f"level_{depth - 1}"
    assert items[-1].level == depth - 2


def test_outline_preserves_native_destination():
    root = _MockTocNode(
        "root",
        children=[
            _MockTocNode("Chapter", destination=_MockDestination(page_no=3, y=42.5))
        ],
    )

    [item] = extract_outline_from_docling_parse(root)

    assert item.page_no == 3
    assert item.y_top == 42.5


def test_outline_reads_the_pypdfium2_4_namedtuple_shape():
    """#4160: pypdfium2 4.x get_toc() yields namedtuples, not accessor objects."""
    from collections import namedtuple

    import pypdfium2.raw as pdfium_c

    from docling.utils.pdf_outline import extract_outline_from_pdfium

    PdfOutlineItemV4 = namedtuple(
        "PdfOutlineItem",
        "level title is_closed n_kids page_index view_mode view_pos",
    )

    class _Page:
        def get_height(self):
            return 800.0

        def close(self):
            pass

    class _Pdf:
        def get_toc(self):
            return [
                PdfOutlineItemV4(
                    0,
                    "Chapter",
                    True,
                    0,
                    1,
                    pdfium_c.PDFDEST_VIEW_XYZ,
                    (10.0, 700.0, 1.0),
                ),
                PdfOutlineItemV4(1, "   ", True, 0, 0, pdfium_c.PDFDEST_VIEW_XYZ, None),
            ]

        def __getitem__(self, index):
            return _Page()

    items = extract_outline_from_pdfium(_Pdf())

    # The y position is converted to top-left origin with the target page height.
    assert [(item.title, item.level, item.page_no, item.y_top) for item in items] == [
        ("Chapter", 0, 2, 100.0)
    ]
