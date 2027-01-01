# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import sys
import types

from docling.utils.pdf_outline import (
    _view_top_index,
    extract_outline_from_docling_parse,
    extract_outline_from_pdfium,
)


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


class _FakePdfPage:
    def __init__(self, height: float):
        self._height = height
        self.closed = False

    def get_height(self) -> float:
        return self._height

    def close(self) -> None:
        self.closed = True


class _FakePdfDest:
    def __init__(self, page_index: int | None, mode: int, pos: list[float]):
        self._page_index = page_index
        self._mode = mode
        self._pos = pos

    def get_index(self) -> int | None:
        return self._page_index

    def get_view(self) -> tuple[int, list[float]]:
        return self._mode, self._pos


class _FakeBookmark:
    def __init__(self, title: str, level: int, dest: _FakePdfDest | None):
        self._title = title
        self.level = level
        self._dest = dest

    def get_title(self) -> str:
        return self._title

    def get_dest(self) -> _FakePdfDest | None:
        return self._dest


class _FakePdfDocument:
    def __init__(self, page_heights: list[float], toc: list[_FakeBookmark]):
        self._page_heights = page_heights
        self._toc = toc

    def __len__(self) -> int:
        return len(self._page_heights)

    def __getitem__(self, index: int) -> _FakePdfPage:
        if index < 0 or index >= len(self._page_heights):
            raise IndexError(f"page index {index} out of range")
        return _FakePdfPage(self._page_heights[index])

    def get_toc(self) -> list[_FakeBookmark]:
        return self._toc


def test_pdfium_outline_guards_out_of_range_page_indices(monkeypatch):
    class _FakePdfiumError(Exception):
        pass

    pdfium_fit = 0
    pdfium_fith = 2

    pdfium_pkg = types.ModuleType("pypdfium2")
    pdfium_helpers = types.ModuleType("pypdfium2._helpers")
    pdfium_misc = types.ModuleType("pypdfium2._helpers.misc")
    setattr(pdfium_misc, "PdfiumError", _FakePdfiumError)
    pdfium_raw = types.ModuleType("pypdfium2.raw")
    setattr(pdfium_raw, "PDFDEST_VIEW_XYZ", 1)
    setattr(pdfium_raw, "PDFDEST_VIEW_FITH", pdfium_fith)
    setattr(pdfium_raw, "PDFDEST_VIEW_FITBH", 3)
    setattr(pdfium_raw, "PDFDEST_VIEW_FITR", 4)

    monkeypatch.setitem(sys.modules, "pypdfium2", pdfium_pkg)
    monkeypatch.setitem(sys.modules, "pypdfium2._helpers", pdfium_helpers)
    monkeypatch.setitem(sys.modules, "pypdfium2._helpers.misc", pdfium_misc)
    monkeypatch.setitem(sys.modules, "pypdfium2.raw", pdfium_raw)
    _view_top_index.cache_clear()

    try:
        toc = [
            _FakeBookmark(
                "Valid First",
                level=0,
                dest=_FakePdfDest(0, pdfium_fith, [200.0]),
            ),
            _FakeBookmark(
                "Too High With Y",
                level=0,
                dest=_FakePdfDest(5, pdfium_fith, [200.0]),
            ),
            _FakeBookmark(
                "Too High No Y",
                level=0,
                dest=_FakePdfDest(2, pdfium_fit, []),
            ),
            _FakeBookmark(
                "Negative With Y",
                level=0,
                dest=_FakePdfDest(-1, pdfium_fith, [150.0]),
            ),
            _FakeBookmark(
                "Negative No Y",
                level=0,
                dest=_FakePdfDest(-1, pdfium_fit, []),
            ),
            _FakeBookmark(
                "Valid Last",
                level=1,
                dest=_FakePdfDest(1, pdfium_fith, [100.0]),
            ),
        ]
        pdoc = _FakePdfDocument(page_heights=[800.0, 600.0], toc=toc)

        items = extract_outline_from_pdfium(pdoc)  # type: ignore[arg-type]

        assert [(i.title, i.level, i.page_no, i.y_top) for i in items] == [
            ("Valid First", 0, 1, 600.0),
            ("Too High With Y", 0, None, None),
            ("Too High No Y", 0, None, None),
            ("Negative With Y", 0, None, None),
            ("Negative No Y", 0, None, None),
            ("Valid Last", 1, 2, 500.0),
        ]
    finally:
        _view_top_index.cache_clear()
