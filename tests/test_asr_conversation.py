# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for docling.pipeline.asr_conversation."""

from docling.pipeline.asr_conversation import _ConversationItem


def test_conversation_item_sort_with_none_start_time():
    """Sorting _ConversationItem instances places None start_time after numeric ones."""
    none_first = _ConversationItem(text="none-first", start_time=None)
    late = _ConversationItem(text="late", start_time=5.0)
    none_second = _ConversationItem(text="none-second", start_time=None)
    early = _ConversationItem(text="early", start_time=1.0)

    items = [none_first, late, none_second, early]
    sorted_items = sorted(items)

    assert [item.text for item in sorted_items] == [
        "early",
        "late",
        "none-first",
        "none-second",
    ]


def test_conversation_item_lt_none_ordering():
    """_ConversationItem.__lt__ defines a strict weak ordering when start_time is None."""
    none_a = _ConversationItem(text="a", start_time=None)
    none_b = _ConversationItem(text="b", start_time=None)
    numeric = _ConversationItem(text="num", start_time=1.0)

    assert not (none_a < none_b)
    assert not (none_b < none_a)
    assert not (none_a < numeric)
    assert numeric < none_a


def test_conversation_item_lt_non_item_returns_not_implemented():
    """_ConversationItem.__lt__ returns NotImplemented for unrelated types."""
    item = _ConversationItem(text="a", start_time=1.0)
    assert item.__lt__("not an item") is NotImplemented
