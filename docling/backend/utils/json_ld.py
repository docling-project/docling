# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Read the JSON-LD data blocks of an HTML page with limits for untrusted input.

A ``<script type="application/ld+json">`` element is a data block, not code. It
often holds machine-readable facts about the page (product identifiers, prices,
article authors and dates, FAQ answers) that the visible text does not repeat.
The page decides how large, how many and how deeply nested these blocks are, so
each one is checked before it is parsed.
"""

import json
import logging
import math
from collections.abc import Iterable
from typing import Any

_log = logging.getLogger(__name__)

JSON_LD_MEDIA_TYPE = "application/ld+json"


def is_json_ld_type(script_type: str) -> bool:
    """Return whether a ``<script>`` type attribute declares JSON-LD.

    The media type is compared without case and without its parameters, so
    ``Application/LD+JSON; charset=utf-8`` is JSON-LD as well.
    """
    return script_type.split(";", 1)[0].strip().lower() == JSON_LD_MEDIA_TYPE


def _nesting_exceeds(text: str, max_depth: int) -> bool:
    """Return whether the arrays and objects in ``text`` nest deeper than allowed.

    ``json.loads`` recurses once per level and raises ``RecursionError`` on a
    deep enough input, so the depth is counted first, in one linear pass and
    without recursion. Brackets inside string literals do not count.
    """
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > max_depth:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _reject_constant(name: str) -> Any:
    # json.loads accepts NaN and Infinity, which are not JSON: the document
    # could then no longer be saved as standard JSON.
    raise ValueError(f"{name} is not a valid JSON value")


def _parse_finite_float(text: str) -> float:
    # A number such as 1e999 parses to inf, which the saved document would
    # silently turn into null.
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is out of range")
    return value


def parse_json_ld_blocks(
    texts: Iterable[str],
    *,
    max_blocks: int,
    max_block_bytes: int,
    max_total_bytes: int,
    max_depth: int,
) -> list[Any]:
    """Parse JSON-LD block texts in document order.

    Empty blocks are ignored. Blocks that are too large, too deeply nested or
    not valid JSON are skipped with a warning; the other blocks are still
    returned. Reading stops, with one warning, after ``max_blocks`` blocks or
    at the first block that would take the page over ``max_total_bytes``.
    Nothing is fetched: a remote ``@context`` stays a plain string.

    Args:
        texts: The text of each JSON-LD ``<script>`` element.
        max_blocks: The maximum number of blocks that are read.
        max_block_bytes: The maximum UTF-8 size of one block.
        max_total_bytes: The maximum UTF-8 size of all the blocks read from
            one page.
        max_depth: The maximum nesting depth of arrays and objects in one block.

    Returns:
        The parsed value of each accepted block.
    """
    blocks: list[Any] = []
    total_bytes = 0
    for index, text in enumerate(texts):
        if index == max_blocks:
            _log.warning(
                "The page has more than %d JSON-LD blocks; the others are skipped.",
                max_blocks,
            )
            break
        if not text.strip():
            continue
        # A code point takes at least one UTF-8 byte, so a block with too many
        # characters is rejected without encoding it.
        size = max_block_bytes + 1
        if len(text) <= max_block_bytes:
            size = len(text.encode("utf-8"))
        if size > max_block_bytes:
            _log.warning(
                "JSON-LD block %d is skipped: larger than the limit of %d bytes.",
                index + 1,
                max_block_bytes,
            )
            continue
        # The page decides how many blocks fit under the per-block limit, so
        # the blocks of one page also share a budget.
        if total_bytes + size > max_total_bytes:
            _log.warning(
                "JSON-LD blocks from block %d on are skipped: the page is over "
                "the total limit of %d bytes.",
                index + 1,
                max_total_bytes,
            )
            break
        total_bytes += size
        if _nesting_exceeds(text, max_depth):
            _log.warning(
                "JSON-LD block %d is skipped: nested deeper than %d levels.",
                index + 1,
                max_depth,
            )
            continue
        try:
            blocks.append(
                json.loads(
                    text,
                    parse_constant=_reject_constant,
                    parse_float=_parse_finite_float,
                )
            )
        except (ValueError, RecursionError) as e:
            # RecursionError: only possible when max_depth is set very high.
            _log.warning("JSON-LD block %d is skipped: %s", index + 1, e)
    return blocks
