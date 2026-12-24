# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import threading
from dataclasses import dataclass, field
from typing import Optional

from docling_core.types.doc.document import (
    DocItemLabel,
    DoclingDocument,
    FloatingItem,
    Formatting,
    NodeItem,
    TextItem,
)

from docling.backend.utils.captions import CaptionOwnerKind

_log = logging.getLogger(__name__)


@dataclass
class CaptionScope:
    """Match captions in source order within a single float or minipage."""

    kind: CaptionOwnerKind
    owners: dict[CaptionOwnerKind, list[FloatingItem]] = field(default_factory=dict)
    captions: list[
        tuple[CaptionOwnerKind | None, TextItem, dict[CaptionOwnerKind, int]]
    ] = field(default_factory=list)
    image_paths: list[tuple[FloatingItem, str]] = field(default_factory=list)

    def add_owner(self, kind: CaptionOwnerKind, item: FloatingItem) -> None:
        self.owners.setdefault(kind, []).append(item)

    def add_caption(self, kind: CaptionOwnerKind | None, item: TextItem) -> None:
        # Count preceding candidates to distinguish successive captioned items.
        self.captions.append(
            (kind, item, {k: len(items) for k, items in self.owners.items()})
        )

    def attach(self, outer: "CaptionScope | None", *, layout: bool) -> None:
        used: set[str] = set()
        for kind, caption, counts in self.captions:
            target = kind or self.kind
            # A figure can contain a listing instead of an image. Only
            # implicit captions may use a different kind of owner.
            if kind is None and target not in self.owners and len(self.owners) == 1:
                target = next(iter(self.owners))
            candidates = self.owners.get(target)
            preceding = counts.get(target, 0)
            if not candidates:
                # A caption can sit in a separate layout column from its item.
                # A real subfigure with no item needs a placeholder of its own.
                if layout and outer is not None:
                    outer.add_caption(kind, caption)
                continue
            # A single float caption describes the whole collection. Keep
            # it on the first panel, before the other panels in exports.
            shared = kind is None and len(self.captions) == 1
            index = 0 if shared else max(0, preceding - 1)
            if candidates[index].self_ref in used and preceding < len(candidates):
                index = preceding
            owner = candidates[index]
            owner.captions.append(caption.get_ref())
            used.add(owner.self_ref)

        if outer is not None:
            # Expose a representative for the outer caption, never a caption
            # that already belongs to this float.
            for kind, items in self.owners.items():
                outer.add_owner(kind, items[0])


@dataclass
class ParseContext:
    doc: DoclingDocument
    parent: NodeItem | None = None
    formatting: Formatting | None = None
    text_label: DocItemLabel | None = None


class MacroExpansionBudget:
    """Limit the expansion of user-defined macros in one document.

    Each expansion of a ``\\def`` or ``\\newcommand`` macro spends one
    expansion and the length of its result. When a limit is reached, or when
    ``stop_event`` is set because the conversion timed out, no more macros
    expand: the callers keep the remaining text unexpanded.
    """

    def __init__(
        self, max_chars: int, max_expansions: int, stop_event: threading.Event
    ) -> None:
        self.max_chars = max_chars
        self.max_expansions = max_expansions
        self.stop_event = stop_event
        self.chars = 0
        self.expansions = 0
        self._exceeded = False

    def is_stopped(self) -> bool:
        return self.stop_event.is_set()

    def is_exhausted(self) -> bool:
        return self._exceeded or self.stop_event.is_set()

    def remaining_chars(self) -> int:
        return max(0, self.max_chars - self.chars)

    def exceed(self) -> None:
        """Stop all further expansion, with one warning for the document."""
        if self._exceeded:
            return
        self._exceeded = True
        _log.warning(
            "LaTeX macro expansion limit reached "
            f"(max_macro_expansions={self.max_expansions}, "
            f"max_macro_expansion_chars={self.max_chars}). "
            "The remaining macros are kept unexpanded."
        )

    def spend(self, chars: int) -> bool:
        """Record one expansion of ``chars`` characters, if the budget allows it."""
        if self.is_exhausted():
            return False
        if (
            self.expansions + 1 > self.max_expansions
            or self.chars + chars > self.max_chars
        ):
            self.exceed()
            return False
        self.expansions += 1
        self.chars += chars
        return True
