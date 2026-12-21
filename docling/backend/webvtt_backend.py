# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Final

from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    Formatting,
    TrackSource,
)
from docling_core.types.doc.webvtt import (
    WebVTTCueBoldSpan,
    WebVTTCueComponent,
    WebVTTCueComponentWithTerminator,
    WebVTTCueItalicSpan,
    WebVTTCueRubyTextSpan,
    WebVTTCueTextSpan,
    WebVTTCueUnderlineSpan,
    WebVTTCueVoiceSpan,
    WebVTTFile,
)
from typing_extensions import override

from docling.backend.abstract_backend import DeclarativeDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.text_decoding import UTF8_BOM_ENCODING, decode_text

_log = logging.getLogger(__name__)

_SRT_TIME: Final = r"(\d{1,4}):(\d{2}):(\d{2})[,.](\d{3})"
_SRT_TIMING_RE: Final = re.compile(rf"{_SRT_TIME}[ \t]*-->[ \t]*{_SRT_TIME}")
"""A SubRip timing line: the start and end time of a cue.

SubRip puts a comma before the milliseconds, and some tools write a dot. Text
after the end time, such as the ``X1:`` box coordinates, is not kept.
"""

_SRT_MARKUP_RE: Final = re.compile(r"</?(b|i|u|font)\b[^<>]*>|<", re.IGNORECASE)
"""A SubRip formatting tag, or a ``<`` that is text."""

_SRT_POSITION_RE: Final = re.compile(r"\{\\[^{}]*\}")
"""A position or style code such as ``{\\an8}``, which some SubRip files carry."""


def _srt_markup_as_webvtt(match: re.Match[str]) -> str:
    """Return a SubRip formatting tag or a text ``<`` in WebVTT syntax."""
    name = match.group(1)
    if name is None:
        return "&lt;"
    name = name.lower()
    if name == "font":
        # WebVTT has no font tag. The text inside it is kept.
        return ""
    return f"</{name}>" if match.group().startswith("</") else f"<{name}>"


def _srt_to_webvtt(text: str) -> str | None:
    """Rewrite the cues of a SubRip (.srt) file as a WebVTT file.

    A SubRip cue is a block of lines: an optional cue number, the timing line,
    and the cue text. The cue number becomes the cue identifier. The ``<b>``,
    ``<i>`` and ``<u>`` tags are kept, a ``<font>`` tag and a position code are
    left out, and a ``<`` that starts no tag is escaped. A block without a
    timing line is not a cue and is left out.

    Args:
        text: The decoded file content, with LF line terminators.

    Returns:
        The WebVTT file content, or None if the text has no SubRip cue.
    """
    blocks: list[list[str]] = [[]]
    for line in text.split("\n"):
        if line.strip():
            blocks[-1].append(line)
        elif blocks[-1]:
            blocks.append([])
    if not blocks[-1]:
        blocks.pop()

    cues: list[str] = []
    for lines in blocks:
        cue: list[str] = []
        number = lines[0].strip()
        if len(lines) > 1 and number.isascii() and number.isdigit():
            cue.append(number)
            lines = lines[1:]
        timing = _SRT_TIMING_RE.match(lines[0].strip())
        if timing is None:
            continue
        hours, minutes, seconds, millis = timing.groups()[:4]
        start = f"{hours.zfill(2)}:{minutes}:{seconds}.{millis}"
        hours, minutes, seconds, millis = timing.groups()[4:]
        end = f"{hours.zfill(2)}:{minutes}:{seconds}.{millis}"
        cue.append(f"{start} --> {end}")
        for line in lines[1:]:
            line = _SRT_POSITION_RE.sub("", line)
            # An empty line would end the WebVTT cue.
            if line.strip():
                cue.append(_SRT_MARKUP_RE.sub(_srt_markup_as_webvtt, line))
        cues.append("\n".join(cue))

    if not cues:
        return None
    return "WEBVTT\n\n" + "\n\n".join(cues) + "\n"


@dataclass
class AnnotatedText:
    text: str
    voice: str | None = None
    formatting: Formatting | None = None

    def copy_meta(self, text):
        return AnnotatedText(
            text=text,
            voice=self.voice,
            formatting=self.formatting.model_copy() if self.formatting else None,
        )


@dataclass
class AnnotatedPar:
    items: list[AnnotatedText]


class WebVTTDocumentBackend(DeclarativeDocumentBackend):
    """Declarative backend for WebVTT (.vtt) and SubRip (.srt) files.

    This parser reads the content of a WebVTT file and converts
    it to a DoclingDocument, following the W3C specs on https://www.w3.org/TR/webvtt1

    A SubRip file is first rewritten as a WebVTT file, cue by cue.

    Each cue becomes a TextItem and the items are appended to the
    document body by the cue's start time.
    """

    @override
    def __init__(self, in_doc: InputDocument, path_or_stream: BytesIO | Path):
        super().__init__(in_doc, path_or_stream)

        self.content: str = ""
        try:
            self.content = self._read_content(path_or_stream)
        except Exception as e:
            raise DocumentLoadError(
                "Could not initialize the WebVTT backend for file with hash "
                f"{self.document_hash}."
            ) from e

    @staticmethod
    def _read_content(path_or_stream: BytesIO | Path) -> str:
        """Return the WebVTT content of the file.

        A SubRip file is returned rewritten as WebVTT. A file that is neither
        is returned as it is, and is_valid() rejects it.

        Raises:
            DocumentLoadError: If the file is not UTF-8 and holds no SubRip cue.
        """
        # The WebVTT file body grammar allows an optional U+FEFF before the
        # "WEBVTT" signature, and keeping it makes verify_signature() reject the
        # file. UTF8_BOM_ENCODING drops it, and reads as utf-8 when there is none.
        try:
            content = decode_text(path_or_stream, UTF8_BOM_ENCODING)
        except DocumentLoadError:
            # WebVTT is always UTF-8, but SubRip declares no encoding. Such a
            # file is decoded like other plain text, with the cp1252 fallback.
            srt_content = _srt_to_webvtt(decode_text(path_or_stream))
            if srt_content is None:
                raise
            return srt_content
        if WebVTTFile.verify_signature(content):
            return content
        return _srt_to_webvtt(content) or content

    @override
    def is_valid(self) -> bool:
        return WebVTTFile.verify_signature(self.content)

    @classmethod
    @override
    def supports_pagination(cls) -> bool:
        return False

    @override
    def unload(self):
        if isinstance(self.path_or_stream, BytesIO):
            self.path_or_stream.close()
        self.path_or_stream = None

    @classmethod
    @override
    def supported_formats(cls) -> set[InputFormat]:
        return {InputFormat.VTT}

    @override
    def convert(self) -> DoclingDocument:
        _log.debug("Starting WebVTT conversion...")
        if not self.is_valid():
            raise RuntimeError("Invalid WebVTT document.")

        origin = DocumentOrigin(
            filename=self.file.name or "file",
            mimetype="text/vtt",
            binary_hash=self.document_hash,
        )
        doc = DoclingDocument(name=self.file.stem or "file", origin=origin)

        vtt: WebVTTFile = WebVTTFile.parse(self.content)
        cue_text: list[AnnotatedPar] = []
        parents: list[AnnotatedText] = []

        def _extract_components(
            payload: list[WebVTTCueComponentWithTerminator],
        ) -> None:
            nonlocal cue_text, parents
            if not cue_text:
                cue_text.append(AnnotatedPar(items=[]))
            for comp in payload:
                item: AnnotatedText = (
                    parents[-1].copy_meta("") if parents else AnnotatedText(text="")
                )
                component: WebVTTCueComponent = comp.component
                # Ruby text (`<rt>`) is a reading aid for the base text before it,
                # e.g. furigana. Kept, it would be glued to that base text, as in
                # "東京とうきょう", so it is left out like in the Word backend.
                if isinstance(component, WebVTTCueRubyTextSpan):
                    pass
                elif isinstance(component, WebVTTCueTextSpan):
                    item.text = component.text
                    # a line terminator inside a nested span starts a new paragraph,
                    # so the current paragraph is always the last one
                    cue_text[-1].items.append(item)
                else:
                    # configure metadata based on span type
                    if isinstance(component, WebVTTCueBoldSpan):
                        item.formatting = item.formatting or Formatting()
                        item.formatting.bold = True

                    elif isinstance(component, WebVTTCueItalicSpan):
                        item.formatting = item.formatting or Formatting()
                        item.formatting.italic = True

                    elif isinstance(component, WebVTTCueUnderlineSpan):
                        item.formatting = item.formatting or Formatting()
                        item.formatting.underline = True

                    elif isinstance(component, WebVTTCueVoiceSpan):
                        # voice spans cannot be embedded
                        item.voice = component.start_tag.annotation

                    parents.append(item)
                    _extract_components(component.internal_text.components)
                    parents.pop()

                if comp.terminator is not None:
                    cue_text.append(AnnotatedPar(items=[]))

        def _add_text_item(
            text: str,
            formatting: Formatting | None,
            item: AnnotatedText,
            parent=None,
        ):
            track = TrackSource(
                start_time=block.timings.start.seconds,
                end_time=block.timings.end.seconds,
                identifier=identifier,
                voice=item.voice or None,
            )

            doc.add_text(
                label=DocItemLabel.TEXT,
                text=text,
                content_layer=ContentLayer.BODY,
                formatting=formatting,
                parent=parent,
                source=track,
            )

        if vtt.title:
            doc.add_title(vtt.title, content_layer=ContentLayer.BODY)
        track = doc.add_track() if vtt.cue_blocks else None
        for block in vtt.cue_blocks:
            cue_text = []
            parents = []
            identifier = str(block.identifier) if block.identifier else None
            _extract_components(block.payload)
            for par in cue_text:
                if not par.items:
                    continue
                if len(par.items) == 1:
                    item = par.items[0]
                    _add_text_item(
                        text=item.text,
                        formatting=item.formatting,
                        item=item,
                        parent=track,
                    )
                else:
                    group = doc.add_inline_group(
                        "WebVTT cue span",
                        content_layer=ContentLayer.BODY,
                        parent=track,
                    )
                    for item in par.items:
                        _add_text_item(
                            text=item.text,
                            formatting=item.formatting,
                            item=item,
                            parent=group,
                        )

        return doc
