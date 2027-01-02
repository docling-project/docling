# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
from dataclasses import dataclass, field
from io import BytesIO, TextIOWrapper
from pathlib import Path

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
from docling.utils.text_decoding import UTF8_BOM_ENCODING

_log = logging.getLogger(__name__)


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
    """Declarative backend for WebVTT (.vtt) files.

    This parser reads the content of a WebVTT file and converts
    it to a DoclingDocument, following the W3C specs on https://www.w3.org/TR/webvtt1

    Each cue becomes a TextItem and the items are appended to the
    document body by the cue's start time.
    """

    @override
    def __init__(self, in_doc: InputDocument, path_or_stream: BytesIO | Path):
        super().__init__(in_doc, path_or_stream)

        self.content: str = ""
        # The WebVTT file body grammar allows an optional U+FEFF before the
        # "WEBVTT" signature, and keeping it makes verify_signature() reject the
        # file. UTF8_BOM_ENCODING drops it, and reads as utf-8 when there is none.
        try:
            if isinstance(self.path_or_stream, BytesIO):
                self.content = TextIOWrapper(
                    BytesIO(self.path_or_stream.getvalue()), encoding=UTF8_BOM_ENCODING
                ).read()
            if isinstance(self.path_or_stream, Path):
                with open(self.path_or_stream, encoding=UTF8_BOM_ENCODING) as f:
                    self.content = f.read()
        except Exception as e:
            raise DocumentLoadError(
                "Could not initialize the WebVTT backend for file with hash "
                f"{self.document_hash}."
            ) from e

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

                    if component.internal_text.terminator is not None:
                        cue_text.append(AnnotatedPar(items=[]))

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
