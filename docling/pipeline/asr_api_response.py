# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Common, uncoerced response data and validation for remote ASR parsers."""

import math
from dataclasses import dataclass, field

from docling.pipeline.asr_conversation import _ConversationItem, _ConversationWord


@dataclass
class ApiAsrWord:
    text: object
    start: object
    end: object


@dataclass
class ApiAsrSegment:
    text: object
    start: object
    end: object
    words: list[ApiAsrWord] = field(default_factory=list)


@dataclass
class ApiAsrResponse:
    segments: list[ApiAsrSegment]
    words: list[ApiAsrWord] = field(default_factory=list)


def _bounds(start: object, end: object) -> tuple[float, float]:
    for value in (start, end):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise RuntimeError(
                "The transcription service returned invalid timed segment bounds"
            )
    assert isinstance(start, (int, float)) and isinstance(end, (int, float))
    if end < start:
        raise RuntimeError(
            "The transcription service returned invalid timed segment bounds"
        )
    return float(start), float(end)


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise RuntimeError(
            "The transcription service returned invalid timed segment text"
        )
    return value.strip()


def _words(words: list[ApiAsrWord]) -> list[_ConversationWord]:
    result = []
    for word in words:
        start, end = _bounds(word.start, word.end)
        result.append(
            _ConversationWord(text=_text(word.text), start_time=start, end_time=end)
        )
    return result


def normalize_response(response: ApiAsrResponse) -> list[_ConversationItem]:
    """Validate before Pydantic coercion; preserve response order and overlaps."""
    top_level_words = _words(response.words)
    conversation = []
    for segment in response.segments:
        start, end = _bounds(segment.start, segment.end)
        words = _words(segment.words)
        if not words:
            words = [
                word
                for word in top_level_words
                if word.start_time is not None and start <= word.start_time < end
            ]
        conversation.append(
            _ConversationItem(
                text=_text(segment.text), start_time=start, end_time=end, words=words
            )
        )
    return conversation
