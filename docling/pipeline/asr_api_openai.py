# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Parse the OpenAI verbose JSON transcription schema."""

from typing import cast

from docling.pipeline.asr_api_response import ApiAsrResponse, ApiAsrSegment, ApiAsrWord


def _parse_words(value: object) -> list[ApiAsrWord]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise RuntimeError("The transcription service returned invalid words")
    words = []
    for word in value:
        if not isinstance(word, dict):
            raise RuntimeError("The transcription service returned invalid words")
        word = cast(dict[str, object], word)
        words.append(
            ApiAsrWord(word.get("word", ""), word.get("start"), word.get("end"))
        )
    return words


def parse_openai_response(answer: dict) -> ApiAsrResponse:
    segments = answer.get("segments")
    if not isinstance(segments, list):
        raise RuntimeError(
            "The transcription service gave no timed segments; it must "
            "support response_format=verbose_json"
        )
    result = []
    for segment in segments:
        if not isinstance(segment, dict):
            raise RuntimeError(
                "The transcription service returned an invalid timed segment"
            )
        result.append(
            ApiAsrSegment(
                text=segment.get("text", ""),
                start=segment.get("start"),
                end=segment.get("end"),
                words=_parse_words(segment.get("words")),
            )
        )
    return ApiAsrResponse(result, _parse_words(answer.get("words")))
