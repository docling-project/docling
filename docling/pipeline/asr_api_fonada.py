# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Parse Fonada Kapture V3 chunk timestamps without inferring word timings."""

from docling.pipeline.asr_api_response import ApiAsrResponse, ApiAsrSegment


def parse_fonada_response(answer: dict) -> ApiAsrResponse:
    chunks = answer.get("transcript_chunks")
    if not isinstance(chunks, list):
        raise RuntimeError(
            "The transcription service gave no timed transcript_chunks for fonada_v3"
        )
    result = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise RuntimeError(
                "The transcription service returned an invalid timed segment"
            )
        result.append(
            ApiAsrSegment(
                text=chunk.get("text"),
                start=chunk.get("start_s"),
                end=chunk.get("end_s"),
            )
        )
    return ApiAsrResponse(result)
