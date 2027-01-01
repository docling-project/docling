# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Fixed request fields and parsers selected by the explicit ASR schema."""

from collections.abc import Callable
from dataclasses import dataclass

from docling.datamodel.pipeline_options_asr_model import AsrResponseSchema
from docling.pipeline.asr_api_fonada import parse_fonada_response
from docling.pipeline.asr_api_openai import parse_openai_response
from docling.pipeline.asr_api_response import ApiAsrResponse


@dataclass(frozen=True)
class ApiAsrSchema:
    form_fields: tuple[tuple[str, str], ...]
    parser: Callable[[dict], ApiAsrResponse]


ASR_SCHEMAS = {
    AsrResponseSchema.OPENAI_VERBOSE_JSON: ApiAsrSchema(
        (("response_format", "verbose_json"),), parse_openai_response
    ),
    AsrResponseSchema.FONADA_V3: ApiAsrSchema((), parse_fonada_response),
}
