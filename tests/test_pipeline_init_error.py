# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

from docling.backend.abstract_backend import AbstractDocumentBackend
from docling.backend.md_backend import MarkdownDocumentBackend
from docling.datamodel.base_models import (
    ConversionStatus,
    DoclingComponentType,
    InputFormat,
)
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PipelineOptions
from docling.document_converter import DocumentConverter, FormatOption
from docling.pipeline.base_pipeline import BasePipeline


class _FailingInitPipeline(BasePipeline):
    def __init__(self, pipeline_options: PipelineOptions):
        super().__init__(pipeline_options)
        raise RuntimeError("missing model artifacts")

    @classmethod
    def get_default_options(cls) -> PipelineOptions:
        return PipelineOptions()

    @classmethod
    def is_backend_supported(cls, backend: type[AbstractDocumentBackend]) -> bool:
        return True

    def _build_document(self, conv_res: ConversionResult) -> ConversionResult:
        return conv_res

    def _determine_status(self, conv_res: ConversionResult) -> ConversionStatus:
        return conv_res.status


class _TrackingMarkdownBackend(MarkdownDocumentBackend):
    unloaded_files: list[str] = []

    def unload(self) -> None:
        self.unloaded_files.append(self.file.name)
        super().unload()


def test_convert_all_continues_when_pipeline_init_fails_with_raises_on_error_false(
    tmp_path: Path,
) -> None:
    _TrackingMarkdownBackend.unloaded_files = []
    failing_doc = tmp_path / "broken.html"
    failing_doc.write_text("<h1>Broken</h1>", encoding="utf-8")
    md_doc = tmp_path / "next.md"
    md_doc.write_text("# Next document\n\nHello world.", encoding="utf-8")

    converter = DocumentConverter(
        format_options={
            InputFormat.HTML: FormatOption(
                pipeline_cls=_FailingInitPipeline,
                backend=_TrackingMarkdownBackend,
            )
        }
    )

    results = list(converter.convert_all([failing_doc, md_doc], raises_on_error=False))

    assert len(results) == 2

    first, second = results
    assert first.input.file.name == "broken.html"
    assert first.status == ConversionStatus.FAILURE
    assert len(first.errors) == 1
    assert first.errors[0].component_type == DoclingComponentType.PIPELINE
    assert first.errors[0].module_name == "_FailingInitPipeline"
    assert "missing model artifacts" in first.errors[0].error_message
    assert "broken.html" in _TrackingMarkdownBackend.unloaded_files

    assert second.input.file.name == "next.md"
    assert second.status == ConversionStatus.SUCCESS
    assert "Next document" in second.document.export_to_markdown()


def test_convert_all_raises_when_pipeline_init_fails_with_raises_on_error_true(
    tmp_path: Path,
) -> None:
    failing_doc = tmp_path / "broken.html"
    failing_doc.write_text("<h1>Broken</h1>", encoding="utf-8")

    converter = DocumentConverter(
        format_options={
            InputFormat.HTML: FormatOption(
                pipeline_cls=_FailingInitPipeline,
                backend=MarkdownDocumentBackend,
            )
        }
    )

    with pytest.raises(RuntimeError, match="missing model artifacts"):
        list(converter.convert_all([failing_doc], raises_on_error=True))


def test_convert_single_returns_failure_when_pipeline_init_fails_and_raises_on_error_false(
    tmp_path: Path,
) -> None:
    failing_doc = tmp_path / "broken.html"
    failing_doc.write_text("<h1>Broken</h1>", encoding="utf-8")

    converter = DocumentConverter(
        format_options={
            InputFormat.HTML: FormatOption(
                pipeline_cls=_FailingInitPipeline,
                backend=MarkdownDocumentBackend,
            )
        }
    )

    result = converter.convert(failing_doc, raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE
    assert len(result.errors) == 1
    assert result.errors[0].component_type == DoclingComponentType.PIPELINE
    assert result.errors[0].module_name == "_FailingInitPipeline"
    assert "missing model artifacts" in result.errors[0].error_message
