# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""A media stream is copied to a temporary file. A failed copy must not stay on disk."""

import errno
import tempfile
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from docling.backend.noop_backend import NoOpBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.asr_model_specs import (
    WHISPER_TINY_MLX,
    WHISPER_TINY_NATIVE,
    WHISPER_TINY_S2T,
)
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.document import InputDocument
from docling.datamodel.pipeline_options import AsrPipelineOptions, VideoPipelineOptions
from docling.pipeline.asr_pipeline import AsrPipeline
from docling.pipeline.asr_transcriber import (
    _AsrModelFactory,
    _MlxWhisperModel,
    _NativeWhisperModel,
    _WhisperS2TModel,
)
from docling.pipeline.base_pipeline import BasePipeline
from docling.pipeline.video_pipeline import VideoPipeline


@pytest.fixture
def temp_dir_on_full_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Let each named temporary file take a few bytes, then report a full disk."""
    create = tempfile.NamedTemporaryFile

    def named_temporary_file(*args: Any, **kwargs: Any) -> Any:
        tmp_file = create(*args, **kwargs)
        write = tmp_file.write

        def write_until_full(data: bytes) -> int:
            write(data[:7])
            raise OSError(errno.ENOSPC, "No space left on device")

        tmp_file.write = write_until_full
        return tmp_file

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", named_temporary_file)
    return tmp_path


def _asr_pipeline(model_class: type, options: Any) -> BasePipeline:
    # A disabled model loads nothing, but it still copies the stream.
    model = model_class(False, None, AcceleratorOptions(), options)
    with patch.object(_AsrModelFactory, "create", return_value=model):
        return AsrPipeline(AsrPipelineOptions())


def _video_pipeline() -> BasePipeline:
    with patch.object(_AsrModelFactory, "create"):
        return VideoPipeline(VideoPipelineOptions())


@pytest.mark.parametrize(
    ("make_pipeline", "input_format", "filename"),
    [
        pytest.param(
            lambda: _asr_pipeline(_NativeWhisperModel, WHISPER_TINY_NATIVE),
            InputFormat.AUDIO,
            "call.wav",
            id="native-whisper",
        ),
        pytest.param(
            lambda: _asr_pipeline(_WhisperS2TModel, WHISPER_TINY_S2T),
            InputFormat.AUDIO,
            "call.wav",
            id="whisper-s2t",
        ),
        pytest.param(
            lambda: _asr_pipeline(_MlxWhisperModel, WHISPER_TINY_MLX),
            InputFormat.AUDIO,
            "call.wav",
            id="mlx-whisper",
        ),
        pytest.param(_video_pipeline, InputFormat.VIDEO, "call.mp4", id="video"),
    ],
)
def test_failed_copy_of_a_stream_leaves_no_file(
    make_pipeline: Callable[[], BasePipeline],
    input_format: InputFormat,
    filename: str,
    temp_dir_on_full_disk: Path,
) -> None:
    in_doc = InputDocument(
        path_or_stream=BytesIO(b"private recording"),
        format=input_format,
        backend=NoOpBackend,
        filename=filename,
    )

    result = make_pipeline().execute(in_doc, raises_on_error=False)

    assert list(temp_dir_on_full_disk.iterdir()) == []
    assert result.status == ConversionStatus.FAILURE
    assert [error.error_message for error in result.errors] == [
        "[Errno 28] No space left on device"
    ]


def test_interrupted_copy_of_a_stream_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C during the copy still reaches the caller, and leaves no file."""
    stream = BytesIO(b"private recording")
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.VIDEO,
        backend=NoOpBackend,
        filename="call.mp4",
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(stream, "getvalue", Mock(side_effect=KeyboardInterrupt))

    with pytest.raises(KeyboardInterrupt):
        _video_pipeline().execute(in_doc, raises_on_error=False)

    assert list(tmp_path.iterdir()) == []
