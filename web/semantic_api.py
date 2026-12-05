# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
from io import BytesIO
from os import environ
from pathlib import Path
from subprocess import SubprocessError
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from docling.backend.docx.drawingml.utils import convert_to_modern_format
from docling.exceptions import ConversionError
from web.semantic import (
    MAX_UPLOAD_BYTES,
    Chunk,
    DocumentInputError,
    Sentence,
    analyze,
    get_encoder,
    merge_sentences,
    read_word,
)
from web.word_layout import LayoutError, PagePreview, preview_pdf

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/semantic")
processing = Lock()


class Analysis(BaseModel):
    model: str
    threshold: float
    max_chars: int
    sentences: list[Sentence]
    chunks: list[Chunk]
    pages: list[PagePreview] | None = None
    layout_error: str | None = None


class Availability(BaseModel):
    model_ready: bool
    legacy_word: bool


def _model_path() -> Path | None:
    configured = environ.get("DOCLING_WEB_EMBEDDING_DIR")
    if configured:
        path = Path(configured).expanduser()
        if all(
            (path / name).is_file()
            for name in ("config.json", "tokenizer.json", "model.safetensors")
        ):
            return path
    return None


def _allow_legacy() -> bool:
    return environ.get("DOCLING_WEB_ENABLE_LEGACY_WORD") == "1"


@router.get("/status")
def status() -> Availability:
    return Availability(
        model_ready=_model_path() is not None, legacy_word=_allow_legacy()
    )


def _process(
    data: bytes,
    suffix: str,
    model_dir: Path,
    threshold: float,
    max_chars: int,
    include_layout: bool,
    interactive_layout: bool = False,
) -> Analysis:
    with processing:
        try:
            document = read_word(data, suffix=suffix, allow_legacy=_allow_legacy())
            sentences = analyze(document)
        except (ConversionError, DocumentInputError) as exc:
            logger.info("Word conversion was rejected (%s)", type(exc).__name__)
            detail = (
                str(exc)
                if isinstance(exc, DocumentInputError)
                else "无法读取此 Word 文件。请检查文件格式及加密状态。"
            )
            raise HTTPException(status_code=422, detail=detail) from exc

        try:
            vectors = get_encoder(model_dir).encode(sentences)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.exception("Local embedding model failed")
            raise HTTPException(
                status_code=503, detail="本地语义模型加载或计算失败。请检查服务日志。"
            ) from exc
        result = Analysis(
            model="multilingual-e5-small",
            threshold=threshold,
            max_chars=max_chars,
            sentences=sentences,
            chunks=merge_sentences(
                sentences, vectors, threshold=threshold, max_chars=max_chars
            ),
        )
        if include_layout:
            if environ.get("DOCLING_WEB_ENABLE_WORD_LAYOUT") != "1":
                result.layout_error = "此服务尚未启用 Word 原版式预览。"
                return result
            try:
                pdf = convert_to_modern_format(
                    BytesIO(data),
                    suffix[1:],
                    "pdf",
                    timeout_s=45,
                    max_output_bytes=32 * 1024 * 1024,
                )
                result.pages = preview_pdf(
                    pdf.getvalue(),
                    sentences,
                    result.chunks,
                    interactive=interactive_layout,
                )
            except LayoutError as exc:
                result.layout_error = str(exc)
            except (ImportError, OSError, RuntimeError, SubprocessError) as exc:
                logger.warning("Word layout rendering failed (%s)", type(exc).__name__)
                result.layout_error = (
                    "无法渲染 Word 原版式。请检查 LibreOffice 和本机字体。"
                )
        return result


@router.post("/analyze")
async def analyze_word(
    request: Request,
    suffix: Literal[".doc", ".docx"],
    threshold: float = Query(default=0.84, ge=0.70, le=0.98),
    max_chars: int = Query(default=600, ge=50, le=2_000),
    include_layout: bool = False,
    interactive_layout: bool = False,
) -> Analysis:
    if suffix == ".doc" and not _allow_legacy():
        raise HTTPException(
            status_code=422, detail="此服务未启用旧版 Word 转换。请上传 .docx。"
        )
    model_dir = _model_path()
    if model_dir is None:
        raise HTTPException(
            status_code=503,
            detail="本地语义模型尚未配置。请参照 web/README.md 启动工作台。",
        )
    body = bytearray()
    async for block in request.stream():
        if len(body) + len(block) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="文件超过 20 MB。")
        body.extend(block)
    if not body:
        raise HTTPException(status_code=422, detail="文件为空。")
    return await run_in_threadpool(
        _process,
        bytes(body),
        suffix,
        model_dir,
        threshold,
        max_chars,
        include_layout or interactive_layout,
        interactive_layout,
    )
