# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import logging
import re
import unicodedata
from base64 import b64encode
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from itertools import islice, pairwise
from math import isfinite, sqrt
from os import environ
from pathlib import Path
from threading import Lock

import numpy
from fastapi import APIRouter, HTTPException, Query, Request
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import RapidOcrOptions
from docling.datamodel.settings import settings
from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel
from docling.utils.image_utils import check_image_pixels, open_image, to_rgb
from docling.utils.locks import pypdfium2_lock
from docling.utils.pdf_char_geometry import open_pdf
from web.semantic import MAX_UPLOAD_BYTES, Sentence, get_encoder

MAX_IMAGE_PIXELS = 24_000_000
MAX_RENDER_PIXELS = 6_000_000
MAX_RENDER_EDGE = 3_000
MAX_LINES = 2_000
PHOTO_FORMATS = ("JPEG", "PNG", "WEBP")
SENTENCE_END = frozenset("。！？；!?;.…")  # noqa: RUF001
TRAILING_QUOTES = "”’」』】）》\"')]"  # noqa: RUF001
NEW_ITEM = re.compile(
    r"^(?:[•●▪◦]|[-*]\s|[（(]?[一二三四五六七八九十]+[）)、.]|"  # noqa: RUF001
    r"[（(]?\d{1,3}[）)、.](?!\d)|(?:\d{1,2}月\d{1,2}日|\d{1,2}:\d{2})(?:\s|$))"  # noqa: RUF001
)
router = APIRouter(prefix="/api/ocr")
processing = Lock()
logger = logging.getLogger(__name__)


class OcrInputError(ValueError):
    """The upload or requested page cannot be used for OCR."""


@dataclass(frozen=True)
class OcrLine:
    text: str
    confidence: float
    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True)
class OcrSegment:
    text: str
    line_indexes: tuple[int, ...]


@dataclass(frozen=True)
class OcrPage:
    page: int
    page_count: int
    width: int
    height: int
    image: str
    lines: list[OcrLine]
    segments: list[OcrSegment]


def _continues_line(previous: OcrLine, following: OcrLine) -> tuple[bool, bool]:
    """Return whether the layout permits a join and whether it looks like wrapping."""
    before = previous.text.rstrip(TRAILING_QUOTES)
    if not before or before[-1] in SENTENCE_END or NEW_ITEM.match(following.text):
        return False, False

    width = previous.right - previous.left
    next_width = following.right - following.left
    height = previous.bottom - previous.top
    next_height = following.bottom - following.top
    gap = following.top - previous.bottom
    typical_height = min(height, next_height)
    char_width = width / max(1, len(previous.text))
    if (
        typical_height <= 0
        or max(height, next_height) > 1.55 * typical_height
        or not -0.3 * typical_height <= gap <= typical_height
        or abs(previous.left - following.left) > 2.0 * char_width
        or min(previous.right, following.right) <= max(previous.left, following.left)
    ):
        return False, False

    minimum_chars = 16 if before.isascii() else 8
    clear_wrap = gap <= 0.75 * typical_height and (
        (len(before) >= minimum_chars and width >= 0.9 * next_width)
        or before[-1] in ",，、-\u00ad"  # noqa: RUF001
    )
    return True, clear_wrap


def _line_separator(previous: str, following: str) -> str:
    left, right = previous[-1], following[0]
    western = all(
        unicodedata.east_asian_width(char) not in {"W", "F"} for char in (left, right)
    )
    return " " if western and left not in "-/(" and right not in ",.;:!?)]}" else ""


def merge_ocr_lines(
    lines: list[OcrLine],
    *,
    encode: Callable[[list[Sentence]], list[list[float]] | None] | None = None,
) -> list[OcrSegment]:
    if not lines:
        return []

    joins: set[int] = set()
    uncertain: list[int] = []
    for next_index, (previous, following) in enumerate(pairwise(lines), start=1):
        allowed, clear = _continues_line(previous, following)
        if clear:
            joins.add(next_index)
        elif allowed and min(len(previous.text), len(following.text)) >= 4:
            uncertain.append(next_index)

    if encode is not None and uncertain:
        candidates = sorted(
            {index for right in uncertain for index in (right - 1, right)}
        )
        vectors = encode([Sentence(i, (), 0, lines[i].text) for i in candidates])
        if vectors is not None:
            embeddings = dict(zip(candidates, vectors, strict=True))
            for index in uncertain:
                similarity = sum(
                    left * right
                    for left, right in zip(
                        embeddings[index - 1], embeddings[index], strict=True
                    )
                )
                if similarity >= 0.86:
                    joins.add(index)

    segments: list[OcrSegment] = []
    start = 0
    pieces = [lines[0].text]
    for index, line in enumerate(lines[1:], start=1):
        if index in joins:
            if pieces[-1].endswith("\u00ad"):
                pieces[-1] = pieces[-1][:-1]
            else:
                pieces.append(_line_separator(pieces[-1], line.text))
            pieces.append(line.text)
        else:
            segments.append(OcrSegment("".join(pieces), tuple(range(start, index))))
            start, pieces = index, [line.text]
    segments.append(OcrSegment("".join(pieces), tuple(range(start, len(lines)))))
    return segments


def _encode_ocr_lines(sentences: list[Sentence]) -> list[list[float]] | None:
    model_dir = environ.get("DOCLING_WEB_EMBEDDING_DIR")
    if not model_dir:
        return None
    try:
        return get_encoder(Path(model_dir).expanduser()).encode(sentences)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("OCR semantic model unavailable (%s)", type(exc).__name__)
        return None


def normalized_line(
    points: Sequence[Sequence[float]],
    text: str,
    confidence: float,
    size: tuple[int, int],
) -> OcrLine | None:
    text = text.strip()
    if not text or not points or not isfinite(confidence):
        return None
    width, height = size
    if any(len(point) != 2 or not all(isfinite(x) for x in point) for point in points):
        return None

    xs = [min(1.0, max(0.0, point[0] / width)) for point in points]
    ys = [min(1.0, max(0.0, point[1] / height)) for point in points]
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    if left == right or top == bottom:
        return None
    return OcrLine(text, confidence, left, top, right, bottom)


def _render_scale(width: float, height: float, maximum: float) -> float:
    return min(
        maximum,
        MAX_RENDER_EDGE / max(width, height),
        sqrt(MAX_RENDER_PIXELS / (width * height)),
    )


def _read_photo(data: bytes, page_number: int) -> Image.Image:
    if page_number != 1:
        raise OcrInputError("图片只有一页。")
    try:
        with open_image(data, formats=PHOTO_FORMATS) as source:
            try:
                check_image_pixels(source.size, MAX_IMAGE_PIXELS)
            except ValueError as exc:
                raise OcrInputError("图片像素超过 2400 万。") from exc
            with ImageOps.exif_transpose(source) as oriented:
                width, height = oriented.size
                scale = _render_scale(width, height, 1)
                if scale < 1:
                    oriented.thumbnail(
                        (max(1, int(width * scale)), max(1, int(height * scale))),
                        Image.Resampling.LANCZOS,
                    )
                return to_rgb(oriented)
    except (Image.DecompressionBombError, OSError) as exc:
        raise OcrInputError("请上传可读取的 PNG、JPEG、WebP 或 PDF 文件。") from exc


def _read_pdf(data: bytes, page_number: int) -> tuple[Image.Image, int]:
    try:
        with open_pdf(BytesIO(data)) as pdf:
            page_count = len(pdf)
            if not 1 <= page_number <= page_count:
                raise OcrInputError(f"此 PDF 共 {page_count} 页。请选择有效页码。")
            with pypdfium2_lock, closing(pdf[page_number - 1]) as page:
                width, height = page.get_size()
                if not all(
                    isfinite(value) and 1 <= value <= 20_000
                    for value in (width, height)
                ):
                    raise OcrInputError("PDF 页面尺寸超出处理范围。")
                scale = _render_scale(width, height, 2.25)
                with closing(page.render(scale=scale)) as bitmap:
                    return bitmap.to_pil().convert("RGB"), page_count
    except RuntimeError as exc:
        raise OcrInputError("无法读取 PDF。请检查文件是否加密或损坏。") from exc


@contextmanager
def input_page(data: bytes, page_number: int) -> Iterator[tuple[Image.Image, int]]:
    if data.startswith(b"%PDF-"):
        image, count = _read_pdf(data, page_number)
    else:
        image, count = _read_photo(data, page_number), 1
    with image:
        yield image, count


@lru_cache(maxsize=1)
def _ocr_model(artifacts: Path) -> RapidOcrModel:
    return RapidOcrModel(
        enabled=True,
        artifacts_path=artifacts,
        options=RapidOcrOptions(
            backend="torch",
            lang=["ch"],
            rapidocr_params={"Global.max_side_len": MAX_RENDER_EDGE},
        ),
        accelerator_options=AcceleratorOptions(device="cpu"),
    )


def _recognize(data: bytes, page_number: int) -> OcrPage:
    directory = Path(
        environ.get("DOCLING_WEB_OCR_ARTIFACTS_DIR", settings.cache_dir / "models")
    )
    with processing, input_page(data, page_number) as (image, page_count):
        model = _ocr_model(directory)
        result = model.reader(numpy.asarray(image))
        lines: list[OcrLine] = []
        if result.boxes is not None:
            for points, text, confidence in islice(
                zip(result.boxes, result.txts, result.scores), MAX_LINES + 1
            ):
                line = normalized_line(
                    points.tolist(), text, float(confidence), image.size
                )
                if line is not None:
                    lines.append(line)
            if len(result.boxes) > MAX_LINES:
                raise OcrInputError("本页识别区域超过 2000 条。请缩小输入范围。")

        with BytesIO() as buffer:
            image.save(buffer, format="PNG")
            return OcrPage(
                page=page_number,
                page_count=page_count,
                width=image.width,
                height=image.height,
                image=b64encode(buffer.getbuffer()).decode("ascii"),
                lines=lines,
                segments=merge_ocr_lines(lines, encode=_encode_ocr_lines),
            )


@router.post("/page")
async def recognize_page(
    request: Request, page: int = Query(default=1, ge=1)
) -> OcrPage:
    body = bytearray()
    async for block in request.stream():
        if len(body) + len(block) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="文件超过 20 MB。")
        body.extend(block)
    if not body:
        raise HTTPException(status_code=422, detail="文件为空。")
    try:
        return await run_in_threadpool(_recognize, bytes(body), page)
    except OcrInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ImportError, FileNotFoundError) as exc:
        logger.warning("Local OCR dependencies unavailable (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="本地 RapidOCR 模型尚未配置。请参照 web/README.md。",
        ) from exc
