# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from math import sqrt
from pathlib import Path
from subprocess import SubprocessError

from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    SectionHeaderItem,
    TableItem,
    TextItem,
)
from docling_core.types.io import DocumentStream

from docling.backend.docx.drawingml.utils import convert_to_modern_format
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARS = 300_000
MAX_SENTENCES = 3_000
MAX_TABLE_CELLS = 20_000
# Keep the original fullwidth punctuation when finding sentence boundaries.
END_MARKS = re.compile(r"[。！？!?…]+|\.+")  # noqa: RUF001
CLOSERS = frozenset("”’」』）》】〕\"')]}")  # noqa: RUF001
ABBREVIATION = re.compile(r"\b(?:(?i:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|e\.g|i\.e)|[A-Z])$")
LIST_PREFIX = re.compile(r"\s*[0-9]{1,4}\.(?=\s+\S)")
OUTLINE_TITLE = re.compile(r"[一二三四五六七八九十]+、[^。！？!?；;\n]+")  # noqa: RUF001
OUTLINE_SUBTITLE = re.compile(r"[（(][一二三四五六七八九十]+[）)][^。！？!?；;\n]+")  # noqa: RUF001
OLE_HEADER = bytes.fromhex("d0cf11e0a1b11ae1")


class DocumentInputError(ValueError):
    """An upload could not be processed as a Word document."""


@dataclass(frozen=True)
class Sentence:
    id: int
    headings: tuple[str, ...]
    section: int
    text: str
    separator: str = ""
    standalone: bool = False


@dataclass(frozen=True)
class Chunk:
    id: int
    start: int
    end: int
    headings: tuple[str, ...]
    text: str


def _sentence_parts(text: str) -> Iterator[tuple[str, str]]:
    start = 0
    list_prefix = LIST_PREFIX.match(text)
    for match in END_MARKS.finditer(text, list_prefix.end() if list_prefix else 0):
        end = match.end()
        if match[0] == ".":
            next_char = text[end : end + 1]
            if (next_char.isascii() and next_char.isalnum()) or ABBREVIATION.search(
                text[max(start, end - 16) : end - 1]
            ):
                continue
        while end < len(text) and text[end] in CLOSERS:
            end += 1
        raw = text[start:end]
        stripped = raw.strip()
        if stripped:
            yield stripped, raw[: len(raw) - len(raw.lstrip())]
        start = end
    raw = text[start:]
    stripped = raw.strip()
    if stripped:
        yield stripped, raw[: len(raw) - len(raw.lstrip())]


def split_sentences(text: str) -> list[str]:
    return [sentence for sentence, _ in _sentence_parts(text)]


def read_word(data: bytes, *, suffix: str, allow_legacy: bool) -> DoclingDocument:
    if suffix == ".doc":
        if not allow_legacy:
            raise DocumentInputError("此服务未启用旧版 Word 转换。请上传 .docx。")
        if not data.startswith(OLE_HEADER):
            raise DocumentInputError("文件内容与 .doc 格式不符。")
        try:
            stream = convert_to_modern_format(
                BytesIO(data), "doc", "docx", timeout_s=45
            )
        except (OSError, RuntimeError, SubprocessError) as exc:
            raise DocumentInputError(
                "无法转换此 .doc。请检查文件和 LibreOffice 是否可用。"
            ) from exc
    elif suffix == ".docx":
        if not data.startswith(b"PK\x03\x04"):
            raise DocumentInputError("文件内容与 .docx 格式不符。")
        stream = BytesIO(data)
    else:
        raise DocumentInputError("请选择 .doc 或 .docx 文件。")

    return (
        DocumentConverter(allowed_formats=[InputFormat.DOCX])
        .convert(
            DocumentStream(name="upload.docx", stream=stream),
            max_file_size=MAX_UPLOAD_BYTES,
            max_zip_expanded_size=100 * 1024 * 1024,
        )
        .document
    )


def analyze(document: DoclingDocument) -> list[Sentence]:
    headings: dict[int, str] = {}
    section = 0
    chars = 0
    sentences: list[Sentence] = []
    for item, _ in document.iterate_items():
        heading_level = None
        if isinstance(item, TableItem):
            if item.data.num_rows * item.data.num_cols > MAX_TABLE_CELLS:
                raise DocumentInputError("文档中的表格超过 20,000 个单元格。")
            text = item.export_to_markdown(doc=document)
            parts = iter([(text.strip(), "")])
        elif isinstance(item, TextItem):
            text = item.text
            if isinstance(item, SectionHeaderItem):
                heading_level = item.level
            elif item.label == DocItemLabel.TITLE:
                heading_level = 0
            elif item.label == DocItemLabel.TEXT and len(text) <= 48:
                title = text.strip()
                if OUTLINE_TITLE.fullmatch(title):
                    heading_level = 1
                elif 1 in headings and OUTLINE_SUBTITLE.fullmatch(title):
                    heading_level = 2
            parts = _sentence_parts(text)
        else:
            continue
        chars += len(text)
        if chars > MAX_TEXT_CHARS:
            raise DocumentInputError("文档正文超过 300,000 字符。")
        if heading_level is not None:
            headings = {
                level: title
                for level, title in headings.items()
                if level < heading_level
            }
            headings[heading_level] = text
            section += 1
            continue
        path = tuple(headings.values())
        for index, (sentence, separator) in enumerate(parts):
            if not sentence:
                continue
            if len(sentences) == MAX_SENTENCES:
                raise DocumentInputError("文档超过 3,000 个语句或表格。")
            sentences.append(
                Sentence(
                    id=len(sentences) + 1,
                    headings=path,
                    section=section,
                    text=sentence,
                    separator="\n" if index == 0 else separator,
                    standalone=isinstance(item, TableItem),
                )
            )
    if not sentences:
        raise DocumentInputError("未找到可切分的正文。请检查文档是否只有图片或标题。")
    return sentences


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def merge_sentences(
    sentences: list[Sentence],
    vectors: list[list[float]],
    *,
    threshold: float,
    max_chars: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[Sentence] = []
    total: list[float] = []
    previous: list[float] = []
    chars = 0

    def finish_chunk() -> None:
        first = current[0]
        text = first.text + "".join(s.separator + s.text for s in current[1:])
        chunks.append(
            Chunk(len(chunks) + 1, first.id, current[-1].id, first.headings, text)
        )

    for sentence, vector in zip(sentences, vectors, strict=True):
        if current:
            same_section = sentence.section == current[0].section
            fits = chars + len(sentence.separator) + len(sentence.text) <= max_chars
            can_merge = (
                same_section
                and fits
                and not (sentence.standalone or current[-1].standalone)
            )
            if can_merge:
                magnitude = sqrt(_dot(total, total))
                can_merge = (
                    magnitude > 0
                    and _dot(total, vector) >= threshold * magnitude
                    and _dot(previous, vector) >= threshold
                )
            if not can_merge:
                finish_chunk()
                current = []
        if current:
            total = [a + b for a, b in zip(total, vector, strict=True)]
            chars += len(sentence.separator) + len(sentence.text)
        else:
            total = vector.copy()
            chars = len(sentence.text)
        current.append(sentence)
        previous = vector
    if current:
        finish_chunk()
    return chunks


class SemanticEncoder:
    """Run multilingual E5 from model files on this machine."""

    def __init__(self, model_dir: Path) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
        ).eval()

    def encode(self, sentences: list[Sentence]) -> list[list[float]]:
        import torch

        vectors: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(sentences), 16):
                batch = [
                    f"query: {sentence.text}"
                    for sentence in sentences[start : start + 16]
                ]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                output = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                average = (output * mask).sum(dim=1) / mask.sum(dim=1)
                vectors.extend(torch.nn.functional.normalize(average).tolist())
        return vectors


@lru_cache(maxsize=1)
def get_encoder(model_dir: Path) -> SemanticEncoder:
    return SemanticEncoder(model_dir)
