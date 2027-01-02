# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import pypdfium2 as pdfium
from PIL import Image

from web.ocr_review import (
    OcrInputError,
    OcrLine,
    input_page,
    merge_ocr_lines,
    normalized_line,
)
from web.semantic import Sentence


def line(text: str, top: float, right: float, left: float = 0.12) -> OcrLine:
    return OcrLine(text, 0.99, left, top, right, top + 0.03)


class OcrReviewTests(TestCase):
    def test_wrapped_chinese_sentence_keeps_both_source_boxes(self) -> None:
        lines = [
            line("我现在需要用钱。你尽快给我", 0.10, 0.78),
            line("一下。", 0.14, 0.31),
            line("下一句单独显示。", 0.18, 0.61),
        ]
        self.assertEqual(
            [(item.text, item.line_indexes) for item in merge_ocr_lines(lines)],
            [("我现在需要用钱。你尽快给我一下。", (0, 1)), ("下一句单独显示。", (2,))],
        )

    def test_wrapped_english_sentence_keeps_word_spacing(self) -> None:
        lines = [
            line("The review includes changes to the", 0.10, 0.78),
            line("document layout.", 0.14, 0.47),
        ]
        self.assertEqual(
            merge_ocr_lines(lines)[0].text,
            "The review includes changes to the document layout.",
        )

    def test_adjacent_list_items_and_separate_message_stay_separate(self) -> None:
        lines = [
            line("1. 第一条独立检查记录", 0.10, 0.66),
            line("2. 第二条独立检查记录", 0.14, 0.67),
            line("另一条相隔较远的消息", 0.32, 0.68),
            line("另一栏的补充文字", 0.36, 0.98, 0.68),
        ]
        self.assertEqual(
            [item.line_indexes for item in merge_ocr_lines(lines)],
            [(0,), (1,), (2,), (3,)],
        )

    def test_borderline_wrap_uses_meaning_after_checking_layout(self) -> None:
        lines = [
            line("设备初始化", 0.10, 0.39),
            line("完成后再连接网络。", 0.15, 0.63),
        ]

        def same_topic(_sentences: list[Sentence]) -> list[list[float]]:
            return [[1.0, 0.0], [1.0, 0.0]]

        def different_topics(_sentences: list[Sentence]) -> list[list[float]]:
            return [[1.0, 0.0], [0.0, 1.0]]

        self.assertEqual(
            merge_ocr_lines(lines, encode=same_topic)[0].line_indexes, (0, 1)
        )
        self.assertEqual(
            [s.line_indexes for s in merge_ocr_lines(lines, encode=different_topics)],
            [(0,), (1,)],
        )

    def test_original_coordinates_are_clipped_to_the_preview(self) -> None:
        line = normalized_line(
            [(10, -5), (580, 4), (648, 35), (10, 30)], "识别文字", 0.9, (640, 320)
        )
        self.assertIsNotNone(line)
        assert line is not None
        self.assertEqual(line.text, "识别文字")
        self.assertEqual(
            (line.left, line.top, line.right, line.bottom),
            (10 / 640, 0.0, 1.0, 35 / 320),
        )
        self.assertIsNone(normalized_line([(0, 0), (0, 0)], "无区域", 0.9, (640, 320)))

    def test_only_requested_pdf_page_is_rendered(self) -> None:
        pdf = pdfium.PdfDocument.new()
        try:
            pdf.new_page(100, 200).close()
            pdf.new_page(200, 100).close()
            result = BytesIO()
            pdf.save(result)
        finally:
            pdf.close()
        with input_page(result.getvalue(), 2) as (image, page_count):
            self.assertEqual(page_count, 2)
            self.assertEqual(image.width, 2 * image.height)
        with self.assertRaisesRegex(OcrInputError, "共 2 页"):
            with input_page(result.getvalue(), 3):
                self.fail("accepted an out-of-range page")

    def test_oversized_image_is_rejected_before_decoding(self) -> None:
        data = BytesIO()
        with Image.new("RGB", (11, 10)) as image:
            image.save(data, format="PNG")
        with patch("web.ocr_review.MAX_IMAGE_PIXELS", 100):
            with self.assertRaisesRegex(OcrInputError, "图片像素"):
                with input_page(data.getvalue(), 1):
                    self.fail("decoded an oversized image")
