# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from base64 import b64decode
from ctypes import c_ushort
from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pypdfium2 as pdfium
from PIL import Image, ImageChops
from pypdfium2 import raw

from docling.backend.docx.drawingml import utils as drawingml_utils
from web.semantic import Chunk, Sentence
from web.word_layout import LayoutError, preview_pdf


def sample_pdf(*, reorder_fonts: bool = False) -> bytes:
    pdf = pdfium.PdfDocument.new()
    font = raw.FPDFText_LoadStandardFont(pdf.raw, b"Helvetica")
    try:
        for lines in [
            ["Chapter One", "First sentence. Second sentence."],
            ["Third sentence.", "Fourth sentence."],
        ]:
            page = pdf.new_page(300, 200)
            try:
                for index, text in enumerate(lines):
                    runs = [(25, text)]
                    if reorder_fonts and text == "First sentence. Second sentence.":
                        runs = [(105, "Second sentence."), (25, "First sentence.")]
                    for x, run in runs:
                        obj = raw.FPDFPageObj_CreateTextObj(pdf.raw, font, 10)
                        utf16 = (c_ushort * (len(run) + 1)).from_buffer_copy(
                            (run + "\0").encode("utf-16-le")
                        )
                        raw.FPDFText_SetText(obj, utf16)
                        raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, x, 170 - 23 * index)
                        raw.FPDFPage_InsertObject(page.raw, obj)
                raw.FPDFPage_GenerateContent(page.raw)
            finally:
                page.close()
        output = BytesIO()
        pdf.save(output)
        return output.getvalue()
    finally:
        raw.FPDFFont_Close(font)
        pdf.close()


class WordLayoutTests(TestCase):
    def test_frame_follows_glyph_positions_when_font_runs_are_reordered(self) -> None:
        text = "First sentence. Second sentence."
        pages = preview_pdf(
            sample_pdf(reorder_fonts=True),
            [Sentence(1, (), 0, text)],
            [Chunk(1, 1, 1, (), text)],
        )
        self.assertEqual([page.chunks for page in pages], [(1,), ()])

    def test_frames_follow_original_lines_and_continue_on_next_page(self) -> None:
        sentences = [
            Sentence(1, (), 0, "First sentence."),
            Sentence(2, (), 0, "Second sentence."),
            Sentence(3, (), 0, "Third sentence."),
            Sentence(4, (), 0, "Fourth sentence."),
        ]
        chunks = [
            Chunk(1, 1, 1, (), "First sentence."),
            Chunk(2, 2, 3, (), "Second sentence.\nThird sentence."),
            Chunk(3, 4, 4, (), "Fourth sentence."),
        ]
        pages = preview_pdf(sample_pdf(), sentences, chunks)
        self.assertEqual([page.chunks for page in pages], [(1, 2), (2, 3)])

        with Image.open(BytesIO(b64decode(pages[0].image))) as image:
            self.assertEqual(image.size, (pages[0].width, pages[0].height))
            self.assertEqual(image.getpixel((100, 30)), (255, 255, 255))
            self.assertTrue(
                any(
                    red < 120 and blue > 120
                    for _, (red, _, blue) in image.getcolors(10_000)
                )
            )

    def test_unmatched_text_returns_no_misleading_preview(self) -> None:
        with self.assertRaises(LayoutError):
            preview_pdf(
                sample_pdf(),
                [Sentence(1, (), 0, "A sentence that is not on the page.")],
                [Chunk(1, 1, 1, (), "A sentence that is not on the page.")],
            )

    def test_interactive_preview_keeps_adjacent_and_cross_page_lines_separate(
        self,
    ) -> None:
        sentences = [
            Sentence(1, (), 0, "First sentence."),
            Sentence(2, (), 0, "Second sentence."),
            Sentence(3, (), 0, "Third sentence."),
        ]
        chunks = [
            Chunk(1, 1, 1, (), sentences[0].text),
            Chunk(2, 2, 3, (), "Second sentence.\nThird sentence."),
        ]
        first, second = preview_pdf(sample_pdf(), sentences, chunks, interactive=True)
        left, right = first.line_boxes
        (continued,) = second.line_boxes
        self.assertEqual((left.chunk, right.chunk, continued.chunk), (1, 2, 2))
        self.assertLessEqual(left.bounds.right, right.bounds.left)
        self.assertGreater(left.bounds.top, right.bounds.top - 1)
        self.assertLess(left.bounds.top, right.bounds.top + 1)
        self.assertLess(continued.bounds.top, right.bounds.top)
        self.assertLessEqual(right.bounds.right, first.width)

        with Image.open(BytesIO(b64decode(first.image))) as image:
            grey_rgb = image.convert("L").convert("RGB")
            self.assertIsNone(ImageChops.difference(image, grey_rgb).getbbox())

    def test_page_limit_rejects_before_rendering(self) -> None:
        with patch("web.word_layout.MAX_LAYOUT_PAGES", 1):
            with self.assertRaisesRegex(LayoutError, "1 页"):
                preview_pdf(sample_pdf(), [], [])

    def test_size_limit_rejects_oversized_page(self) -> None:
        with patch("web.word_layout.MAX_PAGE_PIXELS", 100):
            with self.assertRaisesRegex(LayoutError, "页面尺寸"):
                preview_pdf(sample_pdf(), [], [])

    def test_glyph_limit_rejects_before_collecting_coordinates(self) -> None:
        with patch("web.word_layout.MAX_LAYOUT_GLYPHS", 1):
            with self.assertRaisesRegex(LayoutError, "字符过多"):
                preview_pdf(sample_pdf(), [], [])

    def test_preview_response_budget_rejects_larger_images(self) -> None:
        with patch("web.word_layout.MAX_LAYOUT_BYTES", 1):
            with self.assertRaisesRegex(LayoutError, "预览图片超过"):
                preview_pdf(sample_pdf(), [], [])

    def test_renderer_rejects_output_above_the_configured_byte_limit(self) -> None:
        def write_output(args: list[str], timeout_s: int) -> None:
            directory = Path(args[args.index("--outdir") + 1])
            (directory / "input.pdf").write_bytes(b"%PDF-more-than-the-limit")

        with (
            patch.object(
                drawingml_utils, "get_libreoffice_cmd", return_value="soffice"
            ),
            patch.object(
                drawingml_utils, "_run_hardened_soffice", side_effect=write_output
            ),
            self.assertRaisesRegex(RuntimeError, "exceeded the maximum size"),
        ):
            drawingml_utils.convert_to_modern_format(
                BytesIO(b"input"), "docx", "pdf", max_output_bytes=8
            )
