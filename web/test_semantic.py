# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from unittest import TestCase

from docx import Document

from web.semantic import (
    DocumentInputError,
    Sentence,
    analyze,
    merge_sentences,
    read_word,
    split_sentences,
)


class SemanticTests(TestCase):
    def test_sentence_boundaries_preserve_punctuation(self) -> None:
        self.assertEqual(
            split_sentences("Dr. Lin paid 3.14. “费用已确认！”下一项？还有一项"),  # noqa: RUF001
            ["Dr. Lin paid 3.14.", "“费用已确认！”", "下一项？", "还有一项"],  # noqa: RUF001
        )

    def test_plain_word_outline_keeps_list_numbers_attached(self) -> None:
        word = Document()
        word.add_paragraph("一、考试内容")
        ai = "（一）人工智能基础"  # noqa: RUF001
        python = "（二）Python 编程基础"  # noqa: RUF001
        word.add_paragraph(ai)
        word.add_paragraph("1. 人工智能定义。要求掌握基本概念。")
        word.add_paragraph(python)
        word.add_paragraph("2. Python 数据类型")
        stream = BytesIO()
        word.save(stream)
        sentences = analyze(
            read_word(stream.getvalue(), allow_legacy=False, suffix=".docx")
        )
        self.assertEqual(
            [(s.headings, s.text) for s in sentences],
            [
                (("一、考试内容", ai), "1. 人工智能定义。"),
                (("一、考试内容", ai), "要求掌握基本概念。"),
                (("一、考试内容", python), "2. Python 数据类型"),
            ],
        )

    def test_merge_respects_topic_section_and_length(self) -> None:
        sentences = [
            Sentence(1, ("设备",), 1, "设备已通电。"),
            Sentence(2, ("设备",), 1, "主机启动完成。"),
            Sentence(3, ("设备",), 1, "报销单已提交。"),
            Sentence(4, ("设备",), 2, "报销待审核。"),
        ]
        vectors = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        chunks = merge_sentences(sentences, vectors, threshold=0.8, max_chars=40)
        self.assertEqual([(c.start, c.end) for c in chunks], [(1, 2), (3, 3), (4, 4)])
        self.assertEqual(chunks[0].text, "设备已通电。主机启动完成。")
        chunks = merge_sentences(sentences, vectors, threshold=0.8, max_chars=10)
        self.assertEqual(
            [(c.start, c.end) for c in chunks], [(1, 1), (2, 2), (3, 3), (4, 4)]
        )

    def test_word_upload_retains_headings_lists_and_table(self) -> None:
        word = Document()
        word.add_heading("设备", level=1)
        word.add_paragraph("设备已通电。主机启动完成。")
        word.add_heading("检查", level=2)
        word.add_paragraph("检查连接。", style="List Bullet")
        table = word.add_table(rows=2, cols=1)
        table.cell(0, 0).text = "状态"
        table.cell(1, 0).text = "通过"
        stream = BytesIO()
        word.save(stream)
        document = read_word(stream.getvalue(), allow_legacy=False, suffix=".docx")
        sentences = analyze(document)
        self.assertEqual(
            [s.text for s in sentences[:3]],
            ["设备已通电。", "主机启动完成。", "检查连接。"],
        )
        self.assertEqual(sentences[2].headings, ("设备", "检查"))
        self.assertIn("通过", sentences[3].text)
        self.assertTrue(sentences[3].standalone)

    def test_docx_rejects_non_word_data(self) -> None:
        with self.assertRaisesRegex(DocumentInputError, r"\.docx 格式不符"):
            read_word(b"not a Word file", suffix=".docx", allow_legacy=False)

    def test_legacy_converter_requires_opt_in(self) -> None:
        with self.assertRaisesRegex(DocumentInputError, "未启用旧版 Word 转换"):
            read_word(b"", suffix=".doc", allow_legacy=False)
