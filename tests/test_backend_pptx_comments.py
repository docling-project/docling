# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import zipfile
from pathlib import Path

from docling_core.types.doc import ContentLayer
from pptx import Presentation

from .test_backend_pptx import get_converter

_MODERN_COMMENT_NS = "http://schemas.microsoft.com/office/powerpoint/2018/8/main"


def _add_modern_comments(pptx_path: Path, out_path: Path) -> None:
    """Copy a deck and attach Office 365 modern comments to its first slide."""
    authors = (
        f'<p188:authorLst xmlns:p188="{_MODERN_COMMENT_NS}">'
        '<p188:author id="{A1}" name="Jane Doe" initials="JD" userId="jd" '
        'providerId="None"/>'
        '<p188:author id="{A2}" name="John Roe" initials="JR" userId="jr" '
        'providerId="None"/>'
        "</p188:authorLst>"
    )
    comments = (
        f'<p188:cmLst xmlns:p188="{_MODERN_COMMENT_NS}" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<p188:cm id="{C1}" authorId="{A1}" created="2026-10-01T12:00:00Z">'
        "<p188:txBody><a:bodyPr/><a:lstStyle/>"
        "<a:p><a:r><a:t>Clarify anonymous </a:t></a:r>"
        "<a:r><a:t>profile availability</a:t></a:r></a:p>"
        "</p188:txBody>"
        "<p188:replyLst>"
        '<p188:reply id="{R1}" authorId="{A2}" created="2026-10-01T12:05:00Z">'
        "<p188:txBody><a:bodyPr/><a:lstStyle/>"
        "<a:p><a:r><a:t>Confirmed with PM</a:t></a:r></a:p></p188:txBody>"
        "</p188:reply>"
        "</p188:replyLst>"
        "</p188:cm>"
        '<p188:cm id="{C2}" authorId="{A2}" created="2026-10-02T09:00:00Z">'
        "<p188:txBody><a:bodyPr/><a:lstStyle/>"
        "<a:p><a:r><a:t>Second thread</a:t></a:r></a:p></p188:txBody>"
        "</p188:cm>"
        "</p188:cmLst>"
    )
    with zipfile.ZipFile(pptx_path) as zin, zipfile.ZipFile(out_path, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(
                    b"</Types>",
                    b'<Override PartName="/ppt/authors.xml" '
                    b'ContentType="application/vnd.ms-powerpoint.authors+xml"/>'
                    b'<Override PartName="/ppt/comments/modernComment_1.xml" '
                    b'ContentType="application/vnd.ms-powerpoint.comments+xml"/>'
                    b"</Types>",
                )
            elif item.filename == "ppt/_rels/presentation.xml.rels":
                data = data.replace(
                    b"</Relationships>",
                    b'<Relationship Id="rId90" Type="http://schemas.microsoft.com'
                    b'/office/2018/10/relationships/authors" Target="authors.xml"/>'
                    b"</Relationships>",
                )
            elif item.filename == "ppt/slides/_rels/slide1.xml.rels":
                data = data.replace(
                    b"</Relationships>",
                    b'<Relationship Id="rId91" Type="http://schemas.microsoft.com'
                    b'/office/2018/10/relationships/comments" '
                    b'Target="../comments/modernComment_1.xml"/>'
                    b"</Relationships>",
                )
            zout.writestr(item, data)
        zout.writestr("ppt/authors.xml", authors)
        zout.writestr("ppt/comments/modernComment_1.xml", comments)


def test_modern_comments_extraction(tmp_path: Path) -> None:
    """Office 365 modern comments and their replies are extracted."""
    prs = Presentation()
    prs.slides.add_slide(prs.slide_layouts[6])
    base_path = tmp_path / "base.pptx"
    prs.save(base_path)
    pptx_path = tmp_path / "modern_comments.pptx"
    _add_modern_comments(base_path, pptx_path)

    doc = get_converter().convert(pptx_path).document

    comment_groups = [g for g in doc.groups if g.name.startswith("comment-")]
    assert [g.name for g in comment_groups] == [
        "comment-slide1-1",
        "comment-slide1-2",
    ]
    assert all(g.content_layer == ContentLayer.NOTES for g in comment_groups)

    thread = [doc.texts[int(c.cref.split("/")[-1])] for c in comment_groups[0].children]
    assert [t.text for t in thread] == [
        "[author: Jane Doe (JD), time: 2026-10-01T12:00:00Z]: "
        "Clarify anonymous profile availability",
        "[author: John Roe (JR), time: 2026-10-01T12:05:00Z]: Confirmed with PM",
    ]
    assert all(t.content_layer == ContentLayer.NOTES for t in thread)

    second = [doc.texts[int(c.cref.split("/")[-1])] for c in comment_groups[1].children]
    assert [t.text for t in second] == [
        "[author: John Roe (JR), time: 2026-10-02T09:00:00Z]: Second thread"
    ]
