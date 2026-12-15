# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for Office SVG pictures stored in PowerPoint ``asvg:svgBlip`` extLst."""

import warnings
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.util import Inches

from .test_backend_pptx import get_converter

_SVG_NS = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"
_SVG_EXT_URI = "{96DAC541-7B7A-43D3-8B79-37D633B846F1}"
_SVG_BYTES = (
    b'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24">'
    b'<rect width="24" height="24" fill="red"/></svg>'
)


def _svg_blip_xml(r_id: str) -> str:
    return (
        f'<a:extLst><a:ext uri="{_SVG_EXT_URI}">'
        f'<asvg:svgBlip xmlns:asvg="{_SVG_NS}" r:embed="{r_id}"/>'
        "</a:ext></a:extLst>"
    )


def _add_svg_part(path: Path, base: BytesIO, patch_slide) -> None:
    """Copy ``base`` to ``path`` with an embedded SVG part and patched slide XML."""
    with ZipFile(base, "r") as zin, ZipFile(path, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(
                    b"</Types>",
                    b'<Default Extension="svg" ContentType="image/svg+xml"/></Types>',
                )
            elif item.filename == "ppt/slides/_rels/slide1.xml.rels":
                data = data.replace(
                    b"</Relationships>",
                    b'<Relationship Id="rIdSvg" '
                    b'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                    b'relationships/image" Target="../media/icon.svg"/>'
                    b"</Relationships>",
                )
            elif item.filename == "ppt/slides/slide1.xml":
                data = patch_slide(data)
            zout.writestr(item, data)
        zout.writestr("ppt/media/icon.svg", _SVG_BYTES)


def _svg_only_picture_pptx(path: Path) -> None:
    base = BytesIO()
    prs = Presentation()
    prs.slides.add_slide(prs.slide_layouts[6])
    prs.save(base)
    base.seek(0)

    svg_pic = (
        '<p:pic><p:nvPicPr><p:cNvPr id="10" name="Graphic 9"/>'
        "<p:cNvPicPr/><p:nvPr/></p:nvPicPr>"
        "<p:blipFill><a:blip>"
        f"{_svg_blip_xml('rIdSvg')}"
        "</a:blip><a:stretch><a:fillRect/></a:stretch></p:blipFill>"
        '<p:spPr><a:xfrm><a:off x="0" y="0"/>'
        '<a:ext cx="360000" cy="360000"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
    ).encode()

    _add_svg_part(
        path,
        base,
        lambda data: data.replace(b"</p:spTree>", svg_pic + b"</p:spTree>"),
    )


def _svg_filled_shape_pptx(path: Path) -> None:
    from PIL import Image

    png = BytesIO()
    Image.new("RGB", (64, 32), "red").save(png, "PNG")

    base = BytesIO()
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1), Inches(1), Inches(2), Inches(1)
    )
    shape.text_frame.text = "SVG fill"
    _, image_r_id = shape.part.get_or_add_image_part(BytesIO(png.getvalue()))

    blip_fill = etree.Element(qn("a:blipFill"))
    blip = etree.SubElement(blip_fill, qn("a:blip"))
    blip.set(qn("r:embed"), image_r_id)
    etree.SubElement(etree.SubElement(blip_fill, qn("a:stretch")), qn("a:fillRect"))
    shape._element.spPr.find(qn("a:prstGeom")).addnext(blip_fill)
    prs.save(base)
    base.seek(0)

    def patch_slide(data: bytes) -> bytes:
        root = etree.fromstring(data)
        blip_element = root.find(f".//{qn('a:blip')}")
        assert blip_element is not None
        blip_element.attrib.pop(qn("r:embed"))
        ext_lst = etree.SubElement(blip_element, qn("a:extLst"))
        ext = etree.SubElement(ext_lst, qn("a:ext"))
        ext.set("uri", _SVG_EXT_URI)
        svg_blip = etree.SubElement(
            ext, f"{{{_SVG_NS}}}svgBlip", nsmap={"asvg": _SVG_NS}
        )
        svg_blip.set(qn("r:embed"), "rIdSvg")
        return etree.tostring(root, xml_declaration=True, encoding="UTF-8")

    _add_svg_part(path, base, patch_slide)


def _disable_libreoffice(monkeypatch: pytest.MonkeyPatch) -> None:
    import docling.backend.mspowerpoint_backend as _pptx_backend

    monkeypatch.setattr(_pptx_backend, "get_docx_to_pdf_converter", lambda: None)


def test_pptx_svg_only_picture_is_extracted_without_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A p:pic with only an asvg:svgBlip relationship is a real picture.

    PowerPoint writes Office SVG graphics as a p:pic whose a:blip has no
    raster r:embed when the optional PNG fallback is omitted. The backend must
    not skip the shape or report it as a malformed picture.
    """
    _disable_libreoffice(monkeypatch)
    pptx_path = tmp_path / "svg_picture.pptx"
    _svg_only_picture_pptx(pptx_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        doc = get_converter().convert(pptx_path).document

    malformed = [
        str(w.message)
        for w in caught
        if "Skipping malformed picture shape" in str(w.message)
    ]
    assert malformed == []
    assert len(doc.pictures) == 1
    picture = doc.pictures[0]
    assert picture.prov and picture.prov[0].page_no == 1


def test_pptx_svg_picture_fill_is_extracted_without_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A picture-filled shape with only an asvg:svgBlip fill is extracted."""
    _disable_libreoffice(monkeypatch)
    pptx_path = tmp_path / "svg_fill.pptx"
    _svg_filled_shape_pptx(pptx_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        doc = get_converter().convert(pptx_path).document

    user_warnings = [
        str(w.message) for w in caught if issubclass(w.category, UserWarning)
    ]
    assert user_warnings == []
    assert len(doc.pictures) == 1
    assert [t.text for t in doc.texts] == ["SVG fill"]
