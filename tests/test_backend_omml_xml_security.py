# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""XML security tests for OMML loader helpers."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docling.backend.docx.latex import omml


def test_omml_load_string_does_not_expand_entities(tmp_path: Path) -> None:
    """load_string must not resolve DTD or external file entities."""
    secret = tmp_path / "secret.txt"
    secret.write_text("LEAKED_FILE_SECRET", encoding="utf-8")

    hostile_xml = f"""<!DOCTYPE root [
      <!ENTITY ext SYSTEM "{secret.as_uri()}">
      <!ENTITY internal "EXPANDED_ENTITY">
    ]>
    <root xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
      <m:oMath><m:r><m:t>&internal; &ext;</m:t></m:r></m:oMath>
    </root>"""

    results = list(omml.load_string(hostile_xml))
    joined = " ".join(results)
    assert "EXPANDED" not in joined
    assert "LEAKED" not in joined


def test_omml_load_stream_does_not_expand_entities(tmp_path: Path) -> None:
    """load must not resolve DTD or external file entities from a stream."""
    secret = tmp_path / "secret.txt"
    secret.write_text("LEAKED_FILE_SECRET", encoding="utf-8")

    hostile_xml = f"""<!DOCTYPE root [
      <!ENTITY ext SYSTEM "{secret.as_uri()}">
      <!ENTITY internal "EXPANDED_ENTITY">
    ]>
    <root xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
      <m:oMath><m:r><m:t>&internal; &ext;</m:t></m:r></m:oMath>
    </root>"""

    results = list(omml.load(BytesIO(hostile_xml.encode("utf-8"))))
    joined = " ".join(results)
    assert "EXPANDED" not in joined
    assert "LEAKED" not in joined


def test_omml_loaders_parse_valid_equations() -> None:
    """Safe XML parser preserves normal OMML parsing via load and load_string."""
    valid_xml = (
        '<root xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        "<m:oMath><m:r><m:t>x+y</m:t></m:r></m:oMath>"
        "</root>"
    )

    assert list(omml.load_string(valid_xml)) == ["x+y"]
    assert list(omml.load(BytesIO(valid_xml.encode("utf-8")))) == ["x+y"]
