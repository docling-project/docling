# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""PDFium is not thread-safe, so LaTeX figures must render under the shared lock."""

from pathlib import Path

import pypdfium2
import pytest
from PIL import Image

from docling.backend.latex.engines import tectonic
from docling.backend.latex.engines.tectonic import TectonicEngine
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter
from docling.utils.locks import pypdfium2_lock


@pytest.fixture
def lock_states(monkeypatch) -> list[bool]:
    """Record whether the shared lock is held each time PDFium opens or closes a file."""
    states: list[bool] = []
    for name in ("__init__", "close"):
        original = getattr(pypdfium2.PdfDocument, name)

        def recorded(self, *args, _original=original, **kwargs):
            states.append(pypdfium2_lock.locked())
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(pypdfium2.PdfDocument, name, recorded)
    return states


def _save_pdf(path: Path) -> None:
    Image.new("RGB", (100, 80), "black").save(path, "PDF", resolution=72)


def test_includegraphics_pdf_renders_under_the_shared_lock(tmp_path, lock_states):
    _save_pdf(tmp_path / "figure.pdf")
    source = tmp_path / "main.tex"
    source.write_text(
        r"\documentclass{article}\begin{document}"
        r"\includegraphics{figure.pdf}\end{document}"
    )

    result = DocumentConverter(allowed_formats=[InputFormat.LATEX]).convert(source)

    image = result.document.pictures[0].image
    assert image is not None
    assert (image.size.width, image.size.height) == (200, 160)
    assert lock_states == [True, True]
    assert not pypdfium2_lock.locked()


def test_tectonic_renders_under_the_shared_lock(monkeypatch, lock_states):
    monkeypatch.setattr(tectonic.shutil, "which", lambda _name: "/usr/bin/tectonic")
    monkeypatch.setattr(
        tectonic.subprocess,
        "run",
        lambda _cmd, *, cwd, **_kwargs: _save_pdf(Path(cwd) / "diagram.pdf"),
    )

    image = TectonicEngine().render(r"\begin{tikzpicture}\end{tikzpicture}")

    assert image is not None
    assert lock_states == [True, True]
    assert not pypdfium2_lock.locked()
