# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO
from pathlib import Path

import pytest
from doclang import validate
from docling_core.transforms.serializer.doclang import (
    DocLangDocSerializer,
    DocLangParams,
)
from docling_core.transforms.serializer.latex import LaTeXParams
from docling_core.types.doc import ContentLayer, DocItemLabel, GroupLabel
from docling_core.types.doc.document import PictureMeta

from docling.backend.latex_backend import LatexDocumentBackend
from docling.datamodel.backend_options import LatexBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult, DoclingDocument, InputDocument
from docling.document_converter import DocumentConverter

from ..test_data_gen_flag import GEN_TEST_DATA
from ..verify_utils import verify_document, verify_export
from .latex_serializer import (
    SourceDocLangSerializer,
    SourceLaTeXDocSerializer,
    SourceLaTeXInlineSerializer,
)

GENERATE = GEN_TEST_DATA
LATEX_DATA_DIR = Path("./tests/data/latex/sources/")


def _make_tikz_backend(
    latex_content: bytes, monkeypatch, render_impl
) -> LatexDocumentBackend:
    from docling.backend.latex.engines import tectonic

    def fake_init(self, timeout=60.0, allow_shell_escape=True):
        self.timeout = timeout
        self.allow_shell_escape = allow_shell_escape
        self._is_available = True
        self.binary_path = Path("/usr/bin/tectonic")

    monkeypatch.setattr(tectonic.TectonicEngine, "__init__", fake_init)
    monkeypatch.setattr(tectonic.TectonicEngine, "render", render_impl)

    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    return LatexDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(latex_content),
        options=LatexBackendOptions(
            tikz_engine="tectonic", tikz_engine_trusted_input=True
        ),
    )


def test_latex_caption():
    """Test caption macro parsing via includegraphics"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\includegraphics{test.png}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    # includegraphics creates a caption with the image path
    caption_items = [t for t in doc.texts if t.label == DocItemLabel.CAPTION]
    assert len(caption_items) >= 1
    assert "test.png" in caption_items[0].text


def test_latex_includegraphics():
    """Test includegraphics with actual image file"""
    import tempfile
    from pathlib import Path

    from PIL import Image as PILImage

    # Create a temporary directory and test image
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        tex_file = tmpdir_path / "test.tex"
        img_file = tmpdir_path / "test_image.png"

        # Create a simple test image with known DPI
        test_img = PILImage.new("RGB", (100, 50), color="red")
        test_img.save(img_file, dpi=(96, 96))

        latex_content = b"""
        \\documentclass{article}
        \\begin{document}
        \\includegraphics{test_image.png}
        \\end{document}
        """

        # Write LaTeX content to file
        tex_file.write_bytes(latex_content)

        in_doc = InputDocument(
            path_or_stream=tex_file,
            format=InputFormat.LATEX,
            backend=LatexDocumentBackend,
            filename="test.tex",
        )
        backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=tex_file)
        doc = backend.convert()

        # Verify picture was created
        assert len(doc.pictures) >= 1
        picture = doc.pictures[0]

        # Verify image was embedded (not None)
        assert picture.image is not None

        # Verify caption was created
        assert len(picture.captions) >= 1
        assert "test_image.png" in picture.captions[0].resolve(doc).text


def test_latex_includegraphics_cmyk_jpeg(tmp_path: Path):
    """A CMYK JPEG figure keeps its image; PNG cannot store CMYK."""
    from PIL import Image as PILImage

    PILImage.new("CMYK", (100, 50), (0, 255, 255, 0)).save(tmp_path / "fig.jpg")
    tex_file = tmp_path / "test.tex"
    tex_file.write_bytes(
        b"\\documentclass{article}\n\\begin{document}\n"
        b"\\includegraphics{fig.jpg}\n\\end{document}\n"
    )

    in_doc = InputDocument(
        path_or_stream=tex_file,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=tex_file).convert()

    assert len(doc.pictures) == 1
    image = doc.pictures[0].get_image(doc)
    assert image is not None
    assert image.mode == "RGB"
    assert image.getpixel((50, 25)) == (255, 0, 0)


def test_latex_includegraphics_missing_image():
    """Test includegraphics gracefully handles missing images"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\includegraphics{nonexistent_image.png}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    # Picture should still be created with caption
    assert len(doc.pictures) >= 1
    picture = doc.pictures[0]

    # Image should be None (couldn't load)
    assert picture.image is None

    # Caption should still exist
    assert len(picture.captions) >= 1
    assert "nonexistent_image.png" in picture.captions[0].resolve(doc).text


def test_latex_figure_environment():
    """Test figure environment parsing"""
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    \\begin{figure}
    \\includegraphics{test.png}
    \\caption{Test figure}
    \\end{figure}
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    assert len(doc.pictures) >= 1
    captions = [t for t in doc.texts if t.label == DocItemLabel.CAPTION]
    assert len(captions) >= 1


def test_latex_figure_with_caption():
    """Test that figure environment properly groups caption and image"""
    latex_content = b"""\\documentclass{article}
\\begin{document}
\\begin{figure}
\\includegraphics{test.png}
\\caption{This is a test figure caption}
\\label{fig:test}
\\end{figure}
\\end{document}
"""
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    # Should have a figure group
    figure_groups = [g for g in doc.groups if g.name == "figure"]
    assert len(figure_groups) >= 1

    assert len(doc.pictures) == 1
    assert [ref.resolve(doc).text for ref in doc.pictures[0].captions] == [
        "This is a test figure caption"
    ]


@pytest.mark.parametrize(
    "command",
    [
        r"\caption{A $x$ caption}",
        r"\caption[Short]{A $x$ caption}",
        r"\caption*{A $x$ caption}",
    ],
)
@pytest.mark.parametrize("caption_first", [False, True])
def test_latex_figure_caption_keeps_inline_formula(
    command: str, caption_first: bool, tmp_path: Path
):
    figure_content = (
        f"{command}\n\\includegraphics{{plot.png}}"
        if caption_first
        else f"\\includegraphics{{plot.png}}\n{command}"
    )
    latex_content = (
        "\\documentclass{article}\n\\begin{document}\n"
        f"\\begin{{figure}}\n{figure_content}\n\\end{{figure}}\n"
        "\\end{document}"
    ).encode()
    stream = BytesIO(latex_content)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="caption.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()

    assert len(doc.pictures) == 1
    assert len(doc.pictures[0].captions) == 1
    caption = doc.pictures[0].captions[0].resolve(doc)
    assert caption.label == DocItemLabel.CAPTION
    assert caption.text == ""
    assert [
        item.text
        for item, _ in doc.iterate_items(root=caption)
        if item.label == DocItemLabel.FORMULA
    ] == ["x"]

    public_dclg = doc.export_to_doclang()
    assert "<caption>" in public_dclg
    assert (
        "<formula>x</formula>"
        in public_dclg.split("<caption>", 1)[1].split("</caption>", 1)[0]
    )
    valid_dclg = (
        DocLangDocSerializer(
            doc=doc,
            params=DocLangParams(
                layers={
                    ContentLayer.BODY,
                    ContentLayer.FURNITURE,
                    ContentLayer.BACKGROUND,
                }
            ),
        )
        .serialize()
        .text
    )
    public_path = tmp_path / "public-caption.dclg"
    public_path.write_text(valid_dclg, encoding="utf-8")
    validate(public_path, allow_empty_namespace=True, xsd_only=True)

    figcaption = (
        doc.export_to_html().split("<figcaption>", 1)[1].split("</figcaption>", 1)[0]
    )
    assert "A" in figcaption
    assert '<annotation encoding="TeX">x</annotation>' in figcaption

    dclg = (
        SourceDocLangSerializer(
            doc=doc,
            params=DocLangParams(
                layers={
                    ContentLayer.BODY,
                    ContentLayer.FURNITURE,
                    ContentLayer.BACKGROUND,
                }
            ),
        )
        .serialize()
        .text
    )
    assert "<caption>" in dclg
    assert "<formula>x</formula>" in dclg
    assert "Short" not in dclg
    path = tmp_path / "caption.dclg"
    path.write_text(dclg, encoding="utf-8")
    validate(path, allow_empty_namespace=True, xsd_only=True)

    parsed = (
        SourceLaTeXDocSerializer(
            doc=doc,
            params=LaTeXParams(include_annotations=False, enable_chart_tables=False),
            inline_serializer=SourceLaTeXInlineSerializer(),
        )
        .serialize()
        .text
    )
    assert r"\caption{A $x$ caption}" in parsed


def test_latex_captionof_keeps_inline_formula():
    source = (
        rb"\documentclass{article}\begin{document}\begin{minipage}{0.5\textwidth}"
        rb"\begin{tabular}{l}a\\\end{tabular}\captionof{table}{Result $x$}"
        rb"\end{minipage}\end{document}"
    )
    stream = BytesIO(source)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="captionof.tex",
    )
    doc = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()
    captions = [item for item in doc.texts if item.label == DocItemLabel.CAPTION]
    assert len(captions) == 1
    assert [
        item.text
        for item, _ in doc.iterate_items(root=captions[0])
        if item.label == DocItemLabel.FORMULA
    ] == ["x"]


def test_latex_label_inside_caption_does_not_split_it():
    source = (
        rb"\documentclass{article}\begin{document}"
        rb"\begin{figure}\includegraphics{plot.png}"
        rb"\caption{Result\label{fig:result} of $x$}"
        rb"\end{figure}\end{document}"
    )
    stream = BytesIO(source)
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="caption-label.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=stream)
    doc = backend.convert()

    assert backend.labels["fig:result"]
    assert len(doc.pictures[0].captions) == 1
    caption = doc.pictures[0].captions[0].resolve(doc)
    assert [
        item.text
        for item, _ in doc.iterate_items(root=caption)
        if item.label == DocItemLabel.FORMULA
    ] == ["x"]


def test_latex_tikzpicture_atomic_capture():
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    Before.
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \node at (0.5,0.5) {A};
    \end{tikzpicture}
    After.
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    tikz_pictures = [
        p
        for p in doc.pictures
        if p.meta and isinstance(p.meta, PictureMeta) and p.meta.code is not None
    ]
    assert len(tikz_pictures) >= 1
    assert any(
        "\\begin{tikzpicture}" in p.meta.code.text
        for p in tikz_pictures
        if p.meta and p.meta.code
    )
    assert any(
        "\\end{tikzpicture}" in p.meta.code.text
        for p in tikz_pictures
        if p.meta and p.meta.code
    )
    non_code_text = " ".join(t.text for t in doc.texts)

    assert "Before" in non_code_text
    assert "After" in non_code_text


def test_latex_tikzpicture_nested_atomic_capture():
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \begin{tikzpicture}
    \draw (2,2) -- (3,3);
    \end{tikzpicture}
    \end{tikzpicture}
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    tikz_pictures = [
        p
        for p in doc.pictures
        if p.meta and isinstance(p.meta, PictureMeta) and p.meta.code is not None
    ]
    assert len(tikz_pictures) >= 1
    captured = "\n".join(
        p.meta.code.text for p in tikz_pictures if p.meta and p.meta.code
    )

    assert captured.count("\\begin{tikzpicture}") >= 2
    assert captured.count("\\end{tikzpicture}") >= 2


def test_latex_tikzpicture_inside_figure_does_not_nest_figure_group():
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{figure}
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \end{tikzpicture}
    \end{figure}
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    figure_groups = [g for g in doc.groups if g.name == "figure"]
    assert len(figure_groups) == 1


def test_latex_tikzpicture_end_with_whitespace_is_atomic():
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \end { tikzpicture }
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))
    doc = backend.convert()

    tikz_pictures = [
        p
        for p in doc.pictures
        if p.meta and isinstance(p.meta, PictureMeta) and p.meta.code is not None
    ]
    assert len(tikz_pictures) >= 1
    assert any(
        "\\end { tikzpicture }" in picture.meta.code.text
        for picture in tikz_pictures
        if picture.meta and picture.meta.code
    )


def test_latex_tikzpicture_unclosed_warns_and_falls_back(caplog):
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    with caplog.at_level(
        "WARNING", logger="docling.backend.latex.handlers.environments"
    ):
        backend = LatexDocumentBackend(
            in_doc=in_doc, path_or_stream=BytesIO(latex_content)
        )
        doc = backend.convert()

    assert any(
        "tikzpicture extraction failed" in record.message for record in caplog.records
    )
    assert not any(
        p.meta and isinstance(p.meta, PictureMeta) and p.meta.code is not None
        for p in doc.pictures
    )
    md = doc.export_to_markdown()
    assert "(0,0)" in md
    assert "(1,1)" in md


def test_latex_tikzpicture_fallback_preserves_text_label(monkeypatch):
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    test
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))

    class DummyNode:
        def __init__(self):
            self.nodelist = []

    captured = {"label": None}

    def fake_extract(_node):
        return None

    def fake_process_nodes(nodes, doc, parent, formatting, text_label):
        captured["label"] = text_label

    monkeypatch.setattr(backend, "_extract_tikzpicture_atomic", fake_extract)
    monkeypatch.setattr(backend, "_process_nodes", fake_process_nodes)

    backend._process_tikzpicture(
        DummyNode(),
        DoclingDocument(name="dummy"),
        text_label=DocItemLabel.LIST_ITEM,
    )

    assert captured["label"] == DocItemLabel.LIST_ITEM


def test_latex_tikzpicture_tectonic_none_falls_back_to_code(monkeypatch):
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \end{tikzpicture}
    \end{document}
    """

    def fake_render(self, tikz_code, preamble="", source_root=None):
        return None

    backend = _make_tikz_backend(latex_content, monkeypatch, fake_render)
    doc = backend.convert()

    assert len(doc.pictures) >= 1
    picture = doc.pictures[0]
    assert picture.image is None
    assert picture.meta is not None
    assert picture.meta.code is not None
    assert "\\begin{tikzpicture}" in picture.meta.code.text
    assert picture.meta.code.language.name == "TIKZ"


def test_latex_tikzpicture_tectonic_exception_falls_back_to_code(monkeypatch):
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \end{tikzpicture}
    \end{document}
    """

    def fake_render(self, tikz_code, preamble="", source_root=None):
        raise RuntimeError("render failed")

    backend = _make_tikz_backend(latex_content, monkeypatch, fake_render)
    doc = backend.convert()

    assert len(doc.pictures) >= 1
    picture = doc.pictures[0]
    assert picture.image is None
    assert picture.meta is not None
    assert picture.meta.code is not None
    assert "\\draw (0,0) -- (1,1);" in picture.meta.code.text
    assert picture.meta.code.language.name == "TIKZ"


def test_latex_tikzpicture_file_backed_render_receives_source_root(
    monkeypatch, tmp_path
):
    tex_file = tmp_path / "main.tex"
    tex_file.write_text(
        r"""
    \documentclass{article}
    \begin{document}
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \end{tikzpicture}
    \end{document}
    """,
        encoding="utf-8",
    )

    captured = {}

    def fake_init(self, timeout=60.0, allow_shell_escape=True):
        self.timeout = timeout
        self.allow_shell_escape = allow_shell_escape
        self._is_available = True
        self.binary_path = Path("/usr/bin/tectonic")

    def fake_render(self, tikz_code, preamble="", source_root=None):
        captured["source_root"] = source_root
        return None

    from docling.backend.latex.engines import tectonic

    monkeypatch.setattr(tectonic.TectonicEngine, "__init__", fake_init)
    monkeypatch.setattr(tectonic.TectonicEngine, "render", fake_render)

    in_doc = InputDocument(
        path_or_stream=tex_file,
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="main.tex",
    )
    backend = LatexDocumentBackend(
        in_doc=in_doc,
        path_or_stream=tex_file,
        options=LatexBackendOptions(
            tikz_engine="tectonic", tikz_engine_trusted_input=True
        ),
    )
    doc = backend.convert()

    assert captured["source_root"] == tmp_path
    assert len(doc.pictures) >= 1
    assert doc.pictures[0].meta is not None


def test_latex_tikz_validate_depth_guard_and_arg_recursion():
    latex_content = b"""
    \\documentclass{article}
    \\begin{document}
    test
    \\end{document}
    """
    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(in_doc=in_doc, path_or_stream=BytesIO(latex_content))

    assert backend._validate_tikz_nodelist([], depth=51) is False

    class DummyArg:
        def __init__(self, nodelist):
            self.nodelist = nodelist

    class DummyArgData:
        def __init__(self, argnlist):
            self.argnlist = argnlist

    class DummyNode:
        def __init__(self, nodeargd=None, nodelist=None):
            self.nodeargd = nodeargd
            self.nodelist = nodelist

    node = DummyNode(nodeargd=DummyArgData([DummyArg([])]), nodelist=[])
    assert backend._validate_tikz_nodelist([node], depth=0) is True


@pytest.mark.parametrize("allow_shell_escape", [False, True])
def test_latex_tikzpicture_tectonic_requires_trusted_input(
    monkeypatch, caplog, allow_shell_escape
):
    latex_content = rb"""
    \documentclass{article}
    \begin{document}
    \begin{tikzpicture}
    \draw (0,0) -- (1,1);
    \end{tikzpicture}
    \begin{tikzpicture}
    \draw (0,0) circle (1);
    \end{tikzpicture}
    \end{document}
    """
    from docling.backend.latex.engines import tectonic

    def fail_init(self, *args, **kwargs):
        raise AssertionError("TectonicEngine must not be created")

    def fail_run(*args, **kwargs):
        raise AssertionError("Tectonic must not be run")

    monkeypatch.setattr(tectonic.TectonicEngine, "__init__", fail_init)
    monkeypatch.setattr(tectonic.subprocess, "run", fail_run)

    in_doc = InputDocument(
        path_or_stream=BytesIO(latex_content),
        format=InputFormat.LATEX,
        backend=LatexDocumentBackend,
        filename="test.tex",
    )
    backend = LatexDocumentBackend(
        in_doc=in_doc,
        path_or_stream=BytesIO(latex_content),
        options=LatexBackendOptions(
            tikz_engine="tectonic",
            tikz_engine_allow_shell_escape=allow_shell_escape,
        ),
    )
    with caplog.at_level("WARNING"):
        doc = backend.convert()

    assert len(doc.pictures) == 2
    for picture in doc.pictures:
        assert picture.image is None
        assert picture.meta is not None
        assert picture.meta.code is not None
        assert "\\begin{tikzpicture}" in picture.meta.code.text
        assert picture.meta.code.language.name == "TIKZ"

    warnings = [
        record
        for record in caplog.records
        if "tikz_engine_trusted_input=True" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "not marked as trusted" in warnings[0].getMessage()
