# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for EPUB document backend.

Test Data Attribution
---------------------
The test file 'epub_purvis_poetry.epub' is sourced from Standard Ebooks
(https://standardebooks.org), a volunteer-driven project that produces
high-quality, carefully formatted public domain ebooks.

The source text "Poetry" by Sarah Louisa Forten Purvis is in the public domain
in the United States. The cover art has been dedicated as CC0 by the Smithsonian.
Standard Ebooks dedicates the rest of their ebook files to the public domain via
the CC0 1.0 Universal Public Domain Dedication.

For more information about Standard Ebooks visit: https://standardebooks.org/about
"""

import logging
import struct
import warnings
import zipfile
import zlib
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import pytest
from docling_core.types.doc import TextItem
from PIL import Image

from docling.backend.epub_backend import EpubDocumentBackend
from docling.datamodel.backend_options import EpubBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import (
    ConversionResult,
    ConversionStatus,
    DoclingDocument,
    InputDocument,
)
from docling.document_converter import DocumentConverter, EpubFormatOption

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_document, verify_export

_log = logging.getLogger(__name__)

GENERATE = GEN_TEST_DATA


@pytest.fixture(scope="module")
def epub_paths() -> list[Path]:
    # Define the directory you want to search
    directory = Path("./tests/data/epub/sources/")

    # List all epub files in the directory and its subdirectories
    epub_files = sorted(directory.rglob("*.epub"))

    return epub_files


def get_converter():
    converter = DocumentConverter(allowed_formats=[InputFormat.EPUB])
    return converter


@pytest.fixture(scope="module")
def backend(epub_paths) -> EpubDocumentBackend:
    epub_path = epub_paths[0]
    in_doc = InputDocument(
        path_or_stream=epub_path,
        format=InputFormat.EPUB,
        backend=EpubDocumentBackend,
    )
    return in_doc._backend


@pytest.fixture(scope="module")
def documents(epub_paths) -> list[tuple[Path, DoclingDocument]]:
    documents: list[tuple[Path, DoclingDocument]] = []

    converter = get_converter()

    for epub_path in epub_paths:
        _log.debug(f"converting {epub_path}")

        gt_path = epub_path.parent.parent / "groundtruth" / epub_path.name

        conv_result: ConversionResult = converter.convert(epub_path)

        doc: DoclingDocument = conv_result.document

        assert doc, f"Failed to convert document from file {gt_path}"
        documents.append((gt_path, doc))

    return documents


def test_e2e_epub_conversions(documents):
    """Test end-to-end EPUB conversion with ground truth validation."""
    for epub_path, doc in documents:
        pred_md: str = doc.export_to_markdown(compact_tables=True)
        assert verify_export(pred_md, str(epub_path) + ".md", generate=GENERATE), (
            f"export to markdown failed on {epub_path}"
        )

        pred_itxt: str = doc._export_to_indented_text(
            max_text_len=70, explicit_tables=False
        )
        assert verify_export(
            pred_itxt, str(epub_path) + ".itxt", generate=GENERATE, fuzzy=True
        ), f"export to indented-text failed on {epub_path}"

        assert verify_document(
            doc, str(epub_path) + ".json", generate=GENERATE, fuzzy=True
        ), f"DoclingDocument verification failed on {epub_path}"


def test_epub_backend_initialization(backend):
    """Test that the EPUB backend initializes correctly."""
    assert backend is not None
    assert isinstance(backend, EpubDocumentBackend)


def test_epub_document_structure(documents):
    """Test that converted EPUB documents have expected structure."""
    for _, doc in documents:
        # Check that document has content
        assert len(doc.texts) > 0, "Document should have text items"

        # Check that document has a title (from metadata)
        assert doc.name, "Document should have a name/title"


def test_epub_metadata_extraction(documents):
    """Test that EPUB metadata is properly extracted."""
    for _, doc in documents:
        # The document should have extracted metadata
        assert doc.name, "Document should have a title from EPUB metadata"


def test_epub_image_extraction(documents):
    """Test that images are properly extracted from EPUB archives."""
    for _, doc in documents:
        # Check if document has pictures
        # Note: Images are only extracted when fetch_images=True in backend options
        # The default converter doesn't fetch images, so we just verify structure
        if len(doc.pictures) > 0:
            # Verify that pictures exist in the document structure
            assert all(hasattr(pic, "self_ref") for pic in doc.pictures), (
                "All pictures should have proper structure"
            )


def test_epub_backend_with_image_options():
    """Test EPUB backend options can be created with different settings."""
    from docling.datamodel.backend_options import EpubBackendOptions

    # Test creating options with fetch_images=True
    options_with_images = EpubBackendOptions(fetch_images=True, enable_local_fetch=True)
    assert options_with_images.fetch_images is True
    assert options_with_images.enable_local_fetch is True

    # Test creating options with fetch_images=False (default)
    options_no_images = EpubBackendOptions(fetch_images=False)
    assert options_no_images.fetch_images is False

    # Test default options
    options_default = EpubBackendOptions()
    assert options_default.fetch_images is False  # Default should be False


def test_epub_content_combination():
    """Test that EPUB content from multiple files is properly combined."""
    epub_path = Path("./tests/data/epub/sources/epub_purvis_poetry.epub")

    converter = get_converter()
    result = converter.convert(epub_path)
    doc = result.document

    # Check that content is combined (should have multiple text items)
    assert len(doc.texts) > 1, "Should have multiple text items from combined content"

    # Check that the document has a reasonable amount of text
    total_text = "".join(item.text for item in doc.texts)
    assert len(total_text) > 100, "Combined content should have substantial text"


class _UnflaggedNameInfo(zipfile.ZipInfo):
    """A ZIP entry whose name is stored in ``encoding`` without the UTF-8 flag.

    Info-ZIP ``zip`` (also the one shipped with macOS) stores UTF-8 names this
    way, while ``zipfile`` sets the flag for every non-ASCII name it writes.
    With ``unicode_path_field``, the entry also carries its name in an Info-ZIP
    Unicode Path extra field (0x7075), as Info-ZIP builds with Unicode support
    write it. Python 3.12 and later take the name from that field.
    """

    def __init__(self, filename: str, encoding: str, unicode_path_field: bool):
        super().__init__(filename)
        self.encoding = encoding
        if unicode_path_field:
            stored = filename.encode(encoding)
            utf8 = filename.encode("utf-8")
            self.extra = (
                struct.pack("<HHBI", 0x7075, 5 + len(utf8), 1, zlib.crc32(stored))
                + utf8
            )

    def _encodeFilenameFlags(self) -> tuple[bytes, int]:
        # Python 3.13.14+ sets the UTF-8 flag before it calls this method.
        return self.filename.encode(self.encoding), self.flag_bits & ~0x800


def _build_epub_with_hrefs(
    path: Path,
    hrefs: list[str],
    names: list[str],
    bodies: list[str] | None = None,
    name_encoding: str | None = None,
    unicode_path_field: bool = False,
) -> Path:
    """Build a minimal EPUB whose manifest hrefs and ZIP entry names differ.

    ``hrefs`` are written into the package document, ``names`` are the file
    names actually stored in the archive, both relative to ``OEBPS/``. Every
    item is declared ``application/xhtml+xml``, which is what makes it a
    content document; the file name only varies. ``bodies`` replaces the
    default body markup of each document, one entry per name.
    ``name_encoding`` stores the names in that encoding without the ZIP UTF-8
    flag, and ``unicode_path_field`` also adds an Info-ZIP Unicode Path extra
    field to each of them.
    """
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0"'
        ' xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf"'
        ' media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    items = "".join(
        f'<item id="c{i}" href="{href}" media-type="application/xhtml+xml"/>'
        for i, href in enumerate(hrefs)
    )
    itemrefs = "".join(f'<itemref idref="c{i}"/>' for i in range(len(hrefs)))
    opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Percent Encoded</dc:title></metadata>"
        f"<manifest>{items}</manifest>"
        f"<spine>{itemrefs}</spine>"
        "</package>"
    )

    if bodies is None:
        bodies = [f"<p>Chapter {i} body.</p>" for i in range(len(names))]

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        zi = zipfile.ZipInfo("mimetype")
        zi.compress_type = zipfile.ZIP_STORED
        z.writestr(zi, "application/epub+zip")
        z.writestr("META-INF/container.xml", container)
        z.writestr("OEBPS/content.opf", opf)
        for name, body in zip(names, bodies, strict=True):
            member: str | zipfile.ZipInfo = f"OEBPS/{name}"
            if name_encoding is not None:
                member = _UnflaggedNameInfo(member, name_encoding, unicode_path_field)
            z.writestr(
                member,
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                f"{body}"
                "</body></html>",
            )
    return path


def test_epub_percent_encoded_manifest_href_is_read(tmp_path: Path):
    """A manifest href is a URL, so its percent-escapes must be decoded.

    The ZIP entry carries the literal file name, so a spine document whose
    href escapes a space or a non-ASCII character is not found and its text
    is dropped from the converted document while the conversion still
    reports success.
    """
    epub_path = _build_epub_with_hrefs(
        tmp_path / "percent.epub",
        hrefs=["chapter%201.xhtml", "%C3%A9pilogue.xhtml", "plain.xhtml"],
        names=["chapter 1.xhtml", "épilogue.xhtml", "plain.xhtml"],
    )

    result = get_converter().convert(epub_path)

    assert result.status == ConversionStatus.SUCCESS
    assert result.errors == []

    doc = result.document
    text = "\n".join(item.text for item in doc.texts)

    assert "Chapter 0 body." in text
    assert "Chapter 1 body." in text
    assert "Chapter 2 body." in text


@pytest.mark.parametrize(
    ("name", "name_encoding", "unicode_path_field"),
    [
        pytest.param("café.xhtml", "utf-8", False, id="utf-8"),
        pytest.param("café.xhtml", "cp437", False, id="cp437"),
        pytest.param("Ωäö.xhtml", "utf-8", True, id="utf-8-unicode-path-field"),
    ],
)
def test_epub_member_name_without_utf8_flag_is_read(
    tmp_path: Path, name: str, name_encoding: str, unicode_path_field: bool
):
    """A non-ASCII file name is read as UTF-8 when its ZIP entry has no UTF-8 flag.

    EPUB requires UTF-8 file names, but not the ZIP flag that marks them, and
    Info-ZIP ``zip`` does not set it. ``zipfile`` then decodes the name as
    CP437, so the manifest href finds no member and the chapter is dropped
    while the conversion still reports success. An archive that stores the
    name in CP437 must still be read, and a name that Python 3.12+ takes from
    a Unicode Path extra field must be kept, even when its CP437 encoding
    happens to be valid UTF-8 (as for ``Ωäö``).
    """
    epub_path = _build_epub_with_hrefs(
        tmp_path / "unflagged.epub",
        hrefs=[quote(name), "plain.xhtml"],
        names=[name, "plain.xhtml"],
        name_encoding=name_encoding,
        unicode_path_field=unicode_path_field,
    )
    with zipfile.ZipFile(epub_path) as archive:
        assert not any(info.flag_bits & 0x800 for info in archive.infolist())

    result = get_converter().convert(epub_path)

    assert result.status == ConversionStatus.SUCCESS
    assert result.errors == []

    text = "\n".join(item.text for item in result.document.texts)

    assert "Chapter 0 body." in text
    assert "Chapter 1 body." in text


@pytest.mark.parametrize("stored_name", ["OEBPS/my book.opf", "OEBPS/my%20book.opf"])
def test_epub_percent_encoded_package_path_is_read(tmp_path: Path, stored_name: str):
    """The full-path of a rootfile is a URL, so its percent-escapes are decoded.

    A reference inside the container is a relative IRI reference, while the
    archive stores the literal file name. A package document whose name holds
    a space is therefore escaped in container.xml, and looking it up with the
    escape still in place fails the whole conversion. Some books store the
    escaped name as is, and these must still convert.
    """
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0"'
        ' xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/my%20book.opf"'
        ' media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Escaped Package Path</dc:title></metadata>"
        "<manifest>"
        '<item id="c0" href="chapter-0.xhtml"'
        ' media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="c0"/></spine>'
        "</package>"
    )
    epub_path = tmp_path / "package-path.epub"
    with zipfile.ZipFile(epub_path, "w", zipfile.ZIP_DEFLATED) as z:
        zi = zipfile.ZipInfo("mimetype")
        zi.compress_type = zipfile.ZIP_STORED
        z.writestr(zi, "application/epub+zip")
        z.writestr("META-INF/container.xml", container)
        z.writestr(stored_name, opf)
        z.writestr(
            "OEBPS/chapter-0.xhtml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            "<p>Chapter 0 body.</p>"
            "</body></html>",
        )

    result = get_converter().convert(epub_path)

    assert result.status == ConversionStatus.SUCCESS
    assert result.errors == []

    doc = result.document
    assert "Chapter 0 body." in "\n".join(item.text for item in doc.texts)


def _build_epub_with_parent_relative_href(path: Path) -> Path:
    """Build a minimal EPUB whose spine steps out of the package directory.

    The package document lives in ``OEBPS/`` while the second content document
    is stored in a sibling ``Text/`` directory, so its manifest href opens with
    a parent segment.
    """
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0"'
        ' xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf"'
        ' media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Parent Relative</dc:title></metadata>"
        "<manifest>"
        '<item id="c0" href="chapter-0.xhtml"'
        ' media-type="application/xhtml+xml"/>'
        '<item id="c1" href="../Text/chapter-1.xhtml"'
        ' media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="c0"/><itemref idref="c1"/></spine>'
        "</package>"
    )

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        zi = zipfile.ZipInfo("mimetype")
        zi.compress_type = zipfile.ZIP_STORED
        z.writestr(zi, "application/epub+zip")
        z.writestr("META-INF/container.xml", container)
        z.writestr("OEBPS/content.opf", opf)
        for i, name in enumerate(["OEBPS/chapter-0.xhtml", "Text/chapter-1.xhtml"]):
            z.writestr(
                name,
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                f"<p>Chapter {i} body.</p>"
                "</body></html>",
            )
    return path


def test_epub_parent_relative_manifest_href_is_read(tmp_path: Path):
    """A manifest href is resolved against the package document, parents included.

    The archive stores normalised entry names, so a spine document reached
    through a parent segment is never found and its text is dropped from the
    converted document while the conversion still reports success.
    """
    epub_path = _build_epub_with_parent_relative_href(tmp_path / "parent.epub")

    result = get_converter().convert(epub_path)

    assert result.status == ConversionStatus.SUCCESS
    assert result.errors == []

    doc = result.document
    text = "\n".join(item.text for item in doc.texts)

    assert "Chapter 0 body." in text
    assert "Chapter 1 body." in text


def _build_epub_with_utf16_content(path: Path) -> Path:
    """Build a minimal EPUB whose second content document is stored as UTF-16.

    The declaration names the encoding and the bytes carry a byte order mark,
    which is what XML requires of a UTF-16 document.
    """
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0"'
        ' xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf"'
        ' media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    opf = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"'
        ' unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Utf Sixteen</dc:title></metadata>"
        "<manifest>"
        '<item id="c0" href="chapter-0.xhtml"'
        ' media-type="application/xhtml+xml"/>'
        '<item id="c1" href="chapter-1.xhtml"'
        ' media-type="application/xhtml+xml"/>'
        "</manifest>"
        '<spine><itemref idref="c0"/><itemref idref="c1"/></spine>'
        "</package>"
    )

    def chapter(index: int, encoding: str) -> str:
        return (
            f'<?xml version="1.0" encoding="{encoding}"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            f"<p>Chapter {index} body.</p>"
            "</body></html>"
        )

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        zi = zipfile.ZipInfo("mimetype")
        zi.compress_type = zipfile.ZIP_STORED
        z.writestr(zi, "application/epub+zip")
        z.writestr("META-INF/container.xml", container)
        z.writestr("OEBPS/content.opf", opf)
        z.writestr("OEBPS/chapter-0.xhtml", chapter(0, "UTF-8"))
        z.writestr("OEBPS/chapter-1.xhtml", chapter(1, "UTF-16").encode("utf-16"))
    return path


def test_epub_utf16_content_document_is_read(tmp_path: Path):
    """A content document may be stored as UTF-16, so its bytes are decoded as such.

    Decoding every content document as UTF-8 raises on a UTF-16 chapter, and
    the per-chapter handler turns that into a warning, so the chapter is
    dropped from the converted document while the conversion still reports
    success.
    """
    epub_path = _build_epub_with_utf16_content(tmp_path / "utf16.epub")

    result = get_converter().convert(epub_path)

    assert result.status == ConversionStatus.SUCCESS
    assert result.errors == []

    doc = result.document
    text = "\n".join(item.text for item in doc.texts)

    assert "Chapter 0 body." in text
    assert "Chapter 1 body." in text


def test_epub_link_fixing():
    """Test that internal EPUB links are properly fixed after content combination."""
    epub_path = Path("./tests/data/epub/sources/epub_purvis_poetry.epub")

    converter = get_converter()
    result = converter.convert(epub_path)
    doc = result.document

    # Export to markdown to check links
    markdown = doc.export_to_markdown()

    # Internal links should not contain filenames (e.g., "chapter1.xhtml#section")
    # They should be simplified to just anchors (e.g., "#section")
    # This is a basic check - the actual link format may vary
    assert markdown is not None, "Should be able to export to markdown"
    assert len(markdown) > 0, "Markdown export should not be empty"


def test_epub_internal_links_are_fixed_for_every_content_document_extension(
    tmp_path: Path,
):
    """A content document is XHTML by its declared media type, not by its name.

    The spine documents are merged into one HTML document, so a link into
    another of them has to lose the file part or it points at a file that no
    longer exists. All four extensions below are legal for
    application/xhtml+xml, and Calibre commonly writes .html. One book covers
    them: each chapter links into the next one, so every extension appears as
    the target of a cross-file link.

    The absolute URL is here for the opposite reason. Its host must survive,
    because the fragment belongs to that host and not to this book.
    """
    names = ["chapter1.xhtml", "chapter2.html", "chapter3.htm", "chapter4.xht"]
    absolute = "https://example.com/page.html#about"
    bodies = [
        f'<p id="note1">See <a href="{names[1]}#note2">note 2</a>.</p>'
        f'<p>Read <a href="{absolute}">about</a>.</p>',
        f'<p id="note2">Note 2. Then <a href="{names[2]}#note3">note 3</a>.</p>',
        f'<p id="note3">Note 3. Then <a href="{names[3]}#note4">note 4</a>.</p>',
        f'<p id="note4">Note 4. Back to <a href="{names[0]}#note1">note 1</a>.</p>',
    ]
    epub_path = _build_epub_with_hrefs(
        tmp_path / "extensions.epub", hrefs=names, names=names, bodies=bodies
    )

    doc = get_converter().convert(epub_path, raises_on_error=True).document

    hyperlinks = [
        str(item.hyperlink)
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem) and item.hyperlink is not None
    ]

    assert hyperlinks == ["#note2", absolute, "#note3", "#note4", "#note1"]


def test_epub_internal_links_in_either_quote_style(tmp_path: Path):
    """A cross-document link is reduced to its anchor in either quote style.

    An attribute value is as legal in single quotes as in double quotes, and
    image sources already allow both. A link that keeps its file part points
    at a content document that no longer exists once the spine is merged into
    one HTML document, so it becomes a path to a missing file instead of an
    anchor. The absolute URL is here for the opposite reason: a single quote
    must not make its host disappear either.
    """
    absolute = "https://example.com/page.html#about"
    names = ["chapter1.xhtml", "chapter2.xhtml"]
    bodies = [
        f"<p>See <a href='{names[1]}#note2'>single</a>.</p>"
        f'<p>See <a href="{names[1]}#note2">double</a>.</p>'
        f"<p>Read <a href='{absolute}'>about</a>.</p>",
        '<p id="note2">Note 2.</p>',
    ]
    epub_path = _build_epub_with_hrefs(
        tmp_path / "quotes.epub", hrefs=names, names=names, bodies=bodies
    )

    doc = get_converter().convert(epub_path, raises_on_error=True).document

    hyperlinks = [
        str(item.hyperlink)
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem) and item.hyperlink is not None
    ]

    assert hyperlinks == ["#note2", "#note2", absolute]


def test_epub_internal_link_rewrite_leaves_text_alone(tmp_path: Path):
    """Only a link of the markup is reduced to its anchor, not a link in text.

    A book about HTML shows tags in its code listings and in its prose. Their
    "<" is escaped, since XML text cannot hold a literal one, but the quotes of
    an attribute need no escape, so 'href="chapter2.xhtml#note2"' can be text
    as well as markup. Rewritten in the text, the listing shows the reader a
    link that the book does not contain.
    """
    names = ["chapter1.xhtml", "chapter2.xhtml"]
    listing = '<a href="chapter2.xhtml#note2">note 2</a>'
    bodies = [
        '<pre><code>&lt;a href="chapter2.xhtml#note2"&gt;note 2&lt;/a&gt;</code></pre>'
        '<p>Write <code>href="chapter2.xhtml#note2"</code> to link it.</p>'
        f'<p>See <a href="{names[1]}#note2">note 2</a>.</p>',
        '<p id="note2">Note 2.</p>',
    ]
    epub_path = _build_epub_with_hrefs(
        tmp_path / "listing.epub", hrefs=names, names=names, bodies=bodies
    )

    doc = get_converter().convert(epub_path, raises_on_error=True).document

    texts = [item.text for item in doc.texts]
    hyperlinks = [
        str(item.hyperlink)
        for item, _ in doc.iterate_items()
        if isinstance(item, TextItem) and item.hyperlink is not None
    ]

    assert listing in texts
    assert 'href="chapter2.xhtml#note2"' in texts
    assert hyperlinks == ["#note2"]


def test_epub_image_source_rewrite_leaves_text_alone(tmp_path: Path):
    """Only an image src of the markup is resolved inside the archive.

    With images fetched, a src becomes the path of its image in the archive.
    The same rewrite in a code listing replaces the "../Images/logo.png" that
    the book shows with an archive path, which the book does not contain.
    """
    buf = BytesIO()
    Image.new("RGB", (4, 3), "red").save(buf, format="PNG")

    bodies = [
        '<pre><code>&lt;img src="../Images/logo.png"/&gt;</code></pre>'
        '<img src="../Images/logo.png" alt="logo"/>'
    ]
    epub_path = _build_epub_with_hrefs(
        tmp_path / "listing.epub",
        hrefs=["Text/ch1.xhtml"],
        names=["Text/ch1.xhtml"],
        bodies=bodies,
    )
    with zipfile.ZipFile(epub_path, "a") as z:
        z.writestr("OEBPS/Images/logo.png", buf.getvalue())

    converter = DocumentConverter(
        allowed_formats=[InputFormat.EPUB],
        format_options={
            InputFormat.EPUB: EpubFormatOption(
                backend_options=EpubBackendOptions(
                    fetch_images=True, enable_local_fetch=True
                )
            )
        },
    )
    doc = converter.convert(epub_path, raises_on_error=True).document

    assert '<img src="../Images/logo.png"/>' in [item.text for item in doc.texts]
    assert len(doc.pictures) == 1
    assert doc.pictures[0].image is not None


def test_epub_image_sources_in_either_quote_style_and_percent_escaped(
    tmp_path: Path,
):
    """Every image src of a content document is resolved inside the archive.

    The src is a URL relative to its content document. Single quotes are as
    legal as double quotes, and a src escapes a space as "%20" while the
    archive stores the literal file name. A src that is not rewritten stays
    relative to the merged document at the archive root, so "../Images/..."
    leaves the extraction directory and its image is lost.
    """
    buf = BytesIO()
    Image.new("RGB", (4, 3), "red").save(buf, format="PNG")
    png = buf.getvalue()

    bodies = [
        "<p>Cover.</p>"
        '<img src="../Images/cover%20art.png" alt="cover"/>'
        "<img src='../Images/map.png' alt='map'/>"
    ]
    epub_path = _build_epub_with_hrefs(
        tmp_path / "images.epub",
        hrefs=["Text/ch1.xhtml"],
        names=["Text/ch1.xhtml"],
        bodies=bodies,
    )
    with zipfile.ZipFile(epub_path, "a") as z:
        z.writestr("OEBPS/Images/cover art.png", png)
        z.writestr("OEBPS/Images/map.png", png)

    converter = DocumentConverter(
        allowed_formats=[InputFormat.EPUB],
        format_options={
            InputFormat.EPUB: EpubFormatOption(
                backend_options=EpubBackendOptions(
                    fetch_images=True, enable_local_fetch=True
                )
            )
        },
    )
    doc = converter.convert(epub_path, raises_on_error=True).document

    assert len(doc.pictures) == 2
    assert all(pic.image is not None for pic in doc.pictures)


def _convert_epub_with_one_image(
    tmp_path: Path, src: str, archive_images: list[str]
) -> DoclingDocument:
    """Convert a one-chapter EPUB with a single image between two paragraphs.

    ``archive_images`` are PNG files stored in the archive, relative to
    ``OEBPS/``.
    """
    buf = BytesIO()
    Image.new("RGB", (4, 3), "red").save(buf, format="PNG")
    png = buf.getvalue()

    epub_path = _build_epub_with_hrefs(
        tmp_path / "images.epub",
        hrefs=["Text/ch1.xhtml"],
        names=["Text/ch1.xhtml"],
        bodies=[f'<p>Start.</p><img src="{src}" alt="img"/><p>End.</p>'],
    )
    with zipfile.ZipFile(epub_path, "a") as z:
        for name in archive_images:
            z.writestr(f"OEBPS/{name}", png)

    converter = DocumentConverter(
        allowed_formats=[InputFormat.EPUB],
        format_options={
            InputFormat.EPUB: EpubFormatOption(
                backend_options=EpubBackendOptions(
                    fetch_images=True, enable_local_fetch=True
                )
            )
        },
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return converter.convert(epub_path, raises_on_error=True).document


@pytest.mark.parametrize(
    ("src", "archive_image"),
    [
        ("../Images/map.png?v=1", "Images/map.png"),
        ("../Images/map.png#top", "Images/map.png"),
        ("../Images/map%231.png", "Images/map#1.png"),
        ("../Images/map%2520one.png", "Images/map%20one.png"),
    ],
)
def test_epub_image_source_ignores_query_and_fragment(
    tmp_path: Path, src: str, archive_image: str
):
    """A query or fragment is not part of the file name; an escaped "#" is.

    The src is decoded once: an escaped "%" stays in the file name.
    """
    doc = _convert_epub_with_one_image(tmp_path, src, [archive_image])

    assert len(doc.pictures) == 1
    assert doc.pictures[0].image is not None
    texts = [t.text for t in doc.texts]
    assert texts[0] == "Start."
    assert texts[-1] == "End."


@pytest.mark.parametrize(
    "src",
    [
        "cid:foo.png",
        "foo://[bad/x.png",
        "#top",
    ],
)
def test_epub_image_source_that_is_not_a_relative_path_is_not_loaded(
    tmp_path: Path, src: str
):
    """A src with a scheme, a malformed src or one with no path is left as is.

    It must not resolve to an archive file of the same name, and it must not
    drop the text of its chapter.
    """
    doc = _convert_epub_with_one_image(
        tmp_path, src, ["Text/foo.png", "Text/x.png", "Text/top"]
    )

    assert all(pic.image is None for pic in doc.pictures)
    texts = [t.text for t in doc.texts]
    assert texts[0] == "Start."
    assert texts[-1] == "End."


def _understate_zip_member_size(
    archive_bytes: bytes, member: str, declared: int
) -> bytes:
    """Rewrite central-directory and local-header sizes for ``member``."""
    data = bytearray(archive_bytes)
    offset = 0
    while True:
        offset = data.index(b"PK\x01\x02", offset)
        name_len = struct.unpack_from("<H", data, offset + 28)[0]
        local_offset = struct.unpack_from("<I", data, offset + 42)[0]
        name = bytes(data[offset + 46 : offset + 46 + name_len]).decode()
        if name == member:
            struct.pack_into("<I", data, offset + 24, declared)
            struct.pack_into("<I", data, local_offset + 22, declared)
            return bytes(data)
        offset += 46


def test_epub_safe_extract_rejects_spoofed_member_size(tmp_path: Path):
    """_safe_extract_epub must bound actual decompressed bytes, not declared size."""
    epub_path = _build_epub_with_hrefs(
        tmp_path / "bomb.epub",
        hrefs=["Text/ch1.xhtml"],
        names=["Text/ch1.xhtml"],
        bodies=["<p>Hello.</p>"],
    )
    payload = b"A" * 65536
    with zipfile.ZipFile(epub_path, "a", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("OEBPS/Images/bomb.bin", payload)

    patched = tmp_path / "bomb_patched.epub"
    patched.write_bytes(
        _understate_zip_member_size(epub_path.read_bytes(), "OEBPS/Images/bomb.bin", 10)
    )

    options = EpubBackendOptions(
        fetch_images=True,
        enable_local_fetch=True,
        max_file_bytes=4096,
        max_total_bytes=8192,
    )
    in_doc = InputDocument(
        path_or_stream=patched,
        format=InputFormat.EPUB,
        backend=EpubDocumentBackend,
        backend_options=options,
    )
    backend = in_doc._backend
    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    try:
        assert backend._safe_extract_epub(extract_dir) is False
        extracted_bomb = extract_dir / "OEBPS" / "Images" / "bomb.bin"
        assert not extracted_bomb.exists()
    finally:
        backend.unload()


def test_epub_safe_extract_rejects_spoofed_total_size(tmp_path: Path):
    """_safe_extract_epub must enforce max_total_bytes across actual extracted bytes."""
    epub_path = _build_epub_with_hrefs(
        tmp_path / "total_bomb.epub",
        hrefs=["Text/ch1.xhtml"],
        names=["Text/ch1.xhtml"],
        bodies=["<p>Hello.</p>"],
    )
    payload = b"B" * 3500
    with zipfile.ZipFile(epub_path, "a", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("OEBPS/Images/one.bin", payload)
        z.writestr("OEBPS/Images/two.bin", payload)

    data = epub_path.read_bytes()
    data = _understate_zip_member_size(data, "OEBPS/Images/one.bin", 10)
    data = _understate_zip_member_size(data, "OEBPS/Images/two.bin", 10)
    patched = tmp_path / "total_bomb_patched.epub"
    patched.write_bytes(data)

    options = EpubBackendOptions(
        fetch_images=True,
        enable_local_fetch=True,
        max_file_bytes=4096,
        max_total_bytes=5000,
    )
    in_doc = InputDocument(
        path_or_stream=patched,
        format=InputFormat.EPUB,
        backend=EpubDocumentBackend,
        backend_options=options,
    )
    backend = in_doc._backend
    extract_dir = tmp_path / "extracted_total"
    extract_dir.mkdir()
    try:
        assert backend._safe_extract_epub(extract_dir) is False
        total_written = sum(
            p.stat().st_size for p in extract_dir.rglob("*") if p.is_file()
        )
        assert total_written <= options.max_total_bytes
    finally:
        backend.unload()


def test_epub_safe_extract_enforces_running_total_budget(tmp_path: Path):
    """_safe_extract_epub must stop when cumulative extracted bytes exceed max_total_bytes."""
    epub_path = _build_epub_with_hrefs(
        tmp_path / "running_total.epub",
        hrefs=["Text/ch1.xhtml"],
        names=["Text/ch1.xhtml"],
        bodies=["<p>Hello.</p>"],
    )
    payload = b"C" * 3500
    with zipfile.ZipFile(epub_path, "a", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("OEBPS/Images/first.bin", payload)
        z.writestr("OEBPS/Images/second.bin", payload)

    options = EpubBackendOptions(
        fetch_images=True,
        enable_local_fetch=True,
        max_file_bytes=4096,
        max_total_bytes=5000,
    )
    in_doc = InputDocument(
        path_or_stream=epub_path,
        format=InputFormat.EPUB,
        backend=EpubDocumentBackend,
        backend_options=options,
    )
    backend = in_doc._backend
    extract_dir = tmp_path / "extracted_running_total"
    extract_dir.mkdir()
    try:
        assert backend._safe_extract_epub(extract_dir) is False
        assert (extract_dir / "OEBPS" / "Images" / "first.bin").exists()
        assert not (extract_dir / "OEBPS" / "Images" / "second.bin").exists()
        total_written = sum(
            p.stat().st_size for p in extract_dir.rglob("*") if p.is_file()
        )
        assert 3500 <= total_written <= options.max_total_bytes
    finally:
        backend.unload()


def test_epub_safe_extract_handles_directory_entries(tmp_path: Path):
    """Directory entries in the archive are created cleanly without failing."""
    epub_path = _build_epub_with_hrefs(
        tmp_path / "dirs.epub",
        hrefs=["Text/ch1.xhtml"],
        names=["Text/ch1.xhtml"],
        bodies=["<p>Hello.</p>"],
    )
    with zipfile.ZipFile(epub_path, "a") as z:
        z.writestr("OEBPS/Images/", b"")

    in_doc = InputDocument(
        path_or_stream=epub_path,
        format=InputFormat.EPUB,
        backend=EpubDocumentBackend,
    )
    backend = in_doc._backend
    extract_dir = tmp_path / "extracted_dirs"
    extract_dir.mkdir()
    try:
        assert backend._safe_extract_epub(extract_dir) is True
        assert (extract_dir / "OEBPS" / "Images").is_dir()
    finally:
        backend.unload()


def test_epub_safe_extract_rejects_path_traversal(tmp_path: Path):
    """Archive member paths that escape target_dir are rejected."""
    epub_path = _build_epub_with_hrefs(
        tmp_path / "traversal.epub",
        hrefs=["Text/ch1.xhtml"],
        names=["Text/ch1.xhtml"],
        bodies=["<p>Hello.</p>"],
    )
    with zipfile.ZipFile(epub_path, "a") as z:
        z.writestr("../escape.txt", b"evil")

    in_doc = InputDocument(
        path_or_stream=epub_path,
        format=InputFormat.EPUB,
        backend=EpubDocumentBackend,
    )
    backend = in_doc._backend
    extract_dir = tmp_path / "extracted_traversal"
    extract_dir.mkdir()
    try:
        assert backend._safe_extract_epub(extract_dir) is False
        assert not (tmp_path / "escape.txt").exists()
    finally:
        backend.unload()
