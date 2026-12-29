# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import tarfile
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pytest

from docling.backend import mets_gbs_backend
from docling.backend.mets_gbs_backend import MetsGbsDocumentBackend, MetsGbsPageBackend
from docling.backend.utils import tar_limits
from docling.backend.utils.archive_limits import ArchiveLimitError
from docling.backend.utils.tar_limits import TarHeaderLimits
from docling.datamodel.backend_options import MetsGbsBackendOptions
from docling.datamodel.base_models import BoundingBox, DocumentStream, InputFormat
from docling.datamodel.document import (
    InputDocument,
    _DocumentConversionInput,
    _DummyBackend,
    get_input_rejection_cause,
)
from docling.document_converter import DocumentConverter
from docling.exceptions import DocumentLoadError


@pytest.fixture
def test_doc_path():
    return Path("tests/data/mets_gbs/sources/32044009881525_select.tar.gz")


def _get_backend(pdf_doc):
    in_doc = InputDocument(
        path_or_stream=pdf_doc,
        format=InputFormat.METS_GBS,
        backend=MetsGbsDocumentBackend,
    )

    doc_backend = in_doc._backend
    return doc_backend


def test_process_pages(test_doc_path):
    doc_backend: MetsGbsDocumentBackend = _get_backend(test_doc_path)

    for page_index in range(doc_backend.page_count()):
        page_backend: MetsGbsPageBackend = doc_backend.load_page(page_index)
        list(page_backend.get_text_cells())

        # Clean up page backend after each iteration
        page_backend.unload()

    # Explicitly clean up document backend to prevent race conditions in CI
    doc_backend.unload()


def test_get_text_from_rect(test_doc_path):
    doc_backend: MetsGbsDocumentBackend = _get_backend(test_doc_path)
    page_backend: MetsGbsPageBackend = doc_backend.load_page(0)

    # Get the title text of the DocLayNet paper
    textpiece = page_backend.get_text_in_rect(
        bbox=BoundingBox(l=275, t=263, r=1388, b=311)
    )
    ref = "recently become prevalent that he who speaks"

    assert textpiece.strip() == ref

    # Explicitly clean up resources
    page_backend.unload()
    doc_backend.unload()


def test_crop_page_image(test_doc_path):
    doc_backend: MetsGbsDocumentBackend = _get_backend(test_doc_path)
    page_backend: MetsGbsPageBackend = doc_backend.load_page(0)

    page_backend.get_page_image(
        scale=2, cropbox=BoundingBox(l=270, t=587, r=1385, b=1995)
    )
    # im.show()

    # Explicitly clean up resources
    page_backend.unload()
    doc_backend.unload()


def test_num_pages(test_doc_path):
    doc_backend: MetsGbsDocumentBackend = _get_backend(test_doc_path)
    assert doc_backend.is_valid()
    assert doc_backend.page_count() == 3

    # Explicitly clean up resources to prevent race conditions in CI
    doc_backend.unload()


def test_page_missing_coordocr_is_skipped_not_crashed():
    """A page whose METS XML has no 'coordOCR' fptr (e.g. no OCR layer for that page)
    must be reported as invalid, not crash the whole document with an AssertionError.
    """
    path = Path("tests/data/mets_gbs/sources/32044009881525_missing_coordocr.tar.gz")
    doc_backend: MetsGbsDocumentBackend = _get_backend(path)

    assert doc_backend.is_valid()
    assert doc_backend.page_count() == 3

    # Pages 0 and 1 have both image and coordOCR entries and load normally.
    for page_index in (0, 1):
        page_backend: MetsGbsPageBackend = doc_backend.load_page(page_index)
        assert page_backend.is_valid()
        page_backend.unload()

    # Page 2 is missing its coordOCR fptr in the METS XML; loading it must not raise.
    page_backend = doc_backend.load_page(2)
    assert not page_backend.is_valid()

    page_backend.unload()
    doc_backend.unload()


def test_page_order_gap_keeps_later_pages_loadable(tmp_path, test_doc_path):
    """A page div without a usable ORDER is skipped, leaving a gap in the ORDER
    sequence. The pages after the gap must stay reachable through
    load_page(0..page_count()-1) instead of raising KeyError.
    """
    gapped_path = tmp_path / "order_gap.tar.gz"
    with (
        tarfile.open(test_doc_path, "r:gz") as tar_in,
        tarfile.open(gapped_path, "w:gz") as tar_out,
    ):
        for member in tar_in:
            data = tar_in.extractfile(member).read()
            if member.name.endswith(".xml"):
                data = data.replace(b' ORDER="2"', b"")
                member.size = len(data)
            tar_out.addfile(member, BytesIO(data))

    doc_backend: MetsGbsDocumentBackend = _get_backend(gapped_path)
    assert doc_backend.is_valid()
    assert doc_backend.page_count() == 2

    for page_index in range(doc_backend.page_count()):
        page_backend: MetsGbsPageBackend = doc_backend.load_page(page_index)
        assert page_backend.is_valid()
        page_backend.unload()

    doc_backend.unload()


def test_page_larger_than_max_image_pixels_is_skipped(tmp_path, test_doc_path):
    """The page size comes from the hOCR ``ocr_page`` bbox. A page that is larger
    than ``max_image_pixels`` is reported as invalid before the page image is
    resized to that size, and the other pages still load.
    """
    oversized_path = tmp_path / "oversized_page.tar.gz"
    with (
        tarfile.open(test_doc_path, "r:gz") as tar_in,
        tarfile.open(oversized_path, "w:gz") as tar_out,
    ):
        for member in tar_in:
            data = tar_in.extractfile(member).read()
            if member.name == "00000010.html":
                data = data.replace(b"bbox 0 0 1582 2495;", b"bbox 0 0 20000 20000;")
                member.size = len(data)
            tar_out.addfile(member, BytesIO(data))

    doc_backend: MetsGbsDocumentBackend = _get_backend(oversized_path)
    page_backend = doc_backend.load_page(0)
    assert not page_backend.is_valid()
    page_backend.unload()
    for page_index in (1, 2):
        page_backend = doc_backend.load_page(page_index)
        assert page_backend.is_valid()
        page_backend.unload()
    doc_backend.unload()

    # The option applies to pages of normal size too.
    in_doc = InputDocument(
        path_or_stream=test_doc_path,
        format=InputFormat.METS_GBS,
        backend=MetsGbsDocumentBackend,
        backend_options=MetsGbsBackendOptions(max_image_pixels=1_000_000),
    )
    page_backend = in_doc._backend.load_page(0)
    assert not page_backend.is_valid()
    in_doc._backend.unload()


def test_max_file_bytes_limit(test_doc_path):
    """Test that max_file_bytes limit is enforced during extraction."""

    options = MetsGbsBackendOptions(max_file_bytes=100)

    with pytest.raises(ValueError, match=r"exceeds.*size limit"):
        InputDocument(
            path_or_stream=test_doc_path,
            format=InputFormat.METS_GBS,
            backend=MetsGbsDocumentBackend,
            backend_options=options,
        )


def test_max_total_bytes_limit(test_doc_path):
    """Test that max_total_bytes limit is enforced across all extractions."""

    options = MetsGbsBackendOptions(
        max_file_bytes=10 * 1024 * 1024,
        max_total_bytes=1000,
    )

    with pytest.raises(ValueError, match="exceeds maximum total extraction size"):
        InputDocument(
            path_or_stream=test_doc_path,
            format=InputFormat.METS_GBS,
            backend=MetsGbsDocumentBackend,
            backend_options=options,
        )


def test_max_member_count_limit(test_doc_path):
    """Test that max_member_count limit is enforced during extraction."""

    options = MetsGbsBackendOptions(max_member_count=2)

    with pytest.raises(ValueError, match="exceeds maximum member count limit"):
        InputDocument(
            path_or_stream=test_doc_path,
            format=InputFormat.METS_GBS,
            backend=MetsGbsDocumentBackend,
            backend_options=options,
        )


def test_limits_with_valid_values(test_doc_path):
    """Test that processing succeeds with generous limits."""
    options = MetsGbsBackendOptions(
        max_file_bytes=10 * 1024 * 1024,  # 10 MB
        max_total_bytes=300 * 1024 * 1024,  # 300 MB
        max_member_count=1000,
    )

    in_doc = InputDocument(
        path_or_stream=test_doc_path,
        format=InputFormat.METS_GBS,
        backend=MetsGbsDocumentBackend,
        backend_options=options,
    )

    assert in_doc.valid
    doc_backend: MetsGbsDocumentBackend = in_doc._backend
    assert doc_backend.is_valid()
    assert doc_backend.page_count() == 3

    page_backend: MetsGbsPageBackend = doc_backend.load_page(0)
    assert page_backend.is_valid()

    page_backend.unload()
    doc_backend.unload()


def test_total_bytes_tracking_across_pages(test_doc_path):
    """Test that total bytes are tracked cumulatively across initialization and page loading.

    This test ensures that when max_total_bytes is larger than max_file_bytes,
    initialization succeeds but page loading eventually fails due to cumulative limit.
    """
    options = MetsGbsBackendOptions(
        max_file_bytes=10 * 1024 * 1024,
        max_total_bytes=20 * 1024,
        max_member_count=1000,
    )

    in_doc = InputDocument(
        path_or_stream=test_doc_path,
        format=InputFormat.METS_GBS,
        backend=MetsGbsDocumentBackend,
        backend_options=options,
    )

    assert in_doc.valid
    doc_backend: MetsGbsDocumentBackend = in_doc._backend
    assert doc_backend.is_valid()

    page_load_failed = False
    for page_index in range(doc_backend.page_count()):
        try:
            page_backend: MetsGbsPageBackend = doc_backend.load_page(page_index)
            page_backend.unload()
        except ValueError as e:
            assert "Total extracted data exceeds maximum limit" in str(e)
            page_load_failed = True
            break

    assert page_load_failed, "Expected page loading to fail due to total bytes limit"
    doc_backend.unload()


def _repack_with_filler(
    source: Path,
    target: Path,
    head: list[str],
    filler_count: int,
) -> None:
    """Rewrite a METS-GBS archive with the `head` members first, then empty filler
    members, then the remaining original members."""
    with tarfile.open(source, mode="r:gz") as src:
        members = {m.name: (m, src.extractfile(m).read()) for m in src.getmembers()}

    with tarfile.open(target, mode="w:gz") as dst:
        for name in head:
            info, data = members[name]
            dst.addfile(info, BytesIO(data))
        for idx in range(filler_count):
            dst.addfile(tarfile.TarInfo(name=f"filler/{idx:05d}.bin"), BytesIO())
        for name, (info, data) in members.items():
            if name not in head:
                dst.addfile(info, BytesIO(data))


def test_member_limit_enforced_while_iterating(test_doc_path, tmp_path):
    """Page files beyond the member limit are not reached by reading all headers."""
    archive = tmp_path / "filler_before_pages.tar.gz"
    _repack_with_filler(
        test_doc_path, archive, ["HARVARD_32044009881525.xml"], filler_count=2000
    )
    options = MetsGbsBackendOptions(max_member_count=50)

    in_doc = InputDocument(
        path_or_stream=archive,
        format=InputFormat.METS_GBS,
        backend=MetsGbsDocumentBackend,
        backend_options=options,
    )
    assert in_doc.valid
    doc_backend: MetsGbsDocumentBackend = in_doc._backend

    with pytest.raises(ValueError, match="exceeds maximum member count limit"):
        doc_backend.load_page(0)
    assert len(doc_backend._tar.members) <= options.max_member_count + 1
    doc_backend.unload()


def test_members_after_needed_files_are_not_read(test_doc_path, tmp_path):
    """A page loads without reading headers past the files it needs."""
    archive = tmp_path / "filler_after_pages.tar.gz"
    head = [
        "HARVARD_32044009881525.xml",
        "00000010.html",
        "00000010.tif",
        "00000010.txt",
    ]
    _repack_with_filler(test_doc_path, archive, head, filler_count=2000)
    options = MetsGbsBackendOptions(max_member_count=50)

    in_doc = InputDocument(
        path_or_stream=archive,
        format=InputFormat.METS_GBS,
        backend=MetsGbsDocumentBackend,
        backend_options=options,
    )
    assert in_doc.valid
    doc_backend: MetsGbsDocumentBackend = in_doc._backend

    page_backend: MetsGbsPageBackend = doc_backend.load_page(0)
    assert page_backend.is_valid()
    assert len(doc_backend._tar.members) <= len(head)
    page_backend.unload()
    doc_backend.unload()


def test_format_detection_stops_at_member_limit(test_doc_path, tmp_path, caplog):
    """Detection gives up once the default member limit is exceeded."""
    archive = tmp_path / "filler_before_mets.tar.gz"
    limit = MetsGbsBackendOptions().max_member_count
    _repack_with_filler(test_doc_path, archive, [], filler_count=limit + 1)

    assert _DocumentConversionInput._detect_mets_gbs(archive) is None
    assert f"Archive exceeds member count limit ({limit})" in caplog.text
    assert _DocumentConversionInput._detect_mets_gbs(test_doc_path) is not None


def test_format_detection_warns_and_skips_oversize_xml(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(
        "docling.datamodel.document.MetsGbsBackendOptions",
        lambda: MetsGbsBackendOptions(max_file_bytes=64),
    )
    path = tmp_path / "oversize.tar.gz"
    marker = b'<mets xmlns="http://www.loc.gov/METS/"/>'
    with tarfile.open(path, "w:gz") as archive:
        for name, data in (("oversize.xml", marker.ljust(65)), ("mets.xml", marker)):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, BytesIO(data))

    assert _DocumentConversionInput._detect_mets_gbs(path) == "application/mets+xml"
    assert "XML file oversize.xml exceeds size limit (64 bytes)" in caplog.text


def _input_doc(source: Path | DocumentStream) -> InputDocument:
    format_options = DocumentConverter(
        allowed_formats=[InputFormat.METS_GBS]
    ).format_to_options
    conv_input = _DocumentConversionInput(path_or_stream_iterator=[source])
    return next(iter(conv_input.docs(format_options)))


def test_stream_input_matches_path_input(test_doc_path):
    """An archive given as a stream is detected and loaded like the same path."""
    stream = DocumentStream(
        name=test_doc_path.name, stream=BytesIO(test_doc_path.read_bytes())
    )

    from_path = _input_doc(test_doc_path)
    from_stream = _input_doc(stream)

    assert from_stream.format == InputFormat.METS_GBS
    assert from_stream.valid
    assert from_stream.page_count == from_path.page_count
    assert from_stream.document_hash == from_path.document_hash
    from_path._backend.unload()
    from_stream._backend.unload()


_LOW_TAR_HEADER_LIMITS = TarHeaderLimits(
    max_header_bytes=4096, max_total_header_bytes=8192
)


def _no_head(tar: tarfile.TarFile) -> None:
    """Add no member; the global pax header comes from ``pax_headers``."""


def _long_name(tar: tarfile.TarFile) -> None:
    tar.addfile(tarfile.TarInfo(name="n" * 5000), BytesIO())


def _long_link(tar: tarfile.TarFile) -> None:
    info = tarfile.TarInfo(name="link")
    info.type = tarfile.SYMTYPE
    info.linkname = "l" * 5000
    tar.addfile(info)


def _sparse(tar: tarfile.TarFile) -> None:
    info = tarfile.TarInfo(name="sparse.bin")
    info.type = tarfile.GNUTYPE_SPARSE
    tar.addfile(info)


def _pax_sparse_10(tar: tarfile.TarFile) -> None:
    # A GNU sparse 1.0 member: pax keys, and the sparse map in the member data.
    info = tarfile.TarInfo(name="sparse.bin")
    info.pax_headers = {"GNU.sparse.major": "1", "GNU.sparse.minor": "0"}
    sparse_map = b"1\n0\n0\n"
    info.size = len(sparse_map)
    tar.addfile(info, BytesIO(sparse_map))


def _headers_over_total(tar: tarfile.TarFile) -> None:
    # Each header is below the per-header limit, together they are above the total.
    for idx in range(3):
        tar.addfile(tarfile.TarInfo(name=f"{idx}" + "n" * 3000), BytesIO())


def _repack_with_head(
    source: Path,
    target: Path,
    add_head: Callable[[tarfile.TarFile], None],
    tar_format: int = tarfile.PAX_FORMAT,
    pax_headers: dict[str, str] | None = None,
) -> None:
    """Rewrite a METS-GBS archive with the members from `add_head` first."""
    with (
        tarfile.open(source, mode="r:gz") as src,
        tarfile.open(
            target, mode="w:gz", format=tar_format, pax_headers=pax_headers
        ) as dst,
    ):
        add_head(dst)
        for member in src:
            dst.addfile(member, src.extractfile(member))


@pytest.mark.parametrize(
    ("add_head", "tar_format", "pax_headers", "message"),
    [
        pytest.param(_long_name, tarfile.PAX_FORMAT, None, "one header", id="pax-x"),
        pytest.param(
            _no_head,
            tarfile.PAX_FORMAT,
            {"comment": "c" * 5000},
            "one header",
            id="pax-g",
        ),
        pytest.param(_long_name, tarfile.GNU_FORMAT, None, "one header", id="gnu-L"),
        pytest.param(_long_link, tarfile.GNU_FORMAT, None, "one header", id="gnu-K"),
        pytest.param(
            _headers_over_total, tarfile.PAX_FORMAT, None, "in total", id="total"
        ),
    ],
)
def test_extended_header_limit_rejects_archive(
    test_doc_path, tmp_path, monkeypatch, add_head, tar_format, pax_headers, message
):
    """Extended-header payloads above the limits stop detection and the backend
    before tarfile reads them, while the same archive passes the default limits."""
    archive = tmp_path / "large_header.tar.gz"
    _repack_with_head(test_doc_path, archive, add_head, tar_format, pax_headers)
    assert _DocumentConversionInput._detect_mets_gbs(archive) == "application/mets+xml"

    monkeypatch.setattr(tar_limits, "DEFAULT_TAR_HEADER_LIMITS", _LOW_TAR_HEADER_LIMITS)
    assert _DocumentConversionInput._detect_mets_gbs(archive) is None

    in_doc = InputDocument(
        path_or_stream=archive,
        format=InputFormat.METS_GBS,
        backend=MetsGbsDocumentBackend,
    )
    assert not in_doc.valid
    cause = get_input_rejection_cause(in_doc)
    assert isinstance(cause, ArchiveLimitError)
    assert message in str(cause)


@pytest.mark.parametrize(
    ("add_head", "tar_format"),
    [
        pytest.param(_sparse, tarfile.GNU_FORMAT, id="gnu-old"),
        pytest.param(_pax_sparse_10, tarfile.PAX_FORMAT, id="pax-1.0"),
    ],
)
def test_gnu_sparse_member_rejects_archive(
    test_doc_path, tmp_path, add_head, tar_format
):
    """A GNU sparse member is rejected before its sparse map is read."""
    archive = tmp_path / "sparse.tar.gz"
    _repack_with_head(test_doc_path, archive, add_head, tar_format)

    assert _DocumentConversionInput._detect_mets_gbs(archive) is None
    in_doc = InputDocument(
        path_or_stream=archive,
        format=InputFormat.METS_GBS,
        backend=MetsGbsDocumentBackend,
    )
    assert not in_doc.valid
    assert isinstance(get_input_rejection_cause(in_doc), ArchiveLimitError)


def test_long_member_name_within_header_limit_loads(test_doc_path, tmp_path):
    """A member with a long name, stored with a pax header, still loads."""
    archive = tmp_path / "long_name.tar.gz"
    _repack_with_head(
        test_doc_path,
        archive,
        lambda tar: tar.addfile(
            tarfile.TarInfo(name="d" * 150 + "/" + "f" * 150 + ".bin"), BytesIO()
        ),
    )

    assert _DocumentConversionInput._detect_mets_gbs(archive) == "application/mets+xml"
    doc_backend: MetsGbsDocumentBackend = _get_backend(archive)
    assert doc_backend.is_valid()
    page_backend: MetsGbsPageBackend = doc_backend.load_page(0)
    assert page_backend.is_valid()
    page_backend.unload()
    doc_backend.unload()


def _capture_opened_tars(monkeypatch) -> list[tarfile.TarFile]:
    opened_tars: list[tarfile.TarFile] = []
    original_open_tar_gz = mets_gbs_backend.open_tar_gz

    def tracking_open_tar_gz(*args, **kwargs):
        tar = original_open_tar_gz(*args, **kwargs)
        opened_tars.append(tar)
        return tar

    monkeypatch.setattr(mets_gbs_backend, "open_tar_gz", tracking_open_tar_gz)
    return opened_tars


def test_init_error_no_valid_mets_closes_tar(tmp_path, monkeypatch):
    """A path archive without valid METS XML closes its TarFile on init failure."""
    archive = tmp_path / "no_mets.tar.gz"
    with tarfile.open(archive, "w:gz") as tar_out:
        payload = b"<root/>"
        info = tarfile.TarInfo(name="not_mets.xml")
        info.size = len(payload)
        tar_out.addfile(info, BytesIO(payload))

    in_doc = InputDocument(
        path_or_stream=archive,
        format=InputFormat.METS_GBS,
        backend=_DummyBackend,
    )
    opened_tars = _capture_opened_tars(monkeypatch)

    with pytest.raises(DocumentLoadError):
        MetsGbsDocumentBackend(in_doc=in_doc, path_or_stream=archive)

    assert len(opened_tars) == 1
    assert opened_tars[0].closed is True


def test_init_error_exceeding_max_file_bytes_closes_tar(test_doc_path, monkeypatch):
    """A TarFile opened during init is closed when max_file_bytes is exceeded."""
    opened_tars = _capture_opened_tars(monkeypatch)
    options = MetsGbsBackendOptions(max_file_bytes=100)

    with pytest.raises(ValueError, match=r"exceeds.*size limit"):
        InputDocument(
            path_or_stream=test_doc_path,
            format=InputFormat.METS_GBS,
            backend=MetsGbsDocumentBackend,
            backend_options=options,
        )

    assert len(opened_tars) == 1
    assert opened_tars[0].closed is True


def test_init_error_bytesio_closes_tar_but_keeps_caller_stream_open(
    test_doc_path, monkeypatch
):
    """Failed init on a BytesIO closes the TarFile without closing caller's stream."""
    stream = BytesIO(test_doc_path.read_bytes())
    opened_tars = _capture_opened_tars(monkeypatch)
    options = MetsGbsBackendOptions(max_file_bytes=100)

    with pytest.raises(ValueError, match=r"exceeds.*size limit"):
        InputDocument(
            path_or_stream=stream,
            format=InputFormat.METS_GBS,
            backend=MetsGbsDocumentBackend,
            backend_options=options,
            filename=test_doc_path.name,
        )

    assert len(opened_tars) == 1
    assert opened_tars[0].closed is True
    assert stream.closed is False
