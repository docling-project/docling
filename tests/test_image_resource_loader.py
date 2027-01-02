# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for the shared image-resource loader and its safety limits."""

import base64
import socket
import struct
import threading
import zlib
from io import BytesIO
from urllib.parse import quote

import pytest
from PIL import Image

from docling.backend.utils.image_resource_loader import (
    ImageResourceLoader,
    validate_url_safety,
)
from docling.exceptions import OperationNotAllowed
from tests.fakes.image_server import SERVER_IP, local_server, use_test_network

_TEST_HOSTS = {
    "images.test": [SERVER_IP],
    "cdn.test": [SERVER_IP],
    "internal.test": ["10.0.0.7"],
    "dual.test": [SERVER_IP, "::1"],
}


@pytest.fixture
def server(monkeypatch):
    use_test_network(monkeypatch, _TEST_HOSTS)
    with local_server() as state:
        yield state


def _redirect(server, host: str, target: str) -> str:
    return server.url(host, f"/redirect?to={quote(target, safe='')}")


def test_validate_url_safety_requires_hostname():
    with pytest.raises(ValueError, match="must contain a valid hostname"):
        validate_url_safety("https:///no-host")


def test_validate_url_safety_rejects_unresolvable_hostname(monkeypatch):
    def failing_getaddrinfo(*args, **kwargs):
        raise socket.gaierror("no such host")

    monkeypatch.setattr(socket, "getaddrinfo", failing_getaddrinfo)
    with pytest.raises(ValueError, match="Cannot resolve hostname"):
        validate_url_safety("http://does-not-exist.invalid/file")


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "169.254.169.254",
        "[::1]",
        "[::ffff:127.0.0.1]",  # IPv4-mapped loopback
        "[64:ff9b::7f00:1]",  # NAT64-embedded 127.0.0.1
        "[64:ff9b:1::5db8:d822]",  # local-use NAT64 prefix
        "[2002:7f00:1::]",  # 6to4-embedded 127.0.0.1
    ],
)
def test_validate_url_safety_rejects_non_public_ip_literals(host):
    with pytest.raises(ValueError, match="restricted IP address"):
        validate_url_safety(f"http://{host}/file")


def test_validate_url_safety_rejects_when_any_record_is_private(monkeypatch):
    """A public IPv4 record does not excuse a loopback IPv6 record."""
    use_test_network(monkeypatch, {"dual.test": ["93.184.216.34", "::1"]})
    with pytest.raises(ValueError, match="restricted IP address"):
        validate_url_safety("http://dual.test/file")


def test_load_image_data_skips_svg():
    loader = ImageResourceLoader(enable_remote_fetch=True)
    assert loader.load_image_data("http://example.com/logo.svg", None) is None


def test_fetch_from_public_host(server):
    loader = ImageResourceLoader(enable_remote_fetch=True)
    data = loader.load_image_data(server.url("images.test", "/img.png"), None)
    assert data is not None and data.startswith(b"\x89PNG")


@pytest.mark.parametrize("host", ["internal.test", "dual.test", "localhost"])
def test_fetch_refuses_non_public_host(server, host):
    loader = ImageResourceLoader(enable_remote_fetch=True)
    with pytest.raises(ValueError, match="restricted IP address"):
        loader.load_image_data(server.url(host, "/img.png"), None)
    assert server.requests == []


def test_fetch_refuses_redirect_to_non_public_host(server):
    loader = ImageResourceLoader(enable_remote_fetch=True)
    start = _redirect(server, "images.test", server.url("localhost", "/img.png"))
    with pytest.raises(ValueError, match="restricted IP address"):
        loader.load_image_data(start, None)
    assert server.paths() == ["/redirect"]


def test_fetch_follows_redirects_up_to_limit(server):
    target = server.url("cdn.test", "/img.png")
    once = _redirect(server, "images.test", target)
    twice = _redirect(server, "images.test", once)

    loader = ImageResourceLoader(enable_remote_fetch=True, max_redirects=1)
    assert loader.load_image_data(once, None) is not None
    with pytest.raises(ValueError, match="maximum number of redirects"):
        loader.load_image_data(twice, None)


def test_fetch_connects_to_the_address_it_validated(server, monkeypatch):
    """Each hop is resolved once and the connection goes to that address.

    Later answers for the name (here a loopback address that is not allowed)
    are never used, and the original hostname is sent in the Host header.
    """
    answers = [SERVER_IP, "::1"]
    lookups: list[str] = []
    real_getaddrinfo = socket.getaddrinfo

    def changing_getaddrinfo(host, port, *args, **kwargs):
        if host == "changing.test":
            ip = answers[min(len(lookups), 1)]
            lookups.append(ip)
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            sockaddr = (ip, port or 0, 0, 0) if ":" in ip else (ip, port or 0)
            return [(family, socket.SOCK_STREAM, 6, "", sockaddr)]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", changing_getaddrinfo)
    loader = ImageResourceLoader(enable_remote_fetch=True)
    data = loader.load_image_data(server.url("changing.test", "/img.png"), None)

    assert data is not None and data.startswith(b"\x89PNG")
    assert lookups == [SERVER_IP]
    assert [r.host for r in server.requests] == [f"changing.test:{server.port}"]


def test_fetch_tries_next_validated_address(monkeypatch):
    """An address that refuses the connection is skipped for the next one."""
    use_test_network(
        monkeypatch,
        {"fallback.test": ["::1", SERVER_IP]},
        public_ips=["::1", SERVER_IP],
    )
    with local_server() as server:
        loader = ImageResourceLoader(enable_remote_fetch=True)
        data = loader.load_image_data(server.url("fallback.test", "/img.png"), None)
        assert server.paths() == ["/img.png"]
    assert data is not None and data.startswith(b"\x89PNG")


def test_fetch_goes_through_configured_proxy(server, monkeypatch):
    """With a proxy configured, the proxy connects to the destination."""
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://{SERVER_IP}:{server.port}")
    loader = ImageResourceLoader(enable_remote_fetch=True)
    data = loader.load_image_data("http://proxied.test/img.png", None)

    assert data is not None and data.startswith(b"\x89PNG")
    assert [r.path for r in server.requests] == ["http://proxied.test/img.png"]


def test_fetch_does_not_affect_other_name_lookups(server):
    """While a fetch is in flight, lookups in other threads resolve normally."""
    loader = ImageResourceLoader(enable_remote_fetch=True)
    errors: list[BaseException] = []

    def fetch() -> None:
        try:
            loader.load_image_data(server.url("images.test", "/slow.png"), None)
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=fetch)
    worker.start()
    try:
        assert server.slow_started.wait(timeout=10)
        infos = socket.getaddrinfo("localhost", 80, proto=socket.IPPROTO_TCP)
        assert infos
    finally:
        server.release_slow.set()
        worker.join(timeout=10)
    assert errors == []


def test_headers_sent_only_to_allowed_origins(server):
    loader = ImageResourceLoader(
        enable_remote_fetch=True,
        headers={"X-Api-Key": "k"},
        header_origins=[server.url("images.test", "")],
    )
    loader.load_image_data(server.url("images.test", "/img.png"), None)
    loader.load_image_data(server.url("cdn.test", "/img.png"), None)
    loader.load_image_data(
        _redirect(server, "images.test", server.url("cdn.test", "/img.png")), None
    )

    received = [
        (r.host.split(":")[0], r.headers.get("X-Api-Key")) for r in server.requests
    ]
    assert received == [
        ("images.test", "k"),
        ("cdn.test", None),
        ("images.test", "k"),
        ("cdn.test", None),
    ]


def test_headers_not_sent_without_allowed_origin(server):
    loader = ImageResourceLoader(enable_remote_fetch=True, headers={"X-Api-Key": "k"})
    loader.load_image_data(server.url("images.test", "/img.png"), None)
    assert "X-Api-Key" not in server.requests[0].headers


def test_fetch_exceeding_size_limit(server):
    loader = ImageResourceLoader(enable_remote_fetch=True, max_remote_image_bytes=10)
    with pytest.raises(ValueError, match="size"):
        loader.load_image_data(server.url("images.test", "/img.png"), None)


def test_remote_fetch_disabled():
    loader = ImageResourceLoader()
    with pytest.raises(OperationNotAllowed):
        loader.load_image_data("http://images.test/img.png", None)


def test_load_image_data_missing_local_file(tmp_path):
    loader = ImageResourceLoader(enable_local_fetch=True)
    base_path = str(tmp_path / "doc.html")
    missing = str(tmp_path / "missing.png")

    with pytest.raises(ValueError, match="File does not exist or it is not readable"):
        loader.load_image_data(missing, base_path)


def test_load_image_data_local_requires_base_path():
    loader = ImageResourceLoader(enable_local_fetch=True)
    with pytest.raises(OperationNotAllowed, match="requires base_path"):
        loader.load_image_data("/some/where/image.png", None)


def _png_header_data_uri(width: int, height: int) -> str:
    """A PNG that declares ``width`` x ``height`` pixels but has no pixel data."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b""))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _png_data_uri(width: int, height: int, dpi: tuple[int, int] | None = None) -> str:
    buffer = BytesIO()
    Image.new("RGB", (width, height)).save(
        buffer, format="PNG", **({} if dpi is None else {"dpi": dpi})
    )
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_zero_dpi_image_defaults_to_72_dpi():
    ref = ImageResourceLoader().create_image_ref(_png_data_uri(4, 4, dpi=(0, 0)), None)

    assert ref is not None
    assert ref.dpi == 72


def test_image_over_pixel_limit_is_skipped():
    loader = ImageResourceLoader(max_image_pixels=63)

    assert loader.create_image_ref(_png_data_uri(7, 9), None) is not None
    with pytest.warns(UserWarning, match="8x8 pixels exceeds the limit of 63"):
        assert loader.create_image_ref(_png_data_uri(8, 8), None) is None


def test_image_over_pillow_pixel_limit_is_skipped():
    # Above twice Image.MAX_IMAGE_PIXELS, Pillow refuses to open the image.
    loader = ImageResourceLoader(max_image_pixels=10**9)

    with pytest.warns(UserWarning, match="400000000 pixels"):
        assert loader.create_image_ref(_png_header_data_uri(20000, 20000), None) is None


def test_data_uri_over_size_limit_is_rejected():
    loader = ImageResourceLoader(max_image_data_base64_bytes=8)

    assert loader.load_image_data("data:image/png;base64,AAAAAAAAAAA=", None)
    with pytest.raises(ValueError, match="exceeds size limit of 8 bytes"):
        loader.load_image_data("data:image/png;base64,AAAAAAAAAAAAAAAA", None)


@pytest.mark.parametrize(
    "encoded",
    [
        "AAAA\nAAAA\nAAA=",
        "AAAA\r\nAAAA\r\nAAA=\r\n",
        " AAAA AAAA\tAAA= ",
    ],
)
def test_data_uri_wrapped_whitespace_at_size_limit(encoded):
    loader = ImageResourceLoader(max_image_data_base64_bytes=8)

    data = loader.load_image_data(f"data:image/png;base64,{encoded}", None)

    assert data == b"\x00" * 8


def test_data_uri_wrapped_over_size_limit_is_rejected():
    loader = ImageResourceLoader(max_image_data_base64_bytes=8)

    with pytest.raises(ValueError, match="exceeds size limit of 8 bytes"):
        loader.load_image_data("data:image/png;base64,AAAA\nAAAA\nAAAA", None)


def test_data_uri_empty_payload_returns_empty_bytes():
    loader = ImageResourceLoader(max_image_data_base64_bytes=8)

    assert loader.load_image_data("data:image/png;base64,", None) == b""


def test_data_uri_exact_boundary_padding_variants():
    loader = ImageResourceLoader(max_image_data_base64_bytes=7)

    # 7 bytes -> 10 base64 chars + "==" -> decoded size 7
    payload_7 = base64.b64encode(b"abcdefg").decode()
    assert (
        loader.load_image_data(f"data:image/png;base64,{payload_7}\n", None)
        == b"abcdefg"
    )

    # 8 bytes -> exceeds limit 7
    payload_8 = base64.b64encode(b"abcdefgh").decode()
    with pytest.raises(ValueError, match="exceeds size limit of 7 bytes"):
        loader.load_image_data(f"data:image/png;base64,{payload_8}\n", None)


def test_data_uri_invalid_base64_raises_value_error():
    loader = ImageResourceLoader(max_image_data_base64_bytes=8)

    with pytest.raises(ValueError):
        loader.load_image_data("data:image/png;base64,ABC", None)


def _jpeg_data_uri(data: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def _jpeg(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_create_image_ref_skips_undecodable_image():
    # A truncated file only fails when Pillow decodes it, with an OSError.
    data = _jpeg(Image.new("RGB", (200, 100), "red"))
    truncated = _jpeg_data_uri(data[: len(data) // 2])

    with pytest.warns(UserWarning, match="Could not process an image"):
        assert ImageResourceLoader().create_image_ref(truncated, None) is None


def test_create_image_ref_applies_exif_orientation():
    # A 200x100 readout with a black corner, tagged to be turned a quarter
    # clockwise: a browser shows it 100x200 with the corner at the top right.
    image = Image.new("RGB", (200, 100), "white")
    image.paste((0, 0, 0), (0, 0, 20, 20))
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif)

    ref = ImageResourceLoader().create_image_ref(
        _jpeg_data_uri(buffer.getvalue()), None
    )

    assert ref is not None
    assert ref.pil_image is not None
    assert ref.pil_image.size == (100, 200)
    assert min(ref.pil_image.getpixel((ref.pil_image.width - 3, 2))) < 128


@pytest.mark.parametrize(
    "uri",
    [
        "HTTP://images.test/img.png",
        "HTTPS://images.test/img.png",
        "HtTpS://images.test/img.png",
        "DATA:image/png;base64,AAAA",
        "Data:IMAGE/PNG;BASE64,AAAA",
    ],
)
def test_resolve_relative_path_preserves_case_insensitive_uri_schemes(tmp_path, uri):
    loader = ImageResourceLoader()
    base_path = str(tmp_path / "doc.html")

    assert loader.resolve_relative_path(uri, base_path) == uri


@pytest.mark.parametrize("uri", ["FILE:///etc/passwd", "File:///etc/passwd"])
def test_resolve_relative_path_rejects_uppercase_file_uri_absolute_path(tmp_path, uri):
    loader = ImageResourceLoader()
    base_path = str(tmp_path / "doc.html")

    with pytest.raises(ValueError, match="Absolute paths are not allowed"):
        loader.resolve_relative_path(uri, base_path)


def test_load_image_ref_handles_uppercase_http_scheme_with_local_base(server, tmp_path):
    loader = ImageResourceLoader(enable_remote_fetch=True)
    url = server.url("images.test", "/img.png").replace("http://", "HTTP://", 1)

    ref = loader.load_image_ref(url, str(tmp_path / "doc.html"))

    assert ref is not None
    assert server.paths() == ["/img.png"]


@pytest.mark.parametrize(
    "prefix",
    [
        "DATA:image/png;base64,",
        "Data:IMAGE/PNG;BASE64,",
    ],
)
def test_load_image_ref_handles_case_insensitive_data_uri(tmp_path, prefix):
    payload = _png_data_uri(4, 4).split(",", 1)[1]
    loader = ImageResourceLoader()

    ref = loader.load_image_ref(prefix + payload, str(tmp_path / "doc.html"))

    assert ref is not None
    assert ref.pil_image is not None
    assert ref.pil_image.size == (4, 4)
