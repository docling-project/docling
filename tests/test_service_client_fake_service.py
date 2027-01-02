# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Service client tests driven against a real in-process docling-serve fake.

The existing unit tests reach into ``client._http_client`` to install an
``httpx.MockTransport``, which cannot exercise anything below the request
layer. Here the client talks to a real socket, so submission, the polling
loop, target negotiation, retries, artifact download and the error taxonomy
all run as they would against a live service.

Assertions target outcomes that survive a wire-format change -- the resulting
document, the status, the exception type -- not the exact bytes exchanged.
"""

from __future__ import annotations

import io
import ipaddress
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

import docling.service_client.client as client_module
from docling.datamodel.base_models import ConversionStatus
from docling.datamodel.service.responses import PresignedUrlConvertDocumentResponse
from docling.datamodel.service.targets import (
    AzureBlobTarget,
    GoogleCloudStorageTarget,
    GoogleDriveTarget,
    InBodyTarget,
    PresignedUrlTarget,
    S3Target,
    ZipTarget,
)
from docling.service_client import (
    AsyncDoclingServiceClient,
    ConversionError,
    DoclingServiceClient,
    RawServiceResult,
    ServiceUnavailableError,
)
from docling.service_client.client import ConversionItem, StatusWatcherKind
from docling.service_client.exceptions import ServiceError, TaskNotFoundError
from tests.fakes.docling_serve import FakeDoclingServe
from tests.fakes.http_service import FakeService, Response

SOURCE = "https://example.com/report.pdf"


@pytest.fixture
def serve() -> Iterator[FakeDoclingServe]:
    """A running fake docling-serve; also exposes the underlying HTTP service."""
    fake_service = FakeService()
    route_pack = FakeDoclingServe()
    fake_service.include(route_pack.router)
    fake_service.start()
    # Presigned artifact URIs must point back at this server, whose port is
    # only known once it is bound.
    route_pack.base_url = fake_service.base_url
    route_pack.service = fake_service
    try:
        yield route_pack
    finally:
        fake_service.stop()


@pytest.fixture
def service(serve: FakeDoclingServe) -> FakeService:
    return serve.service


@pytest.fixture
def client(service: FakeService) -> Iterator[DoclingServiceClient]:
    with DoclingServiceClient(
        url=service.base_url,
        # The fake answers polls immediately rather than long-polling, so drop
        # the client-side cadence that would otherwise pace each poll by 5s.
        status_watcher=StatusWatcherKind.POLLING,
        poll_server_wait=0.01,
        poll_client_interval=0.01,
    ) as remote:
        yield remote


def _resolve_to_loopback(host: str) -> list[ipaddress.IPv4Address]:
    return [ipaddress.IPv4Address("127.0.0.1")]


@pytest.fixture
def allow_loopback_artifacts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let artifact downloads reach the loopback fake.

    ``resolve_public_addresses`` is an SSRF guard that rejects non-routable
    hosts by design, which includes the test server. The guard itself is
    covered by ``test_presigned_artifact_on_a_loopback_host_is_refused``.
    """
    monkeypatch.setattr(client_module, "resolve_public_addresses", _resolve_to_loopback)


# -- basic endpoints -----------------------------------------------------


def test_health_and_version_reach_the_service(client, service):
    assert client.health().status == "ok"
    assert client.version()["version"] == "0.0.0-fake"
    assert [r.path for r in service.requests] == ["/health", "/version"]


def test_base_url_including_v1_is_rejected(service):
    """The client owns the /v1 prefix; callers pass the service root."""
    with pytest.raises(ValueError, match="not include /v1"):
        DoclingServiceClient(url=f"{service.base_url}/v1")


@pytest.mark.parametrize("bad_url", ["ftp://example.com", "not-a-url", ""])
def test_non_http_base_urls_are_rejected(bad_url):
    with pytest.raises(ValueError, match="absolute http"):
        DoclingServiceClient(url=bad_url)


def test_base_url_with_query_or_fragment_is_rejected(service):
    with pytest.raises(ValueError, match="query or fragment"):
        DoclingServiceClient(url=f"{service.base_url}/?token=abc")


# -- the convert flow ----------------------------------------------------


def test_convert_with_an_inbody_target_returns_the_document(client, service):
    job = client.submit(SOURCE, target=InBodyTarget())
    result = job.result()

    assert result.status == ConversionStatus.SUCCESS
    assert "Fake service result" in result.document.export_to_markdown()


def test_convert_polls_until_the_task_reaches_a_terminal_status(
    client, service, serve, allow_loopback_artifacts
):
    serve.polls_before_success = 3

    result = client.convert(SOURCE)

    assert result.status == ConversionStatus.SUCCESS
    polls = service.requests_for("GET", r"/v1/status/poll/.*")
    # pending -> started x3 -> success: the loop genuinely iterated.
    assert len(polls) == 4


def test_convert_downloads_presigned_artifacts(
    client, service, allow_loopback_artifacts
):
    result = client.convert(SOURCE)

    assert result.status == ConversionStatus.SUCCESS
    assert "Fake service result" in result.document.export_to_markdown()
    assert service.requests_for("GET", r"/artifacts/.*/json")


def test_presigned_artifact_on_a_loopback_host_is_refused(client):
    """The SSRF guard must reject artifact URLs that are not globally routable."""
    result = client.convert(SOURCE, raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE
    assert any("non-public URL" in item.error_message for item in result.errors), (
        result.errors
    )


def test_presigned_artifact_on_an_allowlisted_private_origin_is_downloaded(
    service,
):
    with DoclingServiceClient(
        url=service.base_url,
        status_watcher=StatusWatcherKind.POLLING,
        poll_server_wait=0.01,
        poll_client_interval=0.01,
        artifact_url_allowlist=[service.base_url],
    ) as remote:
        result = remote.convert(SOURCE)

    assert result.status == ConversionStatus.SUCCESS
    assert service.requests_for("GET", r"/artifacts/.*/json")


def test_redirect_from_an_allowlisted_origin_to_a_private_host_is_refused(
    serve, service
):
    """The allowlist applies to each redirect hop, not only to the first URL."""
    port = service.base_url.rsplit(":", 1)[1]
    service.respond_once(
        "GET",
        r"/artifacts/.*/json",
        Response(
            status=302,
            headers={"Location": f"http://localhost:{port}/artifacts/x/json"},
        ),
    )

    with DoclingServiceClient(
        url=service.base_url,
        status_watcher=StatusWatcherKind.POLLING,
        poll_server_wait=0.01,
        poll_client_interval=0.01,
        artifact_url_allowlist=[service.base_url],
    ) as remote:
        result = remote.convert(SOURCE, raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE
    assert any(
        "non-public URL: http://localhost:" in item.error_message
        for item in result.errors
    ), result.errors


@pytest.mark.parametrize("many", [False, True], ids=["convert", "convert_all"])
def test_presigned_artifact_is_fetched_from_the_validated_address(
    client, serve, service, allow_loopback_artifacts, many
):
    """The download connects to the address the guard validated.

    ``.invalid`` never resolves, so the download succeeds only if the client
    connects to the validated address instead of resolving the hostname again.
    The hostname is still sent in the Host header.
    """
    port = service.base_url.rsplit(":", 1)[1]
    serve.base_url = f"http://artifacts.invalid:{port}"

    if many:
        results = list(client.convert_all([SOURCE]))
    else:
        results = [client.convert(SOURCE)]

    assert [r.status for r in results] == [ConversionStatus.SUCCESS]
    artifact_requests = service.requests_for("GET", r"/artifacts/.*")
    assert artifact_requests
    assert {r.headers["host"] for r in artifact_requests} == {
        f"artifacts.invalid:{port}"
    }


def test_presigned_artifact_in_no_proxy_is_fetched_directly(
    client, serve, service, allow_loopback_artifacts, monkeypatch
):
    """A host in ``NO_PROXY`` is fetched directly, also after address pinning.

    ``NO_PROXY`` names the hostname, not the validated address. The download
    must not match the address against the proxy settings again, or it is sent
    to the proxy. The sync service client already exists, so it keeps no proxy.
    """
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9")
    monkeypatch.setenv("NO_PROXY", "artifacts.invalid")
    monkeypatch.delenv("no_proxy", raising=False)
    port = service.base_url.rsplit(":", 1)[1]
    serve.base_url = f"http://artifacts.invalid:{port}"

    assert client.convert(SOURCE).status == ConversionStatus.SUCCESS


def test_convert_falls_back_to_inbody_when_presigned_is_unsupported(client, service):
    """A service without artifact storage rejects presigned; the client retargets."""
    # Only the first submission is rejected, so the InBody retry succeeds.
    service.respond_once(
        "POST",
        r"/v1/convert/source/async",
        Response(
            status=422,
            body={
                "detail": "This deployment requires artifact storage to be configured"
            },
        ),
    )

    result = client.convert(SOURCE)

    assert result.status == ConversionStatus.SUCCESS
    assert len(service.requests_for("POST", r"/v1/convert/source/async")) == 2


# -- failure handling ----------------------------------------------------


def test_task_failure_raises_conversion_error(client, serve):
    serve.terminal_status = ConversionStatus.FAILURE

    with pytest.raises(ConversionError):
        client.convert(SOURCE)


def test_task_failure_is_returned_when_raises_on_error_is_false(client, serve):
    serve.terminal_status = ConversionStatus.FAILURE

    result = client.convert(SOURCE, raises_on_error=False)

    assert result.status == ConversionStatus.FAILURE


def test_unknown_task_poll_raises_task_not_found(client, service):
    service.add_route(
        "GET",
        r"/v1/status/poll/.*",
        lambda request, match: Response(status=404, body={"detail": "gone"}),
    )

    with pytest.raises(TaskNotFoundError):
        client.convert(SOURCE)


def test_server_error_on_submit_raises_a_service_error(service):
    service.add_route(
        "POST",
        r"/v1/convert/source/async",
        lambda request, match: Response(status=500, body={"detail": "boom"}),
    )

    # retries=0: this asserts the error surfaces, not that it is retried, and
    # the default three retries would spend 7s in exponential backoff first.
    # Retry behaviour has its own tests below.
    with DoclingServiceClient(
        url=service.base_url,
        status_watcher=StatusWatcherKind.POLLING,
        poll_server_wait=0.01,
        poll_client_interval=0.01,
        http_retries=0,
    ) as remote:
        with pytest.raises(ServiceError):
            remote.convert(SOURCE)


def test_unreachable_service_raises_service_unavailable(service):
    base_url = service.base_url
    service.stop()

    with DoclingServiceClient(
        url=base_url, status_watcher=StatusWatcherKind.POLLING
    ) as remote:
        with pytest.raises(ServiceUnavailableError):
            remote.health()


# -- retries -------------------------------------------------------------


@pytest.mark.parametrize("status", [500, 502])
def test_server_errors_on_poll_are_retried(
    client, service, allow_loopback_artifacts, status
):
    """500 and 502 retry on an exponential backoff, with no header needed."""
    service.respond_once(
        "GET", r"/v1/status/poll/.*", Response(status=status, body={"detail": "boom"})
    )

    result = client.convert(SOURCE)

    assert result.status == ConversionStatus.SUCCESS
    assert len(service.requests_for("GET", r"/v1/status/poll/.*")) >= 3


@pytest.mark.parametrize("status", [429, 503])
def test_throttling_responses_are_retried_when_retry_after_is_present(
    client, service, allow_loopback_artifacts, status
):
    service.respond_once(
        "GET",
        r"/v1/status/poll/.*",
        Response(
            status=status, body={"detail": "slow down"}, headers={"Retry-After": "0"}
        ),
    )

    result = client.convert(SOURCE)

    assert result.status == ConversionStatus.SUCCESS
    assert len(service.requests_for("GET", r"/v1/status/poll/.*")) >= 3


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        # 4xx and 5xx map to different exception types in the taxonomy.
        (429, ServiceError),
        (503, ServiceUnavailableError),
    ],
)
def test_throttling_without_retry_after_is_surfaced_immediately(
    client, service, status, expected
):
    """Without the header the client cannot know how long to wait, so it gives up."""
    service.add_route(
        "GET",
        r"/v1/status/poll/.*",
        lambda request, match: Response(status=status, body={"detail": "no header"}),
    )

    with pytest.raises(expected):
        client.convert(SOURCE)

    assert len(service.requests_for("GET", r"/v1/status/poll/.*")) == 1


def test_client_error_on_poll_is_not_retried(client, service):
    service.add_route(
        "GET",
        r"/v1/status/poll/.*",
        lambda request, match: Response(status=400, body={"detail": "bad request"}),
    )

    with pytest.raises(ServiceError):
        client.convert(SOURCE)

    assert len(service.requests_for("GET", r"/v1/status/poll/.*")) == 1


# -- multiple documents --------------------------------------------------


def test_convert_all_yields_one_result_per_source(
    client, service, allow_loopback_artifacts
):
    sources = [
        "https://example.com/a.pdf",
        "https://example.com/b.pdf",
        "https://example.com/c.pdf",
    ]

    results = list(client.convert_all(sources))

    assert len(results) == 3
    assert all(r.status == ConversionStatus.SUCCESS for r in results)
    assert len(service.requests_for("POST", r"/v1/convert/source/async")) == 3


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("yield_first", [False, True])
def test_submit_and_retrieve_each_propagates_input_errors(
    client: DoclingServiceClient, ordered: bool, yield_first: bool
) -> None:
    input_error = OSError("input manifest read failed")

    def items() -> Iterator[ConversionItem]:
        if yield_first:
            yield ConversionItem(source=SOURCE, metadata="first")
        raise input_error

    outcomes = []
    with pytest.raises(OSError, match="input manifest read failed") as caught:
        for outcome in client.submit_and_retrieve_each(
            items(), target=InBodyTarget(), max_in_flight=1, ordered=ordered
        ):
            outcomes.append(outcome)

    assert caught.value is input_error
    assert len(outcomes) == int(yield_first)
    if yield_first:
        item, result = outcomes[0]
        assert item.metadata == "first"
        assert not isinstance(result, BaseException)
        assert result.status == ConversionStatus.SUCCESS


def test_submit_returns_a_job_whose_status_can_be_polled(client, serve):
    serve.polls_before_success = 2

    job = client.submit(SOURCE, target=InBodyTarget())
    statuses = [update.task_status for update in job.watch(timeout=30)]

    assert statuses[-1] == ConversionStatus.SUCCESS


# -- the async client ----------------------------------------------------
#
# The same fake serves AsyncDoclingServiceClient unchanged: a real socket does
# not care which client library or event loop is on the other end.


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def async_client_kwargs(service: FakeService) -> dict[str, object]:
    return {
        "url": service.base_url,
        "status_watcher": StatusWatcherKind.POLLING,
        "poll_server_wait": 0.01,
        "poll_client_interval": 0.01,
    }


@pytest.mark.anyio
async def test_async_client_reaches_health_and_version(async_client_kwargs, service):
    async with AsyncDoclingServiceClient(**async_client_kwargs) as remote:
        assert (await remote.health()).status == "ok"
        assert (await remote.version())["version"] == "0.0.0-fake"


@pytest.mark.anyio
async def test_async_submit_awaits_the_converted_document(async_client_kwargs, serve):
    serve.polls_before_success = 2

    async with AsyncDoclingServiceClient(**async_client_kwargs) as remote:
        job = await remote.submit(SOURCE, target=InBodyTarget())
        result = await job.result(timeout=30)

    assert result.status == ConversionStatus.SUCCESS
    assert "Fake service result" in result.document.export_to_markdown()


@pytest.mark.anyio
async def test_async_watch_yields_every_status_transition(async_client_kwargs, serve):
    serve.polls_before_success = 2

    async with AsyncDoclingServiceClient(**async_client_kwargs) as remote:
        job = await remote.submit(SOURCE, target=InBodyTarget())
        statuses = [update.task_status async for update in job.watch(timeout=30)]

    assert statuses[-1] == ConversionStatus.SUCCESS
    assert ConversionStatus.STARTED in statuses


@pytest.mark.anyio
async def test_async_submit_and_retrieve_each_covers_every_item(
    async_client_kwargs, service
):
    items = [
        ConversionItem(source="https://example.com/a.pdf", metadata="a"),
        ConversionItem(source="https://example.com/b.pdf", metadata="b"),
    ]

    async with AsyncDoclingServiceClient(**async_client_kwargs) as remote:
        pairs = [
            pair
            async for pair in remote.submit_and_retrieve_each(
                items, target=InBodyTarget()
            )
        ]

    assert len(pairs) == 2
    assert {item.metadata for item, _ in pairs} == {"a", "b"}
    assert not [result for _, result in pairs if isinstance(result, Exception)]
    assert len(service.requests_for("POST", r"/v1/convert/source/async")) == 2


@pytest.mark.anyio
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("yield_first", [False, True])
async def test_async_submit_and_retrieve_each_propagates_input_errors(
    async_client_kwargs: dict[str, object], ordered: bool, yield_first: bool
) -> None:
    input_error = OSError("input manifest read failed")

    def items() -> Iterator[ConversionItem]:
        if yield_first:
            yield ConversionItem(source=SOURCE, metadata="first")
        raise input_error

    outcomes = []
    async with AsyncDoclingServiceClient(**async_client_kwargs) as remote:
        with pytest.raises(OSError, match="input manifest read failed") as caught:
            async for outcome in remote.submit_and_retrieve_each(
                items(), target=InBodyTarget(), max_in_flight=1, ordered=ordered
            ):
                outcomes.append(outcome)

    assert caught.value is input_error
    assert len(outcomes) == int(yield_first)
    if yield_first:
        item, result = outcomes[0]
        assert item.metadata == "first"
        assert not isinstance(result, BaseException)
        assert result.status == ConversionStatus.SUCCESS


@pytest.mark.anyio
async def test_async_client_surfaces_submit_errors(async_client_kwargs, service):
    service.add_route(
        "POST",
        r"/v1/convert/source/async",
        lambda request, match: Response(status=500, body={"detail": "boom"}),
    )

    # See the sync counterpart: retries=0 keeps this off the 7s backoff path.
    async with AsyncDoclingServiceClient(
        **{**async_client_kwargs, "http_retries": 0}
    ) as remote:
        with pytest.raises(ServiceError):
            await remote.submit(SOURCE, target=InBodyTarget())


BATCH_SOURCES = [
    {"kind": "http", "url": "https://example.com/a.pdf"},
    {"kind": "http", "url": "https://example.com/b.pdf"},
]


def test_submit_batch_reaches_the_batch_endpoint(client, service):
    """Batch submission uses its own route, distinct from per-source submits."""
    job = client.submit_batch(sources=BATCH_SOURCES, target=PresignedUrlTarget())

    assert job.task_id
    assert len(service.requests_for("POST", r"/v1/convert/source/batch")) == 1
    # The per-source route must not have been used for a batch submission.
    assert not service.requests_for("POST", r"/v1/convert/source/async")


def test_submit_batch_rejects_a_non_storage_target(client):
    """Batch results go to storage, so InBody is not a valid batch target."""
    with pytest.raises(ValidationError):
        client.submit_batch(sources=BATCH_SOURCES, target=InBodyTarget())


def test_submit_batch_requires_exactly_one_of_target_or_targets(client):
    with pytest.raises(ValueError, match="requires either"):
        client.submit_batch(sources=BATCH_SOURCES)

    with pytest.raises(ValueError, match="only one"):
        client.submit_batch(
            sources=BATCH_SOURCES,
            target=PresignedUrlTarget(),
            targets=[PresignedUrlTarget()],
        )


def _storage_target_cases():
    return [
        pytest.param(
            S3Target(
                endpoint="s3.example.org",
                access_key="key",
                secret_key="secret",
                bucket="output",
                key_prefix="converted/",
            ),
            "s3",
            id="s3",
        ),
        pytest.param(
            AzureBlobTarget(
                account_name="acct",
                container="converted",
                connection_string="UseDevelopmentStorage=true",
                blob_prefix="done/",
            ),
            "azure_blob",
            id="azure_blob",
        ),
        pytest.param(
            GoogleCloudStorageTarget(bucket="converted", key_prefix="done/"),
            "google_cloud_storage",
            id="gcs",
        ),
        pytest.param(
            GoogleDriveTarget(
                path_id="folder-123",
                refresh_token="refresh-tok",
                credentials_path="/tmp/creds.json",
            ),
            "google_drive",
            id="google_drive",
        ),
    ]


@pytest.mark.parametrize(("target", "expected_kind"), _storage_target_cases())
def test_submit_and_retrieve_each_returns_counts_result_for_storage_targets(
    client: DoclingServiceClient,
    service: FakeService,
    target,
    expected_kind: str,
) -> None:
    items = [
        ConversionItem(source="https://example.com/a.pdf", metadata="a"),
        ConversionItem(source="https://example.com/b.pdf", metadata="b"),
    ]

    pairs = list(client.submit_and_retrieve_each(items, target=target, ordered=True))

    assert [item.metadata for item, _ in pairs] == ["a", "b"]
    for _, result in pairs:
        assert isinstance(result, PresignedUrlConvertDocumentResponse)
        assert result.num_converted == 1
        assert result.num_succeeded == 1
        assert result.num_failed == 0
    submits = service.requests_for("POST", r"/v1/convert/source/async")
    assert len(submits) == 2
    assert all(req.json()["target"]["kind"] == expected_kind for req in submits)


@pytest.mark.anyio
@pytest.mark.parametrize(("target", "expected_kind"), _storage_target_cases())
async def test_async_submit_and_retrieve_each_returns_counts_result_for_storage_targets(
    async_client_kwargs: dict[str, object],
    service: FakeService,
    target,
    expected_kind: str,
) -> None:
    items = [
        ConversionItem(source="https://example.com/a.pdf", metadata="a"),
        ConversionItem(source="https://example.com/b.pdf", metadata="b"),
    ]

    async with AsyncDoclingServiceClient(**async_client_kwargs) as remote:
        pairs = [
            pair
            async for pair in remote.submit_and_retrieve_each(
                items, target=target, ordered=True
            )
        ]

    assert [item.metadata for item, _ in pairs] == ["a", "b"]
    for _, result in pairs:
        assert isinstance(result, PresignedUrlConvertDocumentResponse)
        assert result.num_converted == 1
        assert result.num_succeeded == 1
        assert result.num_failed == 0
    submits = service.requests_for("POST", r"/v1/convert/source/async")
    assert len(submits) == 2
    assert all(req.json()["target"]["kind"] == expected_kind for req in submits)


def test_submit_and_retrieve_each_returns_raw_zip_result_for_zip_target(
    client: DoclingServiceClient,
    tmp_path: Path,
) -> None:
    sample = tmp_path / "local.pdf"
    sample.write_bytes(b"%PDF-1.4\n%%EOF\n")
    items = [
        ConversionItem(source=SOURCE, metadata="url"),
        ConversionItem(source=sample, metadata="file"),
    ]

    pairs = list(
        client.submit_and_retrieve_each(items, target=ZipTarget(), ordered=True)
    )

    assert [item.metadata for item, _ in pairs] == ["url", "file"]
    for _, result in pairs:
        assert isinstance(result, RawServiceResult)
        assert result.content_type == "application/zip"
        assert result.filename is not None and result.filename.endswith(".zip")
        with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
            assert "Fake service result" in archive.read("result.md").decode("utf-8")


@pytest.mark.anyio
async def test_async_submit_and_retrieve_each_returns_raw_zip_result_for_zip_target(
    async_client_kwargs: dict[str, object],
) -> None:
    items = [
        ConversionItem(source="https://example.com/a.pdf", metadata="a"),
        ConversionItem(source="https://example.com/b.pdf", metadata="b"),
    ]

    async with AsyncDoclingServiceClient(**async_client_kwargs) as remote:
        pairs = [
            pair
            async for pair in remote.submit_and_retrieve_each(
                items, target=ZipTarget(), ordered=True
            )
        ]

    assert [item.metadata for item, _ in pairs] == ["a", "b"]
    for _, result in pairs:
        assert isinstance(result, RawServiceResult)
        assert result.content_type == "application/zip"
        assert result.filename is not None and result.filename.endswith(".zip")
        with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
            assert "Fake service result" in archive.read("result.md").decode("utf-8")
