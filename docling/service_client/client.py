# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Synchronous client SDK for docling-serve."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import mimetypes
import re
import sys
import tempfile
import time
import warnings
import zipfile
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from io import BytesIO
from pathlib import Path, PurePath
from typing import IO, TYPE_CHECKING, Any, TypeAlias, TypeVar
from urllib.parse import urlencode, urlparse

import httpx
from docling_core.types.doc import DoclingDocument, ImageRef, PictureItem
from docling_core.types.doc.common.constants import CURRENT_VERSION
from docling_core.types.io import DocumentStream
from PIL import Image as PILImage
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    SecretBytes,
    SecretStr,
    TypeAdapter,
    ValidationError,
)
from requests.utils import get_environ_proxies, select_proxy

from docling.backend.noop_backend import NoOpBackend
from docling.backend.utils.image_resource_loader import resolve_public_addresses
from docling.datamodel.base_models import (
    ConfidenceReport,
    ConversionStatus,
    DoclingComponentType,
    ErrorItem,
    FailureCategory,
    FormatToExtensions,
    InputFormat,
    OutputFormat,
)
from docling.datamodel.document import AssembledUnit, ConversionResult, InputDocument
from docling.datamodel.extraction import (
    EXTRACTION_RESULT_VERSION,
    DocumentExtractionResult,
    ExtractionItem,
    ExtractionSpec,
    PageScope,
)
from docling.datamodel.service.callbacks import CallbackSpec
from docling.datamodel.service.chunking import (
    HierarchicalChunkerOptions,
    HybridChunkerOptions,
)
from docling.datamodel.service.extraction_compat import ACCEPT_EXTRACTION_VERSION_HEADER
from docling.datamodel.service.options import (
    ConvertDocumentsOptions as ConvertDocumentsRequestOptions,
    ExtractDocumentsOptions,
)
from docling.datamodel.service.requests import (
    AnyHttpSourceRequest,
    BatchConvertSourcesRequest,
    BatchSourceRequestInput,
    BatchTargetRequest,
    BatchTargetRequestInput,
    ConvertDocumentsRequest,
    ExtractSourceRequestInput,
    ExtractSourceRequestItem,
    ExtractSourcesRequest,
    ExtractTargetRequest,
    FileSourceRequest,
    GenericTargetRequest,
    HttpSourceRequest,
)
from docling.datamodel.service.responses import (
    ArtifactRef,
    ChunkDocumentResponse,
    ConvertDocumentResponse,
    DocumentArtifactItem,
    ExtractDocumentResponse,
    ExtractionDocumentResult,
    HealthCheckResponse,
    PresignedUrlConvertDocumentResponse,
    PresignedUrlConvertResponse,
    TaskFailureResult,
    TaskStatusResponse,
    UsageLimitExceededResponse,
)
from docling.datamodel.service.targets import (
    AzureBlobTarget,
    GoogleCloudStorageTarget,
    GoogleDriveTarget,
    InBodyTarget,
    PresignedUrlTarget,
    S3Target,
    ZipTarget,
)
from docling.datamodel.settings import DocumentLimits, PageRange
from docling.service_client._scheduler import _run_bounded
from docling.service_client.exceptions import (
    ArtifactDownloadError,
    ConversionError,
    ExtractionError,
    ResponseSchemaMismatchError,
    ResultExpiredError,
    ResultNotReadyError,
    ServiceError,
    ServiceUnavailableError,
    TaskExecutionError,
    TaskNotFoundError,
    TaskTimeoutError,
    UsageLimitExceededError,
)
from docling.service_client.job import ConversionJob, _JobHandlers
from docling.service_client.watchers import (
    PollingWatcher,
    StatusWatcher,
    WebSocketWatcher,
    _poll_sleep_duration,
    is_terminal_task_status,
)
from docling.utils.image_utils import open_image

if TYPE_CHECKING:
    from docling.service_client._async_client import AsyncDoclingServiceClient

SourceType: TypeAlias = Path | str | DocumentStream | HttpSourceRequest
StorageTarget: TypeAlias = (
    S3Target | AzureBlobTarget | GoogleCloudStorageTarget | GoogleDriveTarget
)
SubmitTarget: TypeAlias = InBodyTarget | ZipTarget | PresignedUrlTarget | StorageTarget
BatchSubmitTarget: TypeAlias = BatchTargetRequestInput
# extract() takes only sources that cannot expand into many documents.
SingleExtractSource: TypeAlias = SourceType | FileSourceRequest | AnyHttpSourceRequest
ExtractJobResult: TypeAlias = (
    ExtractDocumentResponse
    | PresignedUrlConvertResponse
    | PresignedUrlConvertDocumentResponse
)
logger = logging.getLogger(__name__)
_T = TypeVar("_T")


SUCCESS_CONVERSION_STATUSES: set[ConversionStatus] = {
    ConversionStatus.SUCCESS,
    ConversionStatus.PARTIAL_SUCCESS,
}
DEFAULT_MAX_CONCURRENCY = 8
MAX_CONCURRENCY_LIMIT = 512
SUBMIT_AND_RETRIEVE_MANY_MAX_IN_FLIGHT_WEBSOCKETS = 64
HTTP_RETRY_BACKOFF_BASE_SECONDS = 1.0
TRANSPORT_RETRYABLE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
DEFAULT_ARTIFACT_DOWNLOAD_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_ARTIFACT_DOWNLOAD_BYTES = 512 * 1024 * 1024
# Limits for the text of a request validation error from the server.
MAX_ERROR_DETAIL_ENTRIES = 10
MAX_ERROR_DETAIL_CHARS = 2000
MAX_ARTIFACT_DOWNLOAD_REDIRECTS = 5

_STORAGE_TARGET_TYPES = (
    S3Target,
    AzureBlobTarget,
    GoogleCloudStorageTarget,
    GoogleDriveTarget,
    GenericTargetRequest,
)


def _is_storage_target(target: object) -> bool:
    return isinstance(target, _STORAGE_TARGET_TYPES)


@dataclass(frozen=True, slots=True)
class _ArtifactRoute:
    """How to send one artifact GET: the proxy, the URLs to try, and their headers."""

    proxy: str | None
    urls: list[str]
    headers: dict[str, str]
    extensions: dict[str, Any]


_DEFAULT_HTTP_PORTS = {"http": 80, "https": 443}


def _artifact_origin(url: httpx.URL) -> tuple[str, str, int] | None:
    """Return the ``(scheme, host, port)`` origin of an http(s) URL, or None.

    The default port of the scheme is filled in, so ``http://h`` and
    ``http://h:80`` have the same origin. The same parser as the request is
    used, so the origin that is checked is the origin that is contacted.
    """
    scheme = url.scheme
    host = url.raw_host.decode("ascii").lower()
    if scheme not in _DEFAULT_HTTP_PORTS or not host:
        return None
    return (scheme, host, url.port or _DEFAULT_HTTP_PORTS[scheme])


def _parse_artifact_url_allowlist(
    origins: Iterable[str] | None,
) -> frozenset[tuple[str, str, int]]:
    """Parse the ``artifact_url_allowlist`` entries into origins.

    Raises:
        ValueError: If an entry is not an http(s) URL with a host.
    """
    parsed: set[tuple[str, str, int]] = set()
    for value in origins or ():
        try:
            origin = _artifact_origin(httpx.URL(value))
        except httpx.InvalidURL:
            origin = None
        if origin is None:
            raise ValueError(
                f"Invalid artifact_url_allowlist entry {value!r}: expected an "
                "http(s) origin such as 'http://minio.storage.svc.cluster.local:9000'."
            )
        parsed.add(origin)
    return frozenset(parsed)


def _artifact_route(
    url: str,
    *,
    check_public: bool,
    trusted_origins: frozenset[tuple[str, str, int]] = frozenset(),
) -> _ArtifactRoute:
    """Return how to send an artifact GET for ``url``.

    SSRF guard for artifact downloads: presigned URLs are followed by the client,
    so a compromised or misconfigured service could otherwise point them at the
    client's internal network. Every IPv4 and IPv6 address of the host must be
    public, and the request goes to the validated addresses, so another DNS
    lookup at connect time cannot select a different peer. The hostname is kept
    in the ``Host`` header and, for https, for SNI and certificate verification.

    URLs whose origin is in ``trusted_origins`` skip the public-address check.
    The caller checks each redirect hop separately, so a redirect from a
    trusted origin to another host is checked again.

    The proxy comes from the environment and is the only proxy the download
    uses, because the download clients do not read the environment. When a
    proxy is used, it resolves the host, so the request keeps the hostname.

    Raises:
        ArtifactDownloadError: If ``check_public`` is set, the origin of the URL
            is not in ``trusted_origins``, and the URL is not http(s) or any
            address of its host is not public.
    """
    proxy = select_proxy(url, get_environ_proxies(url))
    if not check_public:
        return _ArtifactRoute(proxy=proxy, urls=[url], headers={}, extensions={})
    refused = ArtifactDownloadError(
        f"Refusing to download artifact from a non-public URL: {url}. "
        "To trust this storage, add its origin to the artifact_url_allowlist "
        "of DoclingServiceClient."
    )
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise refused from exc
    origin = _artifact_origin(parsed)
    if origin is None:
        raise refused
    if origin in trusted_origins:
        return _ArtifactRoute(proxy=proxy, urls=[url], headers={}, extensions={})
    host = origin[1]
    try:
        addresses = resolve_public_addresses(host)
    except ValueError as exc:
        raise refused from exc
    if proxy:
        return _ArtifactRoute(proxy=proxy, urls=[url], headers={}, extensions={})
    return _ArtifactRoute(
        proxy=None,
        urls=[str(parsed.copy_with(host=str(address))) for address in addresses],
        headers={"Host": parsed.netloc.decode("ascii")},
        extensions={"sni_hostname": host} if parsed.scheme == "https" else {},
    )


@dataclass(frozen=True, slots=True)
class RawServiceResult:
    """Typed wrapper for non-JSON result payloads."""

    content: bytes
    content_type: str
    filename: str | None = None


@dataclass(slots=True)
class ConversionItem:
    source: SourceType
    options: ConvertDocumentsRequestOptions | None = None
    headers: dict[str, str] | None = None
    metadata: Any = None


@dataclass(slots=True)
class _ResolvedOptions:
    options: ConvertDocumentsRequestOptions
    limits: DocumentLimits


@dataclass(slots=True)
class _ConvertAllItemMetadata:
    source_index: int
    descriptor: _SourceDescriptor


@dataclass(slots=True)
class _SourceDescriptor:
    source_name: str
    input_format: InputFormat
    file_size: int | None


class StatusWatcherKind(str, Enum):
    WEBSOCKET = "websocket"
    POLLING = "polling"


class ChunkerKind(str, Enum):
    HYBRID = "hybrid"
    HIERARCHICAL = "hierarchical"


class _BaseDoclingServiceClient:
    """Shared configuration and stateless helpers for the docling-serve clients.

    Holds everything the sync and async clients compute identically: URL and
    option handling, request/response (de)serialization, retry-decision logic
    and error mapping. The I/O primitives (HTTP, websocket, task lifecycle) live
    on the concrete ``DoclingServiceClient`` / ``AsyncDoclingServiceClient``
    subclasses.
    """

    def __init__(
        self,
        url: str,
        api_key: str = "",
        options: ConvertDocumentsRequestOptions | None = None,
        status_watcher: StatusWatcherKind = StatusWatcherKind.WEBSOCKET,
        ws_fallback_to_poll: bool = True,
        poll_server_wait: float = 5.0,
        poll_client_interval: float | None = None,
        job_timeout: float = 300.0,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        http_retries: int = 3,
        http_connect_timeout: float = 10.0,
        http_read_timeout: float = 60.0,
        artifact_download_timeout: float = DEFAULT_ARTIFACT_DOWNLOAD_TIMEOUT_SECONDS,
        max_artifact_download_bytes: int = DEFAULT_MAX_ARTIFACT_DOWNLOAD_BYTES,
        artifact_url_allowlist: Iterable[str] | None = None,
        # Internal: skip the artifact SSRF guard for every host.
        _allow_private_artifact_urls: bool = False,
    ) -> None:
        self._base_url = self._normalize_base_url(url)
        self._api_key = api_key
        self._extension_to_format = self._build_extension_to_format_map()
        self._default_options = (
            options.model_copy(deep=True)
            if options is not None
            else ConvertDocumentsRequestOptions()
        )
        self._status_watcher_kind = status_watcher
        self._ws_fallback_to_poll = ws_fallback_to_poll
        self._poll_server_wait = poll_server_wait
        self._poll_client_interval = (
            poll_server_wait if poll_client_interval is None else poll_client_interval
        )
        self._job_timeout = job_timeout
        self._max_concurrency = self._validate_concurrency(
            max_concurrency, name="max_concurrency"
        )
        self._http_retries = http_retries
        self._http_connect_timeout = http_connect_timeout
        self._http_read_timeout = http_read_timeout
        self._artifact_download_timeout = artifact_download_timeout
        self._max_artifact_download_bytes = max_artifact_download_bytes
        # Kept as given, so that the sync client can configure its async client.
        self._artifact_url_allowlist_entries = tuple(artifact_url_allowlist or ())
        # Origins whose artifacts may be downloaded from private addresses.
        self._artifact_url_allowlist = _parse_artifact_url_allowlist(
            self._artifact_url_allowlist_entries
        )
        self._allow_private_artifact_urls = _allow_private_artifact_urls

    def _parse_result_model_response(
        self,
        response: httpx.Response,
        model_cls: type[_T],
    ) -> _T:
        try:
            return model_cls.model_validate_json(response.text)
        except (ValidationError, ValueError) as exc:
            raise ResponseSchemaMismatchError(
                "Response schema mismatch — client and server versions may differ.",
                status_code=response.status_code,
                detail=str(exc),
            ) from exc

    def _serialize_convert_options(
        self,
        options: ConvertDocumentsRequestOptions,
    ) -> dict[str, Any]:
        return options.model_dump(
            mode="json",
            exclude_unset=True,
            exclude_none=True,
        )

    @staticmethod
    def _form_encode_options(data: dict[str, Any]) -> dict[str, Any]:
        """Make option values safe for ``multipart/form-data`` submission.

        File uploads send each option as a form field, but multipart fields
        accept only primitives or lists of primitives. Nested values (e.g.
        ``ocr_custom_config``) are JSON-encoded so the service can rebuild
        them; primitives and primitive lists are passed through unchanged.
        """

        def _is_primitive(value: Any) -> bool:
            return value is None or isinstance(value, (str, int, float, bool))

        encoded: dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, dict) or (
                isinstance(value, list) and not all(_is_primitive(v) for v in value)
            ):
                encoded[key] = json.dumps(value)
            else:
                encoded[key] = value
        return encoded

    def _serialize_convert_request(
        self,
        request: ConvertDocumentsRequest | BatchConvertSourcesRequest,
    ) -> dict[str, Any]:
        payload = request.model_dump(mode="json", exclude_none=True)
        raw_payload = request.model_dump(mode="python", exclude_none=True)
        payload = self._restore_secret_values(raw_payload, payload)
        payload["options"] = self._serialize_convert_options(request.options)
        return payload

    def _serialize_extract_request(
        self, request: ExtractSourcesRequest
    ) -> dict[str, Any]:
        return self._restore_secret_values(
            request.model_dump(mode="python", exclude_none=True),
            request.model_dump(mode="json", exclude_none=True),
        )

    def _build_extract_request(
        self,
        source: SourceType
        | ExtractSourceRequestInput
        | Iterable[SourceType | ExtractSourceRequestInput],
        spec: ExtractionSpec,
        options: ExtractDocumentsOptions | None,
        target: ExtractTargetRequest | None,
        callbacks: list[CallbackSpec] | None,
    ) -> ExtractSourcesRequest:
        return ExtractSourcesRequest(
            extraction_spec=spec,
            sources=self._coerce_extract_sources(source),
            options=options if options is not None else ExtractDocumentsOptions(),
            # No target: try the presigned target first, as convert() does.
            target=PresignedUrlTarget() if target is None else target,
            callbacks=callbacks or [],
        )

    def _extract_submission_status(
        self, request: ExtractSourcesRequest, response: httpx.Response
    ) -> TaskStatusResponse:
        if response.status_code != 200:
            self._raise_for_generic_http_error(
                response, "Extraction task submission failed."
            )
        status = TaskStatusResponse.model_validate_json(response.text)
        # Source count only: connector items can carry credentials.
        logger.info(
            "Submitted extract task for sources=%d task_id=%s status=%s position=%s",
            len(request.sources),
            status.task_id,
            status.task_status,
            status.task_position,
        )
        return status

    def _preflight_extract_size(
        self, source: object, max_file_size: int | None, page_range: PageRange
    ) -> DocumentExtractionResult | None:
        """Return a SKIPPED result for a local file over ``max_file_size``.

        Runs before the whole-file base64 read, like ``_preflight_limits`` for
        convert. Only local paths and streams have a known size.
        """
        if max_file_size is None or not isinstance(source, (str, Path, DocumentStream)):
            return None
        descriptor = self._describe_source(source)
        if descriptor.file_size is None or descriptor.file_size <= max_file_size:
            return None
        return self._local_extraction_result(
            filename=descriptor.source_name,
            page_range=page_range,
            status=ConversionStatus.SKIPPED,
            errors=[
                ErrorItem(
                    component_type=DoclingComponentType.USER_INPUT,
                    module_name="docling.service_client",
                    error_message=(
                        f"Input size {descriptor.file_size} exceeds max_file_size "
                        f"limit {max_file_size} bytes."
                    ),
                    category=FailureCategory.POLICY,
                )
            ],
            items=[],
        )

    def _coerce_extract_sources(
        self,
        source: SourceType
        | ExtractSourceRequestInput
        | Iterable[SourceType | ExtractSourceRequestInput],
    ) -> list[ExtractSourceRequestInput]:
        # A Mapping is one source ({"kind": ...}), like in submit_batch().
        if isinstance(source, (str, Path, DocumentStream, BaseModel, Mapping)):
            singles: list[Any] = [source]
        elif isinstance(source, Iterable):
            singles = list(source)
        else:
            singles = [source]
        return [self._source_to_extract_item(item) for item in singles]

    def _source_to_extract_item(
        self, source: SourceType | ExtractSourceRequestInput
    ) -> ExtractSourceRequestInput:
        # Skip HttpSourceRequest: its ZIP error names the convert endpoint.
        if isinstance(source, str) and source.lower().startswith(
            ("http://", "https://")
        ):
            return AnyHttpSourceRequest(url=source, headers={})
        if isinstance(source, (str, Path, DocumentStream, HttpSourceRequest)):
            normalized = self._normalize_source(source)
            if isinstance(normalized, HttpSourceRequest):
                return AnyHttpSourceRequest(
                    url=str(normalized.url), headers=normalized.headers
                )
            # Whole file base64-encoded in memory: extract accepts JSON sources only.
            if isinstance(normalized, Path):
                data = normalized.read_bytes()
                filename = normalized.name
            else:  # DocumentStream
                normalized.stream.seek(0)
                data = normalized.stream.read()
                filename = normalized.name
            return FileSourceRequest(
                base64_string=base64.b64encode(data).decode("ascii"),
                filename=filename,
            )
        if isinstance(source, (BaseModel, Mapping)):
            # Prebuilt connector / file / http source item, or its dict form;
            # ExtractSourcesRequest validation coerces dicts by "kind".
            return source  # type: ignore[return-value]
        raise TypeError(f"Unsupported extraction source: {type(source)!r}")

    @staticmethod
    def _check_single_extract_source(source: object) -> None:
        if not isinstance(
            source, (str, Path, DocumentStream, FileSourceRequest, AnyHttpSourceRequest)
        ):
            raise TypeError(
                "extract() takes one file, URL, stream, FileSourceRequest or "
                f"AnyHttpSourceRequest, got {type(source).__name__}; use "
                "extract_all() for several sources or connector sources."
            )

    @staticmethod
    def _as_extract_response(response: ExtractJobResult) -> ExtractDocumentResponse:
        if not isinstance(response, ExtractDocumentResponse):
            raise ExtractionError(
                "In-body extraction result expected but the server returned a "
                "storage result; use submit_extract() for storage targets."
            )
        return response

    def _single_extraction_document(
        self, response: ExtractJobResult
    ) -> ExtractionDocumentResult:
        documents = self._as_extract_response(response).documents
        # Defensive: extract() only submits non-expandable sources.
        if len(documents) != 1:
            raise ExtractionError(
                f"extract() expected a single document but the source expanded to "
                f"{len(documents)}; use extract_all() for archive sources."
            )
        return documents[0]

    @staticmethod
    def _with_extract_page_range(
        options: ExtractDocumentsOptions | None, page_range: PageRange | None
    ) -> ExtractDocumentsOptions:
        options = options if options is not None else ExtractDocumentsOptions()
        if page_range is None:
            return options
        return options.model_copy(update={"page_range": page_range})

    def _local_extraction_result(
        self,
        filename: str,
        page_range: PageRange,
        status: ConversionStatus,
        errors: list[ErrorItem],
        items: list[ExtractionItem],
    ) -> DocumentExtractionResult:
        # Same shape as the local DocumentExtractor, like convert() rebuilds a
        # ConversionResult; the wire source_index/source_uri are dropped.
        return DocumentExtractionResult(
            input=self._build_input_document(
                source_name=filename,
                input_format=self._guess_input_format(filename),
                file_size=None,
                limits=DocumentLimits(page_range=page_range),
            ),
            status=status,
            errors=errors,
            items=items,
        )

    def _from_wire_extraction(
        self, document: ExtractionDocumentResult, page_range: PageRange
    ) -> DocumentExtractionResult:
        return self._local_extraction_result(
            filename=document.filename,
            page_range=page_range,
            status=document.status,
            errors=document.errors,
            items=document.items,
        )

    def _failed_extraction_result(
        self, source: object, exc: BaseException, page_range: PageRange
    ) -> DocumentExtractionResult:
        if isinstance(source, AnyHttpSourceRequest):
            uri = str(source.url)
        elif isinstance(source, FileSourceRequest):
            uri = source.filename
        elif isinstance(source, DocumentStream):
            uri = source.name
        elif isinstance(source, (str, Path)):
            uri = str(source)
        else:
            # Connector items can carry credentials; name the type only.
            uri = type(source).__name__
        return self._local_extraction_result(
            filename=PurePath(urlparse(uri).path).name or uri,
            page_range=page_range,
            status=ConversionStatus.FAILURE,
            errors=[
                ErrorItem(
                    component_type=DoclingComponentType.USER_INPUT,
                    module_name="docling.service_client",
                    error_message=str(exc),
                    category=FailureCategory.UNKNOWN,
                )
            ],
            items=[],
        )

    @staticmethod
    def _extraction_failure_message(document: DocumentExtractionResult) -> str:
        filename = document.input.file.name
        errors = [error.error_message for error in document.errors]
        for item in document.items:
            scope = (
                f"page {item.scope.page_no}"
                if isinstance(item.scope, PageScope)
                else "document"
            )
            errors.extend(f"{scope}: {error.error_message}" for error in item.errors)
        if errors:
            messages = "; ".join(errors)
            return (
                f"Extraction failed for {filename} with status "
                f"{document.status.value}. Errors: {messages}"
            )
        return f"Extraction failed for {filename} with status {document.status.value}."

    def _restore_secret_values(self, raw: Any, dumped: Any) -> Any:
        if isinstance(raw, (SecretStr, SecretBytes)):
            return raw.get_secret_value()
        if isinstance(raw, dict) and isinstance(dumped, dict):
            return {
                key: self._restore_secret_values(raw[key], dumped[key])
                for key in dumped
            }
        if isinstance(raw, list) and isinstance(dumped, list):
            return [
                self._restore_secret_values(raw_item, dumped_item)
                for raw_item, dumped_item in zip(raw, dumped)
            ]
        return dumped

    def _resolve_options(
        self,
        options: ConvertDocumentsRequestOptions | None,
        max_num_pages: int | None,
        max_file_size: int | None,
        page_range: PageRange | None,
    ) -> _ResolvedOptions:
        merged = self._default_options.model_copy(deep=True)
        if options is not None and options.model_fields_set:
            # Only override fields explicitly set by the caller, preserving client defaults
            # for everything else. Using model_fields_set (vs exclude_none) means callers
            # can explicitly set a field to None to clear a client default.
            explicit = {
                field: getattr(options, field) for field in options.model_fields_set
            }
            merged = merged.model_copy(update=explicit, deep=True)

        effective_range = merged.page_range if page_range is None else page_range
        if max_num_pages is not None:
            effective_range = (
                effective_range[0],
                min(effective_range[1], max_num_pages),
            )
        if effective_range != merged.page_range:
            merged = merged.model_copy(update={"page_range": effective_range})

        limits = DocumentLimits(
            max_num_pages=sys.maxsize if max_num_pages is None else max_num_pages,
            max_file_size=sys.maxsize if max_file_size is None else max_file_size,
            page_range=effective_range,
        )
        return _ResolvedOptions(options=merged, limits=limits)

    def _options_for_output_formats(
        self,
        options: ConvertDocumentsRequestOptions,
        output_formats: list[OutputFormat] | None,
        target: SubmitTarget | GenericTargetRequest,
    ) -> ConvertDocumentsRequestOptions:
        effective = options
        if output_formats is not None:
            effective = options.model_copy(
                update={"to_formats": list(output_formats)},
                deep=True,
            )
        # InBody results are always rebuilt into a ConversionResult, which needs
        # the JSON document payload.
        if isinstance(target, InBodyTarget):
            effective = self._with_json_output_format(effective)
        return effective

    @staticmethod
    def _with_json_output_format(
        options: ConvertDocumentsRequestOptions,
    ) -> ConvertDocumentsRequestOptions:
        """Ensure JSON is requested so a DoclingDocument can be reconstructed.

        Required whenever the client rebuilds a ConversionResult from the task
        output: InBody responses and materialized presigned artifacts both need
        the JSON document.
        """
        if OutputFormat.JSON in options.to_formats:
            return options
        return options.model_copy(
            update={"to_formats": [*options.to_formats, OutputFormat.JSON]},
            deep=True,
        )

    def _build_conversion_result(
        self,
        payload: ConvertDocumentResponse,
        descriptor: _SourceDescriptor,
        limits: DocumentLimits,
    ) -> ConversionResult:
        source_name = payload.document.filename or descriptor.source_name
        input_doc = self._build_input_document(
            source_name=source_name,
            input_format=descriptor.input_format,
            file_size=descriptor.file_size,
            limits=limits,
        )
        document = payload.document.json_content
        if document is None:
            document = DoclingDocument(name=Path(source_name).stem)

        return ConversionResult(
            input=input_doc,
            assembled=AssembledUnit(),
            status=payload.status,
            errors=payload.errors,
            timings=payload.timings,
            confidence=ConfidenceReport.model_validate(
                {}
                if payload.confidence is None
                else payload.confidence.model_dump(mode="json")
            ),
            document=document,
        )

    def _build_input_document(
        self,
        source_name: str,
        input_format: InputFormat,
        file_size: int | None,
        limits: DocumentLimits,
    ) -> InputDocument:
        # Build a lightweight InputDocument for compatibility results without
        # invoking expensive parsing backends.
        input_doc = InputDocument(
            path_or_stream=BytesIO(b"x"),
            format=input_format,
            backend=NoOpBackend,
            filename=source_name,
            limits=limits,
        )
        input_doc.file = PurePath(source_name)
        input_doc.document_hash = source_name
        input_doc.filesize = file_size
        input_doc.page_count = 0
        return input_doc

    # ------------------------------------------------------------------
    # Presigned artifact materialization (high-level convert/convert_all)
    # ------------------------------------------------------------------

    def _decode_raw_result(self, response: httpx.Response) -> RawServiceResult:
        content_type = response.headers.get("content-type", "application/octet-stream")
        filename = self._filename_from_headers(response.headers)
        return RawServiceResult(
            content=response.content,
            content_type=content_type,
            filename=filename,
        )

    def _filename_from_headers(self, headers: httpx.Headers) -> str | None:
        disposition = headers.get("content-disposition")
        if disposition is None:
            return None
        match = re.search(r'filename="?(?P<name>[^";]+)"?', disposition)
        if match is None:
            return None
        return match.group("name")

    def _describe_source(self, source: SourceType) -> _SourceDescriptor:
        source = self._normalize_source(source)
        if isinstance(source, Path):
            return _SourceDescriptor(
                source_name=source.name,
                input_format=self._guess_input_format(source.name),
                file_size=source.stat().st_size,
            )
        if isinstance(source, DocumentStream):
            return _SourceDescriptor(
                source_name=source.name,
                input_format=self._guess_input_format(source.name),
                file_size=len(source.stream.getbuffer()),
            )

        parsed = urlparse(str(source.url))
        filename = Path(parsed.path).name if parsed.path else "document"
        return _SourceDescriptor(
            source_name=filename,
            input_format=self._guess_input_format(filename),
            file_size=None,
        )

    def _source_name(self, source: SourceType) -> str:
        return self._describe_source(source).source_name

    def _guess_input_format(self, name: str) -> InputFormat:
        lowered = name.lower()
        extension = next(
            (
                suffix
                for suffix in ("tar.gz", "xml.gz", "wiki.gz", "wikitext.gz")
                if lowered.endswith(f".{suffix}")
            ),
            Path(name).suffix[1:].lower(),
        )
        if extension in self._extension_to_format:
            return self._extension_to_format[extension]
        return InputFormat.PDF

    def _normalize_source(
        self, source: SourceType
    ) -> Path | HttpSourceRequest | DocumentStream:
        if isinstance(source, (Path, HttpSourceRequest, DocumentStream)):
            return source
        if "://" not in source:
            return TypeAdapter(Path).validate_python(source)
        scheme = source.split("://", 1)[0].lower()
        if scheme not in ("http", "https"):
            raise ValueError(
                f"Unsupported URL scheme: '{scheme}'. Only http:// and https:// are supported."
            )
        # Let URL validation errors (e.g. ZIP archives) surface as-is.
        return HttpSourceRequest(url=source, headers={})

    @staticmethod
    def _validate_concurrency(value: int, *, name: str) -> int:
        if value < 1 or value > MAX_CONCURRENCY_LIMIT:
            raise ValueError(
                f"{name} must be between 1 and {MAX_CONCURRENCY_LIMIT}, got {value}."
            )
        return value

    def _effective_concurrency(self, override: int | None) -> int:
        if override is None:
            return self._max_concurrency
        return self._validate_concurrency(override, name="max_concurrency")

    @staticmethod
    def _normalize_exception(exc: BaseException) -> Exception:
        if isinstance(exc, Exception):
            return exc
        return RuntimeError(str(exc))

    def _submit_and_retrieve_many_uses_websocket_wait(
        self,
        max_in_flight: int,
    ) -> bool:
        return (
            self._status_watcher_kind == StatusWatcherKind.WEBSOCKET
            and max_in_flight <= SUBMIT_AND_RETRIEVE_MANY_MAX_IN_FLIGHT_WEBSOCKETS
        )

    def _check_retry(
        self,
        response: httpx.Response,
        attempt: int,
        max_retries: int,
    ) -> tuple[httpx.Response | None, float]:
        """Return (response, 0.0) to yield, (None, delay) to retry after delay, or raise."""
        if response.status_code in {500, 502}:
            return self._retry_with_exponential_backoff(
                response=response,
                attempt=attempt,
                max_retries=max_retries,
                error_message=(
                    f"Service returned HTTP {response.status_code} after retries."
                ),
            )
        if response.status_code in {429, 503}:
            return self._retry_with_retry_after_header(
                response=response,
                attempt=attempt,
                max_retries=max_retries,
            )
        return response, 0.0

    def _retry_with_exponential_backoff(
        self,
        response: httpx.Response,
        attempt: int,
        max_retries: int,
        error_message: str,
    ) -> tuple[httpx.Response | None, float]:
        if attempt < max_retries:
            return None, self._exponential_backoff_delay(attempt)
        raise ServiceUnavailableError(
            error_message,
            status_code=response.status_code,
            detail=self._http_error_detail(response),
        )

    def _retry_with_retry_after_header(
        self,
        response: httpx.Response,
        attempt: int,
        max_retries: int,
    ) -> tuple[httpx.Response | None, float]:
        retry_after_delay = self._retry_after_delay_seconds(response)
        if retry_after_delay is None:
            return response, 0.0
        if attempt < max_retries:
            return None, retry_after_delay
        raise ServiceUnavailableError(
            f"Service returned HTTP {response.status_code} after retries.",
            status_code=response.status_code,
            detail=self._http_error_detail(response),
        )

    def _exponential_backoff_delay(self, attempt: int) -> float:
        return HTTP_RETRY_BACKOFF_BASE_SECONDS * (2**attempt)

    def _transport_retry_delay(
        self,
        *,
        method: str,
        exc: httpx.HTTPError,
        attempt: int,
        max_retries: int,
    ) -> float | None:
        method_name = method.upper()
        if (
            not isinstance(exc, httpx.TransportError)
            or method_name not in TRANSPORT_RETRYABLE_HTTP_METHODS
        ):
            return None
        if attempt < max_retries:
            return self._exponential_backoff_delay(attempt)
        raise ServiceUnavailableError(
            "Service transport request failed after retries.",
            detail=str(exc),
        ) from exc

    @staticmethod
    def _rewind_upload_files(files: Any) -> None:
        """Reset seekable streams in ``files`` so retried uploads send the full payload."""
        if files is None:
            return
        if isinstance(files, Mapping):
            entries: Iterable[Any] = files.values()
        elif isinstance(files, Sequence) and not isinstance(
            files, (str, bytes, bytearray)
        ):
            entries = (
                item[1] for item in files if isinstance(item, tuple) and len(item) >= 2
            )
        else:
            return
        for entry in entries:
            stream = entry[1] if isinstance(entry, tuple) and len(entry) >= 2 else entry
            seek = getattr(stream, "seek", None)
            if not callable(seek):
                continue
            seekable = getattr(stream, "seekable", None)
            if callable(seekable) and not seekable():
                continue
            seek(0)

    def _retry_after_delay_seconds(self, response: httpx.Response) -> float | None:
        retry_after_header = response.headers.get("Retry-After")
        if retry_after_header is None:
            return None

        try:
            return max(0.0, float(retry_after_header))
        except ValueError:
            pass

        try:
            retry_at = parsedate_to_datetime(retry_after_header)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None

        # parsedate_to_datetime returns a naive datetime for HTTP-dates carrying
        # an unknown timezone (e.g. "-0000"); assume UTC so the subtraction below
        # does not mix naive and aware datetimes.
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)

        now = datetime.now(tz=timezone.utc)
        return max(0.0, (retry_at - now).total_seconds())

    def _raise_for_result_404(
        self,
        task_id: str,
        response: httpx.Response,
        last_status: TaskStatusResponse | None,
    ) -> None:
        detail = self._http_error_detail(response)
        if detail == "Task not found.":
            raise TaskNotFoundError(f"Task {task_id} was not found.")
        if detail is not None and detail.startswith("Task result not found"):
            if last_status is not None and is_terminal_task_status(last_status):
                if last_status.task_status == "failure":
                    message = last_status.error_message or f"Task {task_id} failed."
                    raise TaskExecutionError(message, failure=last_status.failure)
                raise ResultExpiredError(f"Result for task {task_id} has expired.")
            raise ResultNotReadyError(f"Result for task {task_id} is not ready.")
        raise ServiceError(
            "Unexpected result lookup error.",
            status_code=response.status_code,
            detail=detail,
        )

    def _raise_if_task_failure_result(self, response: httpx.Response) -> None:
        content_type = response.headers.get("content-type", "")
        if "json" not in content_type.lower():
            return

        try:
            payload = response.json()
        except ValueError:
            return

        if not isinstance(payload, dict) or payload.get("kind") != "TaskFailureResult":
            return

        task_failure = TaskFailureResult.model_validate(payload)
        raise TaskExecutionError(
            task_failure.failure.message,
            failure=task_failure.failure,
        )

    def _raise_for_generic_http_error(
        self,
        response: httpx.Response,
        message: str,
    ) -> None:
        if response.status_code == 402:
            usage_limit = self._parse_usage_limit_exceeded_response(response)
            raise UsageLimitExceededError(
                message,
                status_code=response.status_code,
                detail=None if usage_limit is None else usage_limit.message,
                current_usage=(
                    None if usage_limit is None else usage_limit.details.currentUsage
                ),
                limit=None if usage_limit is None else usage_limit.details.limit,
            )

        detail = self._http_error_detail(response)
        if 400 <= response.status_code < 500:
            raise ServiceError(message, status_code=response.status_code, detail=detail)
        raise ServiceUnavailableError(
            message,
            status_code=response.status_code,
            detail=detail,
        )

    def _parse_usage_limit_exceeded_response(
        self,
        response: httpx.Response,
    ) -> UsageLimitExceededResponse | None:
        try:
            return UsageLimitExceededResponse.model_validate_json(response.text)
        except (ValidationError, ValueError):
            return None

    def _http_error_detail(self, response: httpx.Response) -> str | None:
        try:
            body = response.json()
        except ValueError:
            return None
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list):
            return self._validation_error_detail(detail)
        return None

    @staticmethod
    def _validation_error_detail(entries: list[Any]) -> str | None:
        """Render the list form of a request validation error as text.

        FastAPI sends ``[{"loc": ["body", "target", "kind"], "msg": "..."}]``.
        The response is not trusted: the number of entries and the length of
        the text are limited.
        """
        lines: list[str] = []
        for entry in entries[:MAX_ERROR_DETAIL_ENTRIES]:
            if not isinstance(entry, dict):
                continue
            message = entry.get("msg")
            if not isinstance(message, str):
                continue
            location = entry.get("loc")
            path = (
                ".".join(str(part) for part in location if isinstance(part, str | int))
                if isinstance(location, list)
                else ""
            )
            lines.append(f"{path}: {message}" if path else message)
        if not lines:
            return None
        omitted = len(entries) - MAX_ERROR_DETAIL_ENTRIES
        if omitted > 0:
            lines.append(f"({omitted} more errors)")
        return "; ".join(lines)[:MAX_ERROR_DETAIL_CHARS]

    def _should_fallback_from_presigned_target(self, exc: ServiceError) -> bool:
        if exc.status_code not in {400, 422} or exc.detail is None:
            return False

        detail = exc.detail.lower()
        if "artifact storage to be configured" in detail:
            return True
        # A request validation error names the field (``body.target.kind``),
        # not the rejected value.
        names_target = (
            "presigned_url" in detail
            or "presigned url" in detail
            or "target.kind" in detail
        )
        if not names_target:
            return False
        return any(
            phrase in detail
            for phrase in (
                "is not allowed",
                "input should be",
                "unexpected value",
                "validation error",
                "literal_error",
                "enum",
            )
        )

    @staticmethod
    def _inbody_fallback_error(
        presigned_exc: ServiceError, fallback_exc: ServiceError
    ) -> ServiceError | None:
        """Combine both rejections when the server refuses the InBody fallback too.

        The presigned rejection is usually the actionable cause (for example,
        artifact storage is not enabled), so the fallback error must not hide it.
        """
        if fallback_exc.status_code not in {400, 422}:
            return None
        prefix = f"{fallback_exc.detail} " if fallback_exc.detail else ""
        return ServiceError(
            fallback_exc.message,
            status_code=fallback_exc.status_code,
            detail=(
                f"{prefix}The client tried the InBody target because "
                f"the server rejected the presigned_url target: {presigned_exc.detail}"
            ),
        )

    def _url(self, path: str) -> str:
        if path.startswith("/"):
            return f"{self._base_url}{path}"
        return f"{self._base_url}/{path}"

    def _build_ws_status_url(self, task_id: str) -> str:
        parsed = urlparse(self._base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_url = f"{ws_scheme}://{parsed.netloc}{parsed.path}/v1/status/ws/{task_id}"
        if not self._api_key:
            return ws_url
        return f"{ws_url}?{urlencode({'api_key': self._api_key})}"

    def _normalize_base_url(self, url: str) -> str:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Client URL must be an absolute http(s) base URL.")
        if parsed.query or parsed.fragment:
            raise ValueError(
                "Client URL must not include query or fragment components."
            )
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            raise ValueError(
                "Client URL must be the service base URL, not include /v1."
            )
        return f"{parsed.scheme}://{parsed.netloc}{path}"

    def _build_extension_to_format_map(self) -> dict[str, InputFormat]:
        extension_to_format: dict[str, InputFormat] = {}
        for input_format, extensions in FormatToExtensions.items():
            for extension in extensions:
                extension_to_format.setdefault(extension.lower(), input_format)
        return extension_to_format

    def _download_artifact_bytes(self, uri: str) -> bytes:
        """Download an external presigned artifact safely (sync).

        Uses a dedicated client so the service ``X-Api-Key`` header is never sent
        to the (external) artifact storage endpoint, validates every hop against
        the SSRF guard, and enforces a streamed size cap. Redirects are followed
        manually so each target can be re-validated.
        """
        try:
            url = uri
            for _ in range(MAX_ARTIFACT_DOWNLOAD_REDIRECTS + 1):
                with self._open_artifact(url) as response:
                    if response.is_redirect:
                        url = self._next_redirect_url(url, response)
                        continue
                    if response.status_code != 200:
                        raise ArtifactDownloadError(
                            "Artifact download failed with HTTP "
                            f"{response.status_code}."
                        )
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in response.iter_bytes():
                        total += len(chunk)
                        self._check_artifact_size(total)
                        chunks.append(chunk)
                    return b"".join(chunks)
            raise ArtifactDownloadError(
                "Too many redirects while downloading artifact."
            )
        except httpx.HTTPError as exc:
            raise ArtifactDownloadError(f"Artifact download failed: {exc}") from exc

    async def _download_artifact_bytes_async(self, uri: str) -> bytes:
        try:
            url = uri
            for _ in range(MAX_ARTIFACT_DOWNLOAD_REDIRECTS + 1):
                async with self._open_artifact_async(url) as response:
                    if response.is_redirect:
                        url = self._next_redirect_url(url, response)
                        continue
                    if response.status_code != 200:
                        raise ArtifactDownloadError(
                            "Artifact download failed with HTTP "
                            f"{response.status_code}."
                        )
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        self._check_artifact_size(total)
                        chunks.append(chunk)
                    return b"".join(chunks)
            raise ArtifactDownloadError(
                "Too many redirects while downloading artifact."
            )
        except httpx.HTTPError as exc:
            raise ArtifactDownloadError(f"Artifact download failed: {exc}") from exc

    def _artifact_client_options(self, route: _ArtifactRoute) -> dict[str, Any]:
        # ``trust_env=False`` stops httpx from choosing its own proxy, so the
        # proxy in ``route`` is the only one used. The CA settings from the
        # environment (``SSL_CERT_FILE``, ``SSL_CERT_DIR``) still apply.
        return {
            "timeout": httpx.Timeout(self._artifact_download_timeout),
            "follow_redirects": False,
            "trust_env": False,
            "verify": httpx.create_ssl_context(),
            "proxy": route.proxy,
        }

    @contextlib.contextmanager
    def _open_artifact(self, url: str) -> Iterator[httpx.Response]:
        """Open a streamed GET for one hop, trying each validated address in turn.

        Each hop uses a dedicated client, so the service ``X-Api-Key`` header is
        never sent to the artifact storage, and the proxy matches the hop's URL.
        """
        route = _artifact_route(
            url,
            check_public=not self._allow_private_artifact_urls,
            trusted_origins=self._artifact_url_allowlist,
        )
        with httpx.Client(**self._artifact_client_options(route)) as client:
            *fallbacks, last = [
                client.build_request(
                    "GET", u, headers=route.headers, extensions=route.extensions
                )
                for u in route.urls
            ]
            for request in fallbacks:
                with contextlib.suppress(httpx.ConnectError, httpx.ConnectTimeout):
                    response = client.send(request, stream=True)
                    break
            else:
                response = client.send(last, stream=True)
            try:
                yield response
            finally:
                response.close()

    @contextlib.asynccontextmanager
    async def _open_artifact_async(self, url: str) -> AsyncIterator[httpx.Response]:
        route = _artifact_route(
            url,
            check_public=not self._allow_private_artifact_urls,
            trusted_origins=self._artifact_url_allowlist,
        )
        async with httpx.AsyncClient(**self._artifact_client_options(route)) as client:
            *fallbacks, last = [
                client.build_request(
                    "GET", u, headers=route.headers, extensions=route.extensions
                )
                for u in route.urls
            ]
            for request in fallbacks:
                with contextlib.suppress(httpx.ConnectError, httpx.ConnectTimeout):
                    response = await client.send(request, stream=True)
                    break
            else:
                response = await client.send(last, stream=True)
            try:
                yield response
            finally:
                await response.aclose()

    @staticmethod
    def _next_redirect_url(current_url: str, response: httpx.Response) -> str:
        location = response.headers.get("location")
        if not location:
            raise ArtifactDownloadError(
                "Artifact download redirect is missing a Location header."
            )
        return str(httpx.URL(current_url).join(location))

    def _check_artifact_size(self, total: int) -> None:
        if total > self._max_artifact_download_bytes:
            raise ArtifactDownloadError(
                "Artifact exceeds max_artifact_download_bytes "
                f"({self._max_artifact_download_bytes} bytes)."
            )

    @staticmethod
    def _extraction_artifact(item: DocumentArtifactItem) -> ArtifactRef | None:
        return next(
            (
                artifact
                for artifact in item.artifacts
                if artifact.artifact_type == "extraction"
            ),
            None,
        )

    @staticmethod
    def _extraction_document_from_item(
        item: DocumentArtifactItem, error_message: str | None = None
    ) -> ExtractionDocumentResult:
        """Build the result of a document that has no readable result file.

        Without ``error_message`` the status and the errors of the server are
        kept. With it, the document is a FAILURE: the server has a result, but
        the client cannot get it.
        """
        errors = list(item.errors)
        status = item.status
        if error_message is not None:
            status = ConversionStatus.FAILURE
            errors.append(
                ErrorItem(
                    component_type=DoclingComponentType.USER_INPUT,
                    module_name="docling.service_client",
                    error_message=error_message,
                    category=FailureCategory.UNKNOWN,
                )
            )
        return ExtractionDocumentResult(
            source_index=item.source_index,
            source_uri=item.source_uri,
            filename=item.filename,
            status=status,
            errors=errors,
            items=[],
        )

    def _extraction_document_without_file(
        self, item: DocumentArtifactItem
    ) -> ExtractionDocumentResult:
        # The server writes a result file also for a failed extraction. No file
        # for a successful document is thus an incomplete result.
        if item.status in SUCCESS_CONVERSION_STATUSES:
            return self._extraction_document_from_item(
                item, "Presigned result item has no 'extraction' artifact."
            )
        return self._extraction_document_from_item(item)

    def _extraction_document_from_file(
        self, item: DocumentArtifactItem, content: bytes
    ) -> ExtractionDocumentResult:
        try:
            return ExtractionDocumentResult.model_validate_json(content)
        except ValidationError as exc:
            return self._extraction_document_from_item(
                item,
                "The extraction result file is not a valid extraction result "
                f"({exc.error_count()} validation errors).",
            )

    @staticmethod
    def _extract_response_from_presigned(
        response: PresignedUrlConvertResponse,
        documents: list[ExtractionDocumentResult],
    ) -> ExtractDocumentResponse:
        return ExtractDocumentResponse(
            documents=documents,
            processing_time=response.processing_time,
            num_converted=response.num_converted,
            num_succeeded=response.num_succeeded,
            num_partially_succeeded=response.num_partially_succeeded,
            num_failed=response.num_failed,
        )

    def _materialize_presigned_extraction(
        self, response: PresignedUrlConvertResponse
    ) -> ExtractDocumentResponse:
        """Download the result files and rebuild the in-body response.

        A file that cannot be downloaded or parsed gives a FAILURE document, so
        that the other documents of the task stay available.
        """
        documents: list[ExtractionDocumentResult] = []
        for item in response.documents:
            artifact = self._extraction_artifact(item)
            if artifact is None:
                documents.append(self._extraction_document_without_file(item))
                continue
            try:
                content = self._download_artifact_bytes(str(artifact.uri))
            except ArtifactDownloadError as exc:
                documents.append(self._extraction_document_from_item(item, str(exc)))
                continue
            documents.append(self._extraction_document_from_file(item, content))
        return self._extract_response_from_presigned(response, documents)

    async def _materialize_presigned_extraction_async(
        self, response: PresignedUrlConvertResponse
    ) -> ExtractDocumentResponse:
        documents: list[ExtractionDocumentResult] = []
        for item in response.documents:
            artifact = self._extraction_artifact(item)
            if artifact is None:
                documents.append(self._extraction_document_without_file(item))
                continue
            try:
                content = await self._download_artifact_bytes_async(str(artifact.uri))
            except ArtifactDownloadError as exc:
                documents.append(self._extraction_document_from_item(item, str(exc)))
                continue
            documents.append(self._extraction_document_from_file(item, content))
        return self._extract_response_from_presigned(response, documents)


class DoclingServiceClient(_BaseDoclingServiceClient):
    """Client for docling-serve compatibility and task APIs."""

    def __init__(
        self,
        url: str,
        api_key: str = "",
        options: ConvertDocumentsRequestOptions | None = None,
        status_watcher: StatusWatcherKind = StatusWatcherKind.WEBSOCKET,
        ws_fallback_to_poll: bool = True,
        poll_server_wait: float = 5.0,
        poll_client_interval: float | None = None,
        job_timeout: float = 300.0,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        http_retries: int = 3,
        http_connect_timeout: float = 10.0,
        http_read_timeout: float = 60.0,
        artifact_download_timeout: float = DEFAULT_ARTIFACT_DOWNLOAD_TIMEOUT_SECONDS,
        max_artifact_download_bytes: int = DEFAULT_MAX_ARTIFACT_DOWNLOAD_BYTES,
        artifact_url_allowlist: Iterable[str] | None = None,
        # Internal: skip the artifact SSRF guard for every host.
        _allow_private_artifact_urls: bool = False,
    ) -> None:
        super().__init__(
            url=url,
            api_key=api_key,
            options=options,
            status_watcher=status_watcher,
            ws_fallback_to_poll=ws_fallback_to_poll,
            poll_server_wait=poll_server_wait,
            poll_client_interval=poll_client_interval,
            job_timeout=job_timeout,
            max_concurrency=max_concurrency,
            http_retries=http_retries,
            http_connect_timeout=http_connect_timeout,
            http_read_timeout=http_read_timeout,
            artifact_download_timeout=artifact_download_timeout,
            max_artifact_download_bytes=max_artifact_download_bytes,
            artifact_url_allowlist=artifact_url_allowlist,
            _allow_private_artifact_urls=_allow_private_artifact_urls,
        )

        timeout = httpx.Timeout(
            connect=http_connect_timeout,
            read=http_read_timeout,
            write=http_read_timeout,
            pool=http_read_timeout,
        )
        headers: dict[str, str] = {
            # Tell the server the newest DoclingDocument version this client's
            # installed docling-core can read; the server down-projects if needed.
            "Accept-Docling-Document-Version": CURRENT_VERSION,
            # The same for the extraction result schema of this client.
            ACCEPT_EXTRACTION_VERSION_HEADER: EXTRACTION_RESULT_VERSION,
        }
        if api_key:
            headers["X-Api-Key"] = api_key
        self._http_client = httpx.Client(timeout=timeout, headers=headers)

        ws_headers = {"X-Api-Key": api_key} if api_key else {}
        self._polling_watcher = PollingWatcher(
            poll_status=self._poll_task_status,
            poll_server_wait=self._poll_server_wait,
            poll_client_interval=self._poll_client_interval,
            default_timeout=self._job_timeout,
        )
        self._ws_watcher = WebSocketWatcher(
            ws_url_for_task=self._build_ws_status_url,
            poll_fallback=self._polling_watcher,
            fallback_to_poll=self._ws_fallback_to_poll,
            connect_timeout=self._http_connect_timeout,
            default_timeout=self._job_timeout,
            additional_headers=ws_headers,
        )

    def __enter__(self) -> DoclingServiceClient:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Release HTTP resources owned by this client."""
        self._http_client.close()

    def convert(
        self,
        source: SourceType,
        headers: dict[str, str] | None = None,
        max_num_pages: int | None = None,
        max_file_size: int | None = None,
        page_range: PageRange | None = None,
        options: ConvertDocumentsRequestOptions | None = None,
        raises_on_error: bool = True,
    ) -> ConversionResult:
        resolved = self._resolve_options(
            options=options,
            max_num_pages=max_num_pages,
            max_file_size=max_file_size,
            page_range=page_range,
        )
        result = self._convert_single(
            source=source,
            headers=headers,
            resolved=resolved,
        )
        if raises_on_error and result.status not in SUCCESS_CONVERSION_STATUSES:
            raise ConversionError(self._failure_message(result))
        return result

    def convert_all(
        self,
        source: Iterable[SourceType] | None = None,
        headers: dict[str, str] | None = None,
        max_num_pages: int | None = None,
        max_file_size: int | None = None,
        page_range: PageRange | None = None,
        options: ConvertDocumentsRequestOptions | None = None,
        max_concurrency: int | None = None,
        *,
        sources: Iterable[SourceType] | None = None,
    ) -> Iterator[ConversionResult]:
        if source is not None and sources is not None:
            raise TypeError("convert_all() got both 'source' and deprecated 'sources'")
        if source is None:
            if sources is None:
                raise TypeError("convert_all() missing 1 required argument: 'source'")
            warnings.warn(
                "'sources' is deprecated; use 'source' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            source = sources

        resolved = self._resolve_options(
            options=options,
            max_num_pages=max_num_pages,
            max_file_size=max_file_size,
            page_range=page_range,
        )
        effective_cap = self._effective_concurrency(max_concurrency)
        # Reconstructing each result needs the JSON document whether the server
        # serves presigned artifacts or falls back to InBody.
        submit_options = self._with_json_output_format(resolved.options)
        return self._iterate_convert_all_sync(
            sources=source,
            headers=headers,
            resolved=resolved,
            submit_options=submit_options,
            in_flight=effective_cap,
        )

    def submit_and_retrieve_each(
        self,
        items: Iterable[ConversionItem],
        max_in_flight: int = DEFAULT_MAX_CONCURRENCY,
        ordered: bool = False,
        *,
        target: SubmitTarget | None = None,
    ) -> Iterator[
        tuple[
            ConversionItem,
            (
                ConvertDocumentResponse
                | PresignedUrlConvertDocumentResponse
                | PresignedUrlConvertResponse
                | Exception
            ),
        ]
    ]:
        """Yield one outcome per submitted item.

        `target=None` uses the same auto-target behavior as `submit()`: the client
        first tries `PresignedUrlTarget()` and falls back to `InBodyTarget()` when the
        server rejects presigned output because artifact storage is not configured.
        """
        return self._run_submit_and_retrieve_many_async(
            item_list=items,
            max_in_flight=self._validate_concurrency(
                max_in_flight, name="max_in_flight"
            ),
            ordered=ordered,
            target=target,
        )

    def submit_and_retrieve_many(
        self,
        items: Iterable[ConversionItem],
        max_in_flight: int = DEFAULT_MAX_CONCURRENCY,
        ordered: bool = False,
        *,
        target: SubmitTarget | None = None,
    ) -> Iterator[
        tuple[
            ConversionItem,
            (
                ConvertDocumentResponse
                | PresignedUrlConvertDocumentResponse
                | PresignedUrlConvertResponse
                | Exception
            ),
        ]
    ]:
        warnings.warn(
            "submit_and_retrieve_many() is deprecated; use submit_and_retrieve_each().",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.submit_and_retrieve_each(
            items=items,
            max_in_flight=max_in_flight,
            ordered=ordered,
            target=target,
        )

    def chunk(
        self,
        source: SourceType,
        chunker: ChunkerKind,
        options: ConvertDocumentsRequestOptions | None = None,
    ) -> ChunkDocumentResponse:
        job = self.submit_chunk(source=source, chunker=chunker, options=options)
        return job.result(timeout=self._job_timeout)

    def submit(
        self,
        source: SourceType,
        options: ConvertDocumentsRequestOptions | None = None,
        output_formats: list[OutputFormat] | None = None,
        headers: dict[str, str] | None = None,
        *,
        target: SubmitTarget | None = None,
    ) -> (
        ConversionJob[ConversionResult]
        | ConversionJob[RawServiceResult]
        | ConversionJob[PresignedUrlConvertDocumentResponse]
        | ConversionJob[PresignedUrlConvertResponse]
    ):
        descriptor = self._describe_source(source)
        resolved = self._resolve_options(
            options=options,
            max_num_pages=None,
            max_file_size=None,
            page_range=None,
        )
        resolved_target = PresignedUrlTarget() if target is None else target
        submit_options = self._options_for_output_formats(
            resolved.options,
            output_formats=output_formats,
            target=resolved_target,
        )
        if target is None:
            return self._submit_conversion_job_with_auto_target(
                descriptor=descriptor,
                source=source,
                options=submit_options,
                limits=resolved.limits,
                request_headers=headers,
            )
        return self._submit_conversion_job(
            source=source,
            options=submit_options,
            limits=resolved.limits,
            target=target,
            request_headers=headers,
        )

    def submit_batch(
        self,
        sources: Sequence[BatchSourceRequestInput],
        target: BatchTargetRequestInput | None = None,
        output_formats: list[OutputFormat] | None = None,
        options: ConvertDocumentsRequestOptions | None = None,
        headers: dict[str, str] | None = None,
        *,
        targets: list[BatchTargetRequestInput] | None = None,
    ) -> (
        ConversionJob[PresignedUrlConvertDocumentResponse]
        | ConversionJob[PresignedUrlConvertResponse]
    ):
        if target is None and targets is None:
            raise ValueError("submit_batch() requires either 'target' or 'targets'.")
        if target is not None and targets is not None:
            raise ValueError(
                "submit_batch() received both 'target' and 'targets'; supply only one."
            )
        payload: dict[str, Any] = {"sources": sources}
        if targets is not None:
            payload["targets"] = targets
        else:
            payload["target"] = target
        request = BatchConvertSourcesRequest.model_validate(payload)
        resolved = self._resolve_options(
            options=options,
            max_num_pages=None,
            max_file_size=None,
            page_range=None,
        )
        # Use the first effective target for output-format hint.
        first_target = (request.targets or [request.target])[0]
        submit_options = self._options_for_output_formats(
            resolved.options,
            output_formats=output_formats,
            target=first_target,
        )
        return self._submit_batch_conversion_job(
            sources=request.sources,
            options=submit_options,
            target=request.target,
            targets=request.targets,
            request_headers=headers,
        )

    def extract(
        self,
        source: SingleExtractSource,
        spec: ExtractionSpec,
        options: ExtractDocumentsOptions | None = None,
        headers: dict[str, str] | None = None,
        page_range: PageRange | None = None,
        max_file_size: int | None = None,
        raises_on_error: bool = True,
    ) -> DocumentExtractionResult:
        """Extract structured data from a single source.

        The client selects the result target, as ``convert`` does: it tries
        ``PresignedUrlTarget`` first and downloads the result file, and it uses
        ``InBodyTarget`` when the server rejects the presigned target.

        ``spec`` is the contract (``json_schema`` and/or ``native_template``),
        as in ``DocumentExtractor.extract``; ``options`` is operational (model preset,
        decode mode, channel, page range). ``page_range`` overrides
        ``options.page_range``. A local file over ``max_file_size`` bytes is
        ``SKIPPED`` without being read or submitted. Returns the local
        ``DocumentExtractionResult``. Iterables and connector sources raise
        ``TypeError`` before submission — use ``extract_all`` for those.
        """
        self._check_single_extract_source(source)
        options = self._with_extract_page_range(options, page_range)
        document = self._preflight_extract_size(
            source, max_file_size, options.page_range
        )
        if document is None:
            job = self._submit_extract_job(
                source=source,
                spec=spec,
                options=options,
                target=None,
                headers=headers,
                callbacks=None,
                materialize_presigned=True,
            )
            response = job.result(timeout=self._job_timeout)
            document = self._from_wire_extraction(
                self._single_extraction_document(response), options.page_range
            )
        if raises_on_error and document.status not in SUCCESS_CONVERSION_STATUSES:
            raise ExtractionError(self._extraction_failure_message(document))
        return document

    def extract_all(
        self,
        source: Iterable[SourceType | ExtractSourceRequestInput],
        spec: ExtractionSpec,
        options: ExtractDocumentsOptions | None = None,
        headers: dict[str, str] | None = None,
        page_range: PageRange | None = None,
        max_file_size: int | None = None,
        max_concurrency: int | None = None,
    ) -> Iterator[DocumentExtractionResult]:
        """Extract from many sources, one job per source.

        The client selects the result target for each job, as ``extract`` does.

        Runs at most ``max_concurrency`` jobs at a time and yields each job's
        documents as the job completes (completion order, not input order), as
        ``convert_all`` does. A connector source yields all of its documents. A
        source whose job fails yields one ``FAILURE`` result instead of ending
        the iteration; a local file over ``max_file_size`` yields ``SKIPPED``.
        """
        self._ensure_sync_bridge_allowed()
        max_in_flight = self._effective_concurrency(max_concurrency)

        async def run() -> AsyncGenerator[DocumentExtractionResult, None]:
            # Fan out on the native async client, like convert_all().
            async with self._build_async_service_client() as async_client:
                async for document in async_client.extract_all(
                    source=source,
                    spec=spec,
                    options=options,
                    headers=headers,
                    page_range=page_range,
                    max_file_size=max_file_size,
                    max_concurrency=max_in_flight,
                ):
                    yield document

        return self._iterate_async_generator_sync(run())

    def submit_extract(
        self,
        source: SourceType
        | ExtractSourceRequestInput
        | Iterable[SourceType | ExtractSourceRequestInput],
        spec: ExtractionSpec,
        options: ExtractDocumentsOptions | None = None,
        target: ExtractTargetRequest | None = None,
        headers: dict[str, str] | None = None,
        callbacks: list[CallbackSpec] | None = None,
    ) -> ConversionJob[ExtractJobResult]:
        """Submit source extraction as a job.

        Mirrors ``submit``/``submit_batch``: friendly unpacked arguments rather
        than a prebuilt request. ``source`` accepts one item or an iterable of
        files, URLs, streams, or prebuilt connector source items. ``spec`` is
        the extraction contract. ``target`` is the output destination:
        ``InBodyTarget`` yields ``ExtractDocumentResponse``,
        ``PresignedUrlTarget`` yields ``PresignedUrlConvertResponse`` and
        storage targets yield ``PresignedUrlConvertDocumentResponse``.

        ``target=None`` uses the same auto-target behavior as ``submit()``: the
        client first tries ``PresignedUrlTarget()`` and falls back to
        ``InBodyTarget()`` when the server rejects the presigned target. The
        result type then depends on the target that the server accepted.
        """
        return self._submit_extract_job(
            source=source,
            spec=spec,
            options=options,
            target=target,
            headers=headers,
            callbacks=callbacks,
            materialize_presigned=False,
        )

    def _submit_extract_job(
        self,
        source: SourceType
        | ExtractSourceRequestInput
        | Iterable[SourceType | ExtractSourceRequestInput],
        spec: ExtractionSpec,
        options: ExtractDocumentsOptions | None,
        target: ExtractTargetRequest | None,
        headers: dict[str, str] | None,
        callbacks: list[CallbackSpec] | None,
        materialize_presigned: bool,
    ) -> ConversionJob[ExtractJobResult]:
        # Local files are read and encoded one time, also when the client falls back.
        request = self._build_extract_request(source, spec, options, target, callbacks)
        try:
            return self._post_extract_request(request, headers, materialize_presigned)
        except ServiceError as exc:
            if target is not None or not self._should_fallback_from_presigned_target(
                exc
            ):
                raise
            presigned_exc = exc
        try:
            return self._post_extract_request(
                request.model_copy(update={"target": InBodyTarget()}),
                headers,
                materialize_presigned,
            )
        except ServiceError as fallback_exc:
            combined = self._inbody_fallback_error(presigned_exc, fallback_exc)
            if combined is None:
                raise
            raise combined from fallback_exc

    def _post_extract_request(
        self,
        request: ExtractSourcesRequest,
        headers: dict[str, str] | None,
        materialize_presigned: bool,
    ) -> ConversionJob[ExtractJobResult]:
        response = self._request_with_retry(
            method="POST",
            path="/v1/extract/source/async",
            json=self._serialize_extract_request(request),
            headers=headers,
        )
        initial_status = self._extract_submission_status(request, response)
        return ConversionJob(
            task_id=initial_status.task_id,
            submitted_at=datetime.now(tz=timezone.utc),
            handlers=_JobHandlers(
                poll=self._poll_task_status,
                watch=self._watch_task_updates,
                wait=self._wait_for_terminal_status,
                fetch_result=self._make_extract_fetch_result_handler(
                    request.target, materialize_presigned
                ),
            ),
            initial_status=initial_status,
        )

    def submit_chunk(
        self,
        source: SourceType,
        chunker: ChunkerKind,
        options: ConvertDocumentsRequestOptions | None = None,
    ) -> ConversionJob[ChunkDocumentResponse]:
        resolved = self._resolve_options(
            options=options,
            max_num_pages=None,
            max_file_size=None,
            page_range=None,
        )
        initial_status = self._submit_chunk_task(
            source=source,
            chunker=chunker,
            options=resolved.options,
        )
        handlers = _JobHandlers[ChunkDocumentResponse](
            poll=self._poll_task_status,
            watch=self._watch_task_updates,
            wait=self._wait_for_terminal_status,
            fetch_result=lambda task_id, last_status: self._fetch_chunk_result(
                task_id=task_id,
                last_status=last_status,
            ),
        )
        return ConversionJob(
            task_id=initial_status.task_id,
            submitted_at=datetime.now(tz=timezone.utc),
            handlers=handlers,
            initial_status=initial_status,
        )

    def health(self) -> HealthCheckResponse:
        response = self._request_with_retry("GET", "/health", retries=0)
        if response.status_code != 200:
            self._raise_for_generic_http_error(response, "Health check request failed.")
        return HealthCheckResponse.model_validate_json(response.text)

    def version(self) -> dict[str, Any]:
        response = self._request_with_retry("GET", "/version", retries=0)
        if response.status_code != 200:
            self._raise_for_generic_http_error(response, "Version request failed.")
        return response.json()

    def _convert_single(
        self,
        source: SourceType,
        headers: dict[str, str] | None,
        resolved: _ResolvedOptions,
    ) -> ConversionResult:
        descriptor = self._describe_source(source)
        preflight = self._preflight_limits(
            descriptor=descriptor, limits=resolved.limits
        )
        if preflight is not None:
            return preflight

        # Reconstructing the result needs the JSON document whether the server
        # serves presigned artifacts or falls back to InBody.
        submit_options = self._with_json_output_format(resolved.options)
        job = self._submit_conversion_job_with_auto_target(
            descriptor=descriptor,
            source=source,
            options=submit_options,
            limits=resolved.limits,
            request_headers=headers,
            materialize_presigned=True,
        )
        result = job.result(timeout=self._job_timeout)
        if not isinstance(result, ConversionResult):
            raise TypeError("Conversion submission returned an unexpected result type.")
        return result

    def _submit_conversion_job(
        self,
        source: SourceType,
        options: ConvertDocumentsRequestOptions,
        limits: DocumentLimits,
        target: SubmitTarget,
        descriptor: _SourceDescriptor | None = None,
        request_headers: dict[str, str] | None = None,
        materialize_presigned: bool = False,
    ) -> (
        ConversionJob[ConversionResult]
        | ConversionJob[RawServiceResult]
        | ConversionJob[PresignedUrlConvertDocumentResponse]
        | ConversionJob[PresignedUrlConvertResponse]
    ):
        descriptor = descriptor or self._describe_source(source)
        initial_status = self._submit_convert_task(
            source=source,
            options=options,
            target=target,
            request_headers=request_headers,
        )
        fetch_result = self._make_convert_fetch_result_handler(
            descriptor=descriptor,
            limits=limits,
            target=target,
            materialize_presigned=materialize_presigned,
        )
        handlers = _JobHandlers[Any](
            poll=self._poll_task_status,
            watch=self._watch_task_updates,
            wait=self._wait_for_terminal_status,
            fetch_result=fetch_result,
        )
        return ConversionJob(
            task_id=initial_status.task_id,
            submitted_at=datetime.now(tz=timezone.utc),
            handlers=handlers,
            initial_status=initial_status,
        )

    def _submit_convert_task(
        self,
        source: SourceType,
        options: ConvertDocumentsRequestOptions,
        target: SubmitTarget,
        request_headers: dict[str, str] | None = None,
    ) -> TaskStatusResponse:
        source = self._normalize_source(source)
        source_name = self._source_name(source)
        logger.info("Submitting convert task for source=%s", source_name)
        if isinstance(source, HttpSourceRequest):
            request = ConvertDocumentsRequest(
                options=options,
                sources=[source],
                target=target,
            )
            response = self._request_with_retry(
                method="POST",
                path="/v1/convert/source/async",
                json=self._serialize_convert_request(request),
                headers=request_headers,
            )
        else:
            data = self._serialize_convert_options(options)
            data["target_type"] = target.kind
            with self._open_upload_files(source) as files:
                response = self._request_with_retry(
                    method="POST",
                    path="/v1/convert/file/async",
                    data=self._form_encode_options(data),
                    files=files,
                    headers=request_headers,
                )

        if response.status_code != 200:
            self._raise_for_generic_http_error(response, "Task submission failed.")
        status = TaskStatusResponse.model_validate_json(response.text)
        logger.info(
            "Submitted convert task for source=%s task_id=%s status=%s position=%s",
            source_name,
            status.task_id,
            status.task_status,
            status.task_position,
        )
        return status

    def _submit_chunk_task(
        self,
        source: SourceType,
        chunker: ChunkerKind,
        options: ConvertDocumentsRequestOptions,
    ) -> TaskStatusResponse:
        source = self._normalize_source(source)
        if isinstance(source, HttpSourceRequest):
            chunking_options: HybridChunkerOptions | HierarchicalChunkerOptions
            if chunker == ChunkerKind.HYBRID:
                chunking_options = HybridChunkerOptions()
            else:
                chunking_options = HierarchicalChunkerOptions()

            payload = {
                "convert_options": self._serialize_convert_options(options),
                "chunking_options": chunking_options.model_dump(
                    mode="json", exclude_none=True
                ),
                "sources": [source.model_dump(mode="json")],
                "include_converted_doc": False,
                "target": InBodyTarget().model_dump(mode="json"),
                "callbacks": [],
            }
            response = self._request_with_retry(
                method="POST",
                path=f"/v1/chunk/{chunker.value}/source/async",
                json=payload,
            )
        else:
            data: dict[str, Any] = {
                f"convert_{key}": value
                for key, value in self._serialize_convert_options(options).items()
            }
            chunk_model: HybridChunkerOptions | HierarchicalChunkerOptions
            if chunker == ChunkerKind.HYBRID:
                chunk_model = HybridChunkerOptions()
            else:
                chunk_model = HierarchicalChunkerOptions()
            chunk_payload = chunk_model.model_dump(mode="json", exclude_none=True)
            chunk_payload.pop("chunker", None)
            data.update(
                {f"chunking_{key}": value for key, value in chunk_payload.items()}
            )
            data["include_converted_doc"] = False
            data["target_type"] = "inbody"
            with self._open_upload_files(source) as files:
                response = self._request_with_retry(
                    method="POST",
                    path=f"/v1/chunk/{chunker.value}/file/async",
                    data=self._form_encode_options(data),
                    files=files,
                )

        if response.status_code != 200:
            self._raise_for_generic_http_error(
                response, "Chunk task submission failed."
            )
        return TaskStatusResponse.model_validate_json(response.text)

    def _poll_task_status(self, task_id: str, wait: float) -> TaskStatusResponse:
        response = self._request_with_retry(
            method="GET",
            path=f"/v1/status/poll/{task_id}",
            params={"wait": wait},
        )
        if response.status_code == 404:
            raise TaskNotFoundError(f"Task {task_id} was not found.")
        if response.status_code != 200:
            self._raise_for_generic_http_error(
                response, f"Polling task {task_id} failed."
            )
        return TaskStatusResponse.model_validate_json(response.text)

    def _watch_task_updates(
        self,
        task_id: str,
        timeout: float | None,
    ) -> Iterator[TaskStatusResponse]:
        watcher = self._status_watcher()
        return watcher.iter_updates(task_id=task_id, timeout=timeout)

    def _wait_for_terminal_status(
        self,
        task_id: str,
        timeout: float | None,
    ) -> TaskStatusResponse:
        watcher = self._status_watcher()
        return watcher.wait_for_terminal(task_id=task_id, timeout=timeout)

    def _status_watcher(self) -> StatusWatcher:
        if self._status_watcher_kind == "polling":
            return self._polling_watcher
        return self._ws_watcher

    def _submit_conversion_job_with_auto_target(
        self,
        descriptor: _SourceDescriptor,
        source: SourceType,
        options: ConvertDocumentsRequestOptions,
        limits: DocumentLimits,
        request_headers: dict[str, str] | None = None,
        materialize_presigned: bool = False,
    ) -> ConversionJob[ConversionResult] | ConversionJob[PresignedUrlConvertResponse]:
        try:
            return self._submit_conversion_job(
                source=source,
                options=options,
                limits=limits,
                target=PresignedUrlTarget(),
                descriptor=descriptor,
                request_headers=request_headers,
                materialize_presigned=materialize_presigned,
            )
        except ServiceError as exc:
            if not self._should_fallback_from_presigned_target(exc):
                raise
            presigned_exc = exc
        try:
            return self._submit_conversion_job(
                source=source,
                options=self._options_for_output_formats(
                    options,
                    output_formats=None,
                    target=InBodyTarget(),
                ),
                limits=limits,
                target=InBodyTarget(),
                descriptor=descriptor,
                request_headers=request_headers,
                materialize_presigned=materialize_presigned,
            )
        except ServiceError as fallback_exc:
            combined = self._inbody_fallback_error(presigned_exc, fallback_exc)
            if combined is None:
                raise
            raise combined from fallback_exc

    def _make_convert_fetch_result_handler(
        self,
        descriptor: _SourceDescriptor,
        limits: DocumentLimits,
        target: SubmitTarget,
        materialize_presigned: bool = False,
    ) -> Any:
        if isinstance(target, ZipTarget):
            return lambda task_id, last_status: self._fetch_raw_result(
                task_id=task_id,
                last_status=last_status,
            )
        if isinstance(target, PresignedUrlTarget):
            if materialize_presigned:
                # High-level convert(): download the presigned artifacts and
                # rebuild a ConversionResult instead of returning the raw URLs.
                return lambda task_id, last_status: self._materialize_presigned_result(
                    response=self._fetch_presigned_result(
                        task_id=task_id,
                        last_status=last_status,
                    ),
                    descriptor=descriptor,
                    limits=limits,
                )
            return lambda task_id, last_status: self._fetch_presigned_result(
                task_id=task_id,
                last_status=last_status,
            )
        if _is_storage_target(target):
            return lambda task_id, last_status: self._fetch_presigned_document_result(
                task_id=task_id,
                last_status=last_status,
            )
        return lambda task_id, last_status: self._build_conversion_result(
            payload=self._fetch_convert_result_payload(
                task_id=task_id,
                last_status=last_status,
            ),
            descriptor=descriptor,
            limits=limits,
        )

    def _make_extract_fetch_result_handler(
        self, target: ExtractTargetRequest, materialize_presigned: bool = False
    ) -> Any:
        if isinstance(target, PresignedUrlTarget):
            if materialize_presigned:
                # High-level extract(): download the result files and return
                # the in-body form instead of the raw URLs.
                return lambda task_id, last_status: (
                    self._materialize_presigned_extraction(
                        self._fetch_presigned_result(
                            task_id=task_id, last_status=last_status
                        )
                    )
                )
            return self._fetch_presigned_result
        if _is_storage_target(target):
            return self._fetch_presigned_document_result
        return self._fetch_extract_result

    def _submit_batch_conversion_job(
        self,
        sources: Sequence[BatchSourceRequestInput],
        options: ConvertDocumentsRequestOptions,
        target: BatchSubmitTarget | None,
        targets: list[BatchTargetRequest] | None = None,
        request_headers: dict[str, str] | None = None,
    ) -> (
        ConversionJob[PresignedUrlConvertDocumentResponse]
        | ConversionJob[PresignedUrlConvertResponse]
    ):
        initial_status = self._submit_batch_task(
            sources=sources,
            options=options,
            target=target,
            targets=targets,
            request_headers=request_headers,
        )
        all_targets = (
            targets if targets is not None else ([target] if target is not None else [])
        )
        if any(_is_storage_target(t) for t in all_targets):

            def fetch_result(
                task_id: str,
                last_status: TaskStatusResponse | None,
            ) -> PresignedUrlConvertDocumentResponse:
                return self._fetch_presigned_document_result(
                    task_id=task_id,
                    last_status=last_status,
                )
        else:

            def fetch_result(
                task_id: str,
                last_status: TaskStatusResponse | None,
            ) -> PresignedUrlConvertResponse:
                return self._fetch_presigned_result(
                    task_id=task_id,
                    last_status=last_status,
                )

        handlers = _JobHandlers[Any](
            poll=self._poll_task_status,
            watch=self._watch_task_updates,
            wait=self._wait_for_terminal_status,
            fetch_result=fetch_result,
        )
        return ConversionJob(
            task_id=initial_status.task_id,
            submitted_at=datetime.now(tz=timezone.utc),
            handlers=handlers,
            initial_status=initial_status,
        )

    def _submit_batch_task(
        self,
        sources: Sequence[BatchSourceRequestInput],
        options: ConvertDocumentsRequestOptions,
        target: BatchSubmitTarget | None,
        targets: list[BatchTargetRequest] | None = None,
        request_headers: dict[str, str] | None = None,
    ) -> TaskStatusResponse:
        payload: dict[str, Any] = {"options": options, "sources": sources}
        if targets is not None:
            payload["targets"] = targets
        else:
            payload["target"] = target
        request = BatchConvertSourcesRequest.model_validate(payload)
        response = self._request_with_retry(
            method="POST",
            path="/v1/convert/source/batch",
            json=self._serialize_convert_request(request),
            headers=request_headers,
        )
        if response.status_code != 200:
            self._raise_for_generic_http_error(
                response, "Batch task submission failed."
            )
        return TaskStatusResponse.model_validate_json(response.text)

    def _fetch_result_response(
        self,
        task_id: str,
        last_status: TaskStatusResponse | None,
        *,
        error_message: str,
    ) -> httpx.Response:
        response = self._request_with_retry(
            method="GET",
            path=f"/v1/result/{task_id}",
        )
        if response.status_code == 404:
            self._raise_for_result_404(
                task_id=task_id, response=response, last_status=last_status
            )
        if response.status_code != 200:
            self._raise_for_generic_http_error(response, error_message)
        self._raise_if_task_failure_result(response)
        return response

    def _fetch_convert_result_payload(
        self,
        task_id: str,
        last_status: TaskStatusResponse | None,
    ) -> ConvertDocumentResponse:
        response = self._fetch_result_response(
            task_id=task_id,
            last_status=last_status,
            error_message=f"Fetching result for task {task_id} failed.",
        )
        return self._parse_result_model_response(response, ConvertDocumentResponse)

    def _fetch_extract_result(
        self,
        task_id: str,
        last_status: TaskStatusResponse | None,
    ) -> ExtractDocumentResponse:
        response = self._fetch_result_response(
            task_id=task_id,
            last_status=last_status,
            error_message=f"Fetching extraction result for task {task_id} failed.",
        )
        return self._parse_result_model_response(response, ExtractDocumentResponse)

    def _fetch_raw_result(
        self,
        task_id: str,
        last_status: TaskStatusResponse | None,
    ) -> RawServiceResult:
        response = self._fetch_result_response(
            task_id=task_id,
            last_status=last_status,
            error_message=f"Fetching result for task {task_id} failed.",
        )
        return self._decode_raw_result(response)

    def _fetch_presigned_result(
        self,
        task_id: str,
        last_status: TaskStatusResponse | None,
    ) -> PresignedUrlConvertResponse:
        response = self._fetch_result_response(
            task_id=task_id,
            last_status=last_status,
            error_message=f"Fetching result for task {task_id} failed.",
        )
        return self._parse_result_model_response(response, PresignedUrlConvertResponse)

    def _fetch_presigned_document_result(
        self,
        task_id: str,
        last_status: TaskStatusResponse | None,
    ) -> PresignedUrlConvertDocumentResponse:
        response = self._fetch_result_response(
            task_id=task_id,
            last_status=last_status,
            error_message=f"Fetching result for task {task_id} failed.",
        )
        return self._parse_result_model_response(
            response, PresignedUrlConvertDocumentResponse
        )

    def _fetch_chunk_result(
        self,
        task_id: str,
        last_status: TaskStatusResponse | None,
    ) -> ChunkDocumentResponse:
        response = self._fetch_result_response(
            task_id=task_id,
            last_status=last_status,
            error_message=f"Fetching chunk result for task {task_id} failed.",
        )
        return self._parse_result_model_response(response, ChunkDocumentResponse)

    def _preflight_limits(
        self,
        descriptor: _SourceDescriptor,
        limits: DocumentLimits,
    ) -> ConversionResult | None:
        if limits.max_file_size >= sys.maxsize:
            return None

        size = descriptor.file_size
        if size is None or size <= limits.max_file_size:
            return None

        message = f"Input size {size} exceeds max_file_size limit {limits.max_file_size} bytes."
        return self._build_failed_conversion_result(
            descriptor=descriptor,
            limits=limits,
            error_message=message,
            status=ConversionStatus.SKIPPED,
            category=FailureCategory.POLICY,
        )

    def _build_failed_conversion_result(
        self,
        descriptor: _SourceDescriptor,
        limits: DocumentLimits,
        error_message: str,
        status: ConversionStatus,
        category: FailureCategory = FailureCategory.UNKNOWN,
    ) -> ConversionResult:
        input_doc = self._build_input_document(
            source_name=descriptor.source_name,
            input_format=descriptor.input_format,
            file_size=descriptor.file_size,
            limits=limits,
        )
        error = ErrorItem(
            component_type=DoclingComponentType.USER_INPUT,
            module_name="docling.service_client",
            error_message=error_message,
            category=category,
        )
        return ConversionResult(
            input=input_doc,
            assembled=AssembledUnit(),
            status=status,
            errors=[error],
            document=DoclingDocument(name=Path(descriptor.source_name).stem),
        )

    def _materialize_presigned_result(
        self,
        response: PresignedUrlConvertResponse,
        descriptor: _SourceDescriptor,
        limits: DocumentLimits,
    ) -> ConversionResult:
        """Download and rebuild a ConversionResult from a presigned response.

        Failures to download or reconstruct degrade gracefully into a FAILURE
        ConversionResult so convert_all() can keep processing other documents.
        """
        # convert()/convert_all() submit one source per task, so the relevant
        # per-document item is the single (first) entry when present.
        if not response.documents:
            return self._build_failed_conversion_result(
                descriptor=descriptor,
                limits=limits,
                error_message="Presigned result contained no documents.",
                status=ConversionStatus.FAILURE,
            )
        item = response.documents[0]
        failed_result = self._failed_item_result(item, descriptor, limits)
        if failed_result is not None:
            return failed_result
        try:
            artifact_type, artifact = self._select_artifact(item)
            content = self._download_artifact_bytes(str(artifact.uri))
            document = self._document_from_artifact(artifact_type, content)
        except Exception as exc:  # degrade gracefully into a FAILURE result
            return self._build_failed_conversion_result(
                descriptor=descriptor,
                limits=limits,
                error_message=self._materialization_error_message(exc),
                status=ConversionStatus.FAILURE,
            )
        return self._build_conversion_result_from_artifact_item(
            item=item, document=document, descriptor=descriptor, limits=limits
        )

    async def _materialize_presigned_result_async(
        self,
        response: PresignedUrlConvertResponse,
        descriptor: _SourceDescriptor,
        limits: DocumentLimits,
    ) -> ConversionResult:
        if not response.documents:
            return self._build_failed_conversion_result(
                descriptor=descriptor,
                limits=limits,
                error_message="Presigned result contained no documents.",
                status=ConversionStatus.FAILURE,
            )
        item = response.documents[0]
        failed_result = self._failed_item_result(item, descriptor, limits)
        if failed_result is not None:
            return failed_result
        try:
            artifact_type, artifact = self._select_artifact(item)
            content = await self._download_artifact_bytes_async(str(artifact.uri))
            # ZIP extraction + image decoding is CPU/IO heavy; keep it off the loop.
            document = await asyncio.to_thread(
                self._document_from_artifact, artifact_type, content
            )
        except Exception as exc:  # degrade gracefully into a FAILURE result
            return self._build_failed_conversion_result(
                descriptor=descriptor,
                limits=limits,
                error_message=self._materialization_error_message(exc),
                status=ConversionStatus.FAILURE,
            )
        return self._build_conversion_result_from_artifact_item(
            item=item, document=document, descriptor=descriptor, limits=limits
        )

    @staticmethod
    def _materialization_error_message(exc: Exception) -> str:
        if isinstance(exc, ArtifactDownloadError):
            return str(exc)
        return f"Failed to reconstruct document from presigned artifacts: {exc}"

    def _failed_item_result(
        self,
        item: DocumentArtifactItem,
        descriptor: _SourceDescriptor,
        limits: DocumentLimits,
    ) -> ConversionResult | None:
        # A server-side FAILURE produces no document artifact to download, so
        # preserve the server's real status/errors instead of masking them with
        # a generic "no artifact" message from the materialization path.
        if item.status != ConversionStatus.FAILURE:
            return None
        source_name = item.filename or descriptor.source_name
        return self._build_conversion_result_from_artifact_item(
            item=item,
            document=DoclingDocument(name=Path(source_name).stem),
            descriptor=descriptor,
            limits=limits,
        )

    @staticmethod
    def _select_artifact(item: DocumentArtifactItem) -> tuple[str, ArtifactRef]:
        """Prefer the self-contained resource bundle, else the JSON artifact."""
        artifacts_by_type = {
            artifact.artifact_type: artifact for artifact in item.artifacts
        }
        for artifact_type in ("resource_bundle", "json"):
            artifact = artifacts_by_type.get(artifact_type)
            if artifact is not None:
                return artifact_type, artifact
        raise ArtifactDownloadError(
            "Presigned result item exposes neither a 'json' nor a "
            "'resource_bundle' artifact to reconstruct the document from."
        )

    def _document_from_artifact(
        self, artifact_type: str, content: bytes
    ) -> DoclingDocument:
        if artifact_type == "resource_bundle":
            return self._reconstruct_document_from_bundle(content)
        # EMBEDDED / PLACEHOLDER JSON is self-contained (inline data: URIs or no
        # images), so no artifact resolution is required.
        return DoclingDocument.model_validate_json(content)

    def _reconstruct_document_from_bundle(self, bundle_bytes: bytes) -> DoclingDocument:
        with tempfile.TemporaryDirectory(prefix="docling-bundle-") as tmp_dir:
            base_dir = Path(tmp_dir)
            try:
                with zipfile.ZipFile(BytesIO(bundle_bytes)) as bundle_zip:
                    self._safe_extract_zip(bundle_zip, base_dir)
            except zipfile.BadZipFile as exc:
                raise ArtifactDownloadError(
                    f"Downloaded resource bundle is not a valid ZIP: {exc}"
                ) from exc
            json_path = self._find_bundle_json(base_dir)
            document = DoclingDocument.load_from_json(json_path)
            # Embed while the extracted artifacts are still on disk, then let the
            # temp dir be removed: the returned document is fully in-memory.
            self._embed_referenced_images(document, base_dir)
            return document

    @staticmethod
    def _safe_extract_zip(bundle_zip: zipfile.ZipFile, base_dir: Path) -> None:
        # Guard against zip-slip even though bundles originate from our service.
        base_resolved = base_dir.resolve()
        for member in bundle_zip.namelist():
            target = (base_dir / member).resolve()
            if target != base_resolved and base_resolved not in target.parents:
                raise ArtifactDownloadError(
                    f"Resource bundle contains an unsafe path: {member!r}"
                )
        bundle_zip.extractall(base_dir)

    @staticmethod
    def _find_bundle_json(base_dir: Path) -> Path:
        # The server writes the document files at the bundle root and the
        # referenced images under artifacts/, so the document JSON is the
        # top-level *.json file.
        candidates = sorted(base_dir.glob("*.json"))
        if not candidates:
            raise ArtifactDownloadError(
                "Resource bundle does not contain a top-level JSON document."
            )
        return candidates[0]

    def _embed_referenced_images(
        self, document: DoclingDocument, base_dir: Path
    ) -> None:
        """Inline images referenced as relative files under ``base_dir``.

        This mirrors docling-core's ``DoclingDocument._with_embedded_pictures()``
        but is reimplemented here because that helper only embeds picture images
        and resolves relative ``Path`` URIs against the process working directory.
        Bundle artifacts are extracted into a temporary directory, so both
        picture and page image references must be resolved against ``base_dir``
        explicitly before being inlined.
        """

        base_resolved = base_dir.resolve()

        def embed(image_ref: ImageRef) -> ImageRef:
            uri = image_ref.uri
            if not isinstance(uri, Path) or uri.is_absolute():
                return image_ref
            resolved = (base_dir / uri).resolve()
            # Containment guard: the document JSON is server-supplied, so a
            # relative URI like ``../../secret.png`` must not escape the extract
            # dir and read arbitrary local image files. The zip-slip guard only
            # validates ZIP members, not the URIs the JSON references.
            if resolved != base_resolved and base_resolved not in resolved.parents:
                raise ArtifactDownloadError(
                    f"Resource bundle references an image outside the bundle: {uri}"
                )
            with open_image(resolved) as pil_image:
                pil_image.load()
                return ImageRef.from_pil(pil_image.copy(), dpi=image_ref.dpi)

        for item, _level in document.iterate_items(with_groups=False):
            if isinstance(item, PictureItem) and item.image is not None:
                item.image = embed(item.image)
        for page in document.pages.values():
            if page.image is not None:
                page.image = embed(page.image)

    def _build_conversion_result_from_artifact_item(
        self,
        item: DocumentArtifactItem,
        document: DoclingDocument,
        descriptor: _SourceDescriptor,
        limits: DocumentLimits,
    ) -> ConversionResult:
        source_name = item.filename or descriptor.source_name
        input_doc = self._build_input_document(
            source_name=source_name,
            input_format=descriptor.input_format,
            file_size=descriptor.file_size,
            limits=limits,
        )
        return ConversionResult(
            input=input_doc,
            assembled=AssembledUnit(),
            status=item.status,
            errors=item.errors,
            timings=item.timings,
            confidence=ConfidenceReport.model_validate(
                {}
                if item.confidence is None
                else item.confidence.model_dump(mode="json")
            ),
            document=document,
        )

    @contextlib.contextmanager
    def _open_upload_files(
        self,
        source: Path | DocumentStream,
    ) -> Iterator[dict[str, tuple[str, IO[bytes], str]]]:
        """Yield multipart files for a sync upload and close any handle opened for a Path."""
        if isinstance(source, Path):
            filename = source.name
            mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
            with source.open("rb") as content:
                yield {"files": (filename, content, mime)}
            return

        filename = source.name
        source.stream.seek(0)
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        yield {"files": (filename, source.stream, mime)}

    def _iterate_convert_all_sync(
        self,
        sources: Iterable[SourceType],
        headers: dict[str, str] | None,
        resolved: _ResolvedOptions,
        submit_options: ConvertDocumentsRequestOptions,
        in_flight: int,
    ) -> Iterator[ConversionResult]:
        self._ensure_sync_bridge_allowed()
        return self._iterate_async_generator_sync(
            self._convert_all_async(
                sources=sources,
                headers=headers,
                resolved=resolved,
                submit_options=submit_options,
                in_flight=in_flight,
            )
        )

    def _run_submit_and_retrieve_many_async(
        self,
        item_list: Iterable[ConversionItem],
        max_in_flight: int,
        ordered: bool,
        target: SubmitTarget | None = None,
    ) -> Iterator[
        tuple[
            ConversionItem,
            (
                ConvertDocumentResponse
                | PresignedUrlConvertDocumentResponse
                | PresignedUrlConvertResponse
                | Exception
            ),
        ]
    ]:
        self._ensure_sync_bridge_allowed()
        return self._iterate_submit_and_retrieve_many_sync(
            item_list=item_list,
            max_in_flight=max_in_flight,
            ordered=ordered,
            target=target,
        )

    def _iterate_submit_and_retrieve_many_sync(
        self,
        item_list: Iterable[ConversionItem],
        max_in_flight: int,
        ordered: bool,
        target: SubmitTarget | None = None,
    ) -> Iterator[
        tuple[
            ConversionItem,
            (
                ConvertDocumentResponse
                | PresignedUrlConvertDocumentResponse
                | PresignedUrlConvertResponse
                | Exception
            ),
        ]
    ]:
        async def run() -> AsyncGenerator[
            tuple[
                ConversionItem,
                (
                    ConvertDocumentResponse
                    | PresignedUrlConvertDocumentResponse
                    | PresignedUrlConvertResponse
                    | Exception
                ),
            ],
            None,
        ]:
            # Drive the fan-out through the native async client so the sync batch
            # API runs concurrently on a private event loop without threads.
            async with self._build_async_service_client() as async_client:
                async for outcome in async_client.submit_and_retrieve_each(
                    items=item_list,
                    max_in_flight=max_in_flight,
                    ordered=ordered,
                    target=target,
                ):
                    yield outcome

        return self._iterate_async_generator_sync(run())

    def _ensure_sync_bridge_allowed(self) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        raise RuntimeError(
            "This method cannot run inside an active asyncio loop. "
            "Call it from synchronous code."
        )

    def _iterate_async_generator_sync(
        self, async_iterator: AsyncGenerator[_T, None]
    ) -> Iterator[_T]:
        loop = asyncio.new_event_loop()

        def iterator() -> Iterator[_T]:
            try:
                asyncio.set_event_loop(loop)
                while True:
                    try:
                        yield loop.run_until_complete(anext(async_iterator))
                    except StopAsyncIteration:
                        break
            finally:
                try:
                    loop.run_until_complete(async_iterator.aclose())
                    loop.run_until_complete(loop.shutdown_asyncgens())
                    loop.run_until_complete(loop.shutdown_default_executor())
                finally:
                    asyncio.set_event_loop(None)
                    loop.close()

        return iterator()

    def _build_async_service_client(self) -> AsyncDoclingServiceClient:
        """Construct an async client mirroring this client's configuration.

        The sync batch paths (``convert_all`` / ``submit_and_retrieve_each``) reuse
        the native async client to fan out task execution on a private event loop
        without spawning threads. Imported lazily to avoid an import cycle.
        """
        from docling.service_client._async_client import AsyncDoclingServiceClient

        return AsyncDoclingServiceClient(
            url=self._base_url,
            api_key=self._api_key,
            options=self._default_options,
            status_watcher=self._status_watcher_kind,
            ws_fallback_to_poll=self._ws_fallback_to_poll,
            poll_server_wait=self._poll_server_wait,
            poll_client_interval=self._poll_client_interval,
            job_timeout=self._job_timeout,
            max_concurrency=self._max_concurrency,
            http_retries=self._http_retries,
            http_connect_timeout=self._http_connect_timeout,
            http_read_timeout=self._http_read_timeout,
            artifact_download_timeout=self._artifact_download_timeout,
            max_artifact_download_bytes=self._max_artifact_download_bytes,
            artifact_url_allowlist=self._artifact_url_allowlist_entries,
            _allow_private_artifact_urls=self._allow_private_artifact_urls,
        )

    async def _convert_all_async(
        self,
        sources: Iterable[SourceType],
        headers: dict[str, str] | None,
        resolved: _ResolvedOptions,
        submit_options: ConvertDocumentsRequestOptions,
        in_flight: int,
    ) -> AsyncGenerator[ConversionResult, None]:
        results: dict[int, ConversionResult] = {}
        descriptors: dict[int, _SourceDescriptor] = {}
        errors: dict[int, Exception] = {}
        total = 0

        def result_for_index(idx: int) -> ConversionResult:
            if idx in results:
                return results[idx]

            exc = errors.get(idx)
            error_message = str(exc) if exc is not None else "Unknown conversion error."
            result = self._build_failed_conversion_result(
                descriptor=descriptors[idx],
                limits=resolved.limits,
                error_message=error_message,
                status=ConversionStatus.FAILURE,
            )
            results[idx] = result
            return result

        def make_items() -> Iterator[ConversionItem]:
            nonlocal total
            for idx, source in enumerate(sources):
                total = idx + 1
                try:
                    descriptor = self._describe_source(source)
                except Exception as exc:
                    errors[idx] = self._normalize_exception(exc)
                    if isinstance(source, (Path, DocumentStream)):
                        name = source.name
                    else:
                        name = str(source)
                    descriptors[idx] = _SourceDescriptor(
                        source_name=name,
                        input_format=self._guess_input_format(name),
                        file_size=None,
                    )
                    continue
                descriptors[idx] = descriptor
                preflight = self._preflight_limits(
                    descriptor=descriptor, limits=resolved.limits
                )
                if preflight is not None:
                    results[idx] = preflight
                    continue
                yield ConversionItem(
                    source=source,
                    options=submit_options,
                    headers=headers,
                    metadata=_ConvertAllItemMetadata(
                        source_index=idx,
                        descriptor=descriptor,
                    ),
                )

        next_output_index = 0
        # target=None enables the auto presigned-first-with-InBody-fallback path,
        # so each outcome may be a PresignedUrlConvertResponse (download + rebuild)
        # or a ConvertDocumentResponse (inline). Drive the fan-out through the
        # native async client so convert_all() runs concurrently without threads.
        async with self._build_async_service_client() as async_client:
            async for item, outcome in async_client.submit_and_retrieve_each(
                items=make_items(),
                max_in_flight=in_flight,
                ordered=True,
                target=None,
            ):
                metadata = item.metadata
                if not isinstance(metadata, _ConvertAllItemMetadata):
                    raise TypeError(
                        "ConversionItem metadata must be _ConvertAllItemMetadata."
                    )
                while next_output_index < metadata.source_index:
                    yield result_for_index(next_output_index)
                    next_output_index += 1

                if isinstance(outcome, BaseException):
                    errors[metadata.source_index] = self._normalize_exception(outcome)
                    yield result_for_index(metadata.source_index)
                else:
                    if isinstance(outcome, PresignedUrlConvertResponse):
                        result = await self._materialize_presigned_result_async(
                            response=outcome,
                            descriptor=metadata.descriptor,
                            limits=resolved.limits,
                        )
                    else:
                        result = self._build_conversion_result(
                            payload=outcome,
                            descriptor=metadata.descriptor,
                            limits=resolved.limits,
                        )
                    results[metadata.source_index] = result
                    yield result
                next_output_index += 1

        for idx in range(next_output_index, total):
            yield result_for_index(idx)

    def _request_with_retry(
        self,
        method: str,
        path: str,
        json: Any | None = None,
        data: Any | None = None,
        files: Any | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        retries: int | None = None,
    ) -> httpx.Response:
        url = self._url(path)
        method_name = method.upper()
        max_retries = self._http_retries if retries is None else retries
        for attempt in range(max_retries + 1):
            if attempt > 0:
                self._rewind_upload_files(files)
            try:
                response = self._http_client.request(
                    method=method_name,
                    url=url,
                    json=json,
                    data=data,
                    files=files,
                    params=params,
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                delay = self._transport_retry_delay(
                    method=method_name,
                    exc=exc,
                    attempt=attempt,
                    max_retries=max_retries,
                )
                if delay is not None:
                    time.sleep(delay)
                    continue
                raise ServiceUnavailableError(
                    "Service transport request failed.",
                    detail=str(exc),
                ) from exc
            result, delay = self._check_retry(response, attempt, max_retries)
            if result is not None:
                return result
            if delay > 0:
                time.sleep(delay)

        raise ServiceUnavailableError("Service request failed after retry loop.")

    def _failure_message(self, result: ConversionResult) -> str:
        if result.errors:
            messages = "; ".join(item.error_message for item in result.errors)
            return (
                f"Conversion failed for {result.input.file} with status "
                f"{result.status.value}. Errors: {messages}"
            )
        return f"Conversion failed for {result.input.file} with status {result.status.value}."
