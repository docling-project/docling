# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Offline SDK/wire and source extraction client contracts."""

import base64
import json
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from docling.datamodel.base_models import (
    ConversionStatus,
    DoclingComponentType,
    ErrorItem,
    FailureCategory,
    InputFormat,
    VlmStopReason,
)
from docling.datamodel.extraction import (
    EXTRACTION_RESULT_VERSION,
    DocumentExtractionResult,
    ExtractionItem,
    ExtractionSpec,
    PageScope,
    VlmInferenceMetadata,
)
from docling.datamodel.extraction_options import GRANITE_VISION_4_1_SPEC
from docling.datamodel.service import ExtractionDocumentResult, ExtractionTaskResult
from docling.datamodel.service.options import ExtractDocumentsOptions
from docling.datamodel.service.requests import ExtractSourcesRequest, S3SourceRequest
from docling.datamodel.service.responses import (
    ArtifactRef,
    DoclingTaskResult,
    DocumentArtifactItem,
    ExtractDocumentResponse,
    PresignedUrlConvertDocumentResponse,
    PresignedUrlConvertResponse,
)
from docling.datamodel.service.targets import InBodyTarget
from docling.models.extraction.prompt_utils import prepare_target
from docling.service_client import AsyncDoclingServiceClient, DoclingServiceClient
from docling.service_client.client import (
    MAX_ERROR_DETAIL_CHARS,
    _BaseDoclingServiceClient,
)
from docling.service_client.exceptions import (
    ArtifactDownloadError,
    ExtractionError,
    ResponseSchemaMismatchError,
    ServiceError,
)


class Invoice(BaseModel):
    invoice: str
    total: float


def request(*, storage=False):
    return ExtractSourcesRequest(
        extraction_spec=ExtractionSpec.from_pydantic(
            Invoice,
            instructions="Copy the invoice identifier exactly",
        ),
        options=ExtractDocumentsOptions(
            extraction_preset="granite_vision_4_1",
            extraction_input_channels="image",
            page_range=(2, 3),
        ),
        sources=[
            {
                "kind": "http",
                "url": "https://example.com/report.pdf",
                "headers": {"Authorization": "secret"},
            }
        ],
        target={"kind": "presigned_url"} if storage else {"kind": "inbody"},
    )


def _item_error(message, page_no=None):
    return ErrorItem(
        component_type=DoclingComponentType.MODEL,
        module_name="ExtractionVlmPipeline",
        error_message=message,
        category=FailureCategory.INFERENCE_FAILURE,
        page_no=page_no,
    )


def response():
    return ExtractDocumentResponse(
        documents=[
            ExtractionDocumentResult(
                source_index=2,
                source_uri="s3://bucket/archive/report.pdf",
                filename="report.pdf",
                status=ConversionStatus.PARTIAL_SUCCESS,
                items=[
                    ExtractionItem(
                        scope=PageScope(page_no=3),
                        extracted_data={"invoice": "INV-42", "total": 4.2},
                        raw_text='{"invoice":"INV-42","total":4.2}',
                        validation_status="passed",
                        inference_metadata=VlmInferenceMetadata(
                            generation_time=0.4,
                            num_tokens=12,
                            usage={"completion_tokens": 12},
                            stop_reason=VlmStopReason.END_OF_SEQUENCE,
                        ),
                    ),
                    ExtractionItem(
                        scope={"kind": "document"},
                        raw_text='{"total":"bad"}',
                        validation_status="failed",
                        errors=[
                            _item_error("Schema validation at $.total: not a number")
                        ],
                    ),
                    ExtractionItem(
                        scope=PageScope(page_no=2),
                        validation_status="not_run",
                        errors=[_item_error("Inference failed", page_no=2)],
                    ),
                ],
            )
        ],
        processing_time=0.5,
        num_converted=1,
        num_succeeded=0,
        num_partially_succeeded=1,
        num_failed=0,
    )


@pytest.mark.parametrize(
    "answer",
    [
        {"invoice": "INV-42", "total": 4.2},
        {"invoice": "INV-42", "total": "4.2"},
        {"total": 4.2},
    ],
)
def test_sdk_and_wire_validate_original_schema(answer):
    sdk = request().extraction_spec
    wire = ExtractSourcesRequest.model_validate_json(
        request().model_dump_json()
    ).extraction_spec
    before = deepcopy(wire.model_dump())
    outcomes = []
    for target in (sdk, wire):
        prepared = prepare_target(target, GRANITE_VISION_4_1_SPEC)
        assert prepared.validator.schema == target.json_schema
        assert (
            '"invoice"' in prepared.prompt
            and "Copy the invoice identifier exactly" in prepared.prompt
        )
        outcomes.append(
            [
                (error.json_path, error.message)
                for error in prepared.validator.iter_errors(answer)
            ]
        )
    assert outcomes[0] == outcomes[1]
    assert bool(outcomes[0]) == (answer != {"invoice": "INV-42", "total": 4.2})
    assert wire.model_dump() == before


@pytest.mark.parametrize(
    "options",
    [
        {"template": {"invoice": "string"}},
        {"target": {}},
        {"target": {"instructions": "extract"}},
        {"output_mode": "schema_constrained"},
        {"input_channels": "image"},
        {"extraction_output_mode": "unknown"},
        {"extraction_raw_text": "never"},
        {"grouping": "whole_document"},
    ],
)
def test_old_unknown_and_empty_options_rejected(options):
    with pytest.raises(ValidationError):
        ExtractDocumentsOptions.model_validate(options)


def test_document_and_task_json_roundtrips():
    inline = response()
    assert (
        ExtractDocumentResponse.model_validate_json(inline.model_dump_json()) == inline
    )
    task = DoclingTaskResult(
        result=ExtractionTaskResult(documents=inline.documents),
        **inline.model_dump(exclude={"documents"}),
    )
    restored = DoclingTaskResult.model_validate_json(task.model_dump_json())
    assert restored == task
    assert restored.result.documents[0].items[0].scope.page_no == 3
    assert restored.result.documents[0].source_uri == "s3://bucket/archive/report.pdf"


def test_result_from_newer_server_with_unknown_fields_still_parses():
    """A new optional field must not break a client with older result models."""
    payload = response().model_dump(mode="json")
    payload["future_field"] = 1
    document = payload["documents"][0]
    document["future_field"] = []
    document["items"][0]["future_field"] = "x"
    document["items"][0]["scope"]["future_field"] = "x"
    document["items"][0]["inference_metadata"] = {"future_field": 1}

    restored = ExtractDocumentResponse.model_validate(payload)

    assert restored.version == EXTRACTION_RESULT_VERSION
    assert restored.documents[0].version == EXTRACTION_RESULT_VERSION
    assert restored.documents[0].items[0].scope == PageScope(page_no=3)
    assert "future_field" not in restored.model_dump_json()


@pytest.mark.parametrize(
    "scope",
    [
        {"kind": "page", "page_no": 0},
        {"kind": "page", "page_no": True},
        {"kind": "chunk"},
    ],
)
def test_malformed_wire_scope_rejected(scope):
    payload = response().model_dump()
    payload["documents"][0]["items"][0]["scope"] = scope
    with pytest.raises(ValidationError):
        ExtractDocumentResponse.model_validate(payload)


def transport(storage, *, admission=200, malformed=False):
    calls = []

    def handle(req):
        calls.append(req)
        if req.method == "POST":
            return httpx.Response(
                admission,
                json={
                    "task_id": "extract-1",
                    "task_type": "extract",
                    "task_status": "success",
                }
                if admission == 200
                else {"detail": "denied"},
            )
        assert req.url.path == "/v1/result/extract-1"
        return httpx.Response(
            200,
            json={"num_converted": 1}
            if malformed
            else (
                {
                    "num_converted": 1,
                    "num_succeeded": 1,
                    "num_failed": 0,
                    "processing_time": 0.1,
                    "documents": [],
                }
                if storage
                else response().model_dump(mode="json")
            ),
        )

    return httpx.MockTransport(handle), calls


def _submit(client, req):
    # Unpack a prebuilt request into the friendly submit_extract signature.
    return client.submit_extract(
        source=list(req.sources),
        spec=req.extraction_spec,
        options=req.options,
        target=req.target,
        callbacks=req.callbacks,
    )


def _asubmit(client, req):
    return client.submit_extract(
        source=list(req.sources),
        spec=req.extraction_spec,
        options=req.options,
        target=req.target,
        callbacks=req.callbacks,
    )


def assert_client(calls, value, original, storage):
    assert calls[0].url.path == "/v1/extract/source/async"
    received = json.loads(calls[0].content)
    assert received["extraction_spec"] == original.extraction_spec.model_dump(
        mode="json", exclude_none=True
    )
    assert received["target"]["kind"] == ("presigned_url" if storage else "inbody")
    assert received["options"]["page_range"] == [2, 3]
    assert received["sources"][0]["headers"]["Authorization"] == "secret"
    if storage:
        assert isinstance(value, PresignedUrlConvertResponse)
        assert value.num_succeeded == 1
    else:
        assert value == response()


@pytest.mark.parametrize("storage", [False, True])
def test_sync_extraction_payload_and_result(storage):
    tr, calls = transport(storage)
    original = request(storage=storage)
    before = original.model_dump()
    with DoclingServiceClient(url="https://service.example") as client:
        client._http_client.close()
        client._http_client = httpx.Client(transport=tr)
        value = _submit(client, original).result()
        changed = original.model_copy(deep=True)
        changed.options.extraction_output_mode = "schema_constrained"
        changed.extraction_spec = ExtractionSpec(
            json_schema={
                "type": "object",
                "properties": {"account": {"type": "integer"}},
            },
            native_template={"account": "integer"},
            instructions="Copy account only",
        )
        _submit(client, changed)
        assert json.loads(calls[-1].content)[
            "extraction_spec"
        ] == changed.extraction_spec.model_dump(mode="json", exclude_none=True)
        assert (
            json.loads(calls[-1].content)["options"]["extraction_output_mode"]
            == "schema_constrained"
        )
        assert "INV-42" not in calls[-1].content.decode()

    assert_client(calls, value, original, storage)
    assert original.model_dump() == before


@pytest.mark.anyio
@pytest.mark.parametrize("storage", [False, True])
async def test_async_extraction_payload_and_result(storage):
    tr, calls = transport(storage)
    original = request(storage=storage)
    before = original.model_dump()
    async with AsyncDoclingServiceClient(url="https://service.example") as client:
        await client._async_client.aclose()
        client._async_client = httpx.AsyncClient(transport=tr)
        value = await (await _asubmit(client, original)).result()
        changed = original.model_copy(deep=True)
        changed.options.extraction_output_mode = "schema_constrained"
        changed.extraction_spec = ExtractionSpec(
            json_schema={
                "type": "object",
                "properties": {"account": {"type": "integer"}},
            },
            native_template={"account": "integer"},
            instructions="Copy account only",
        )
        await _asubmit(client, changed)
        assert json.loads(calls[-1].content)[
            "extraction_spec"
        ] == changed.extraction_spec.model_dump(mode="json", exclude_none=True)
        assert (
            json.loads(calls[-1].content)["options"]["extraction_output_mode"]
            == "schema_constrained"
        )
        assert "INV-42" not in calls[-1].content.decode()

    assert_client(calls, value, original, storage)
    assert original.model_dump() == before


@pytest.mark.parametrize(
    "admission,malformed,exception",
    [(403, False, ServiceError), (200, True, ResponseSchemaMismatchError)],
)
def test_client_admission_and_result_schema_errors(admission, malformed, exception):
    tr, _ = transport(False, admission=admission, malformed=malformed)
    with DoclingServiceClient(url="https://service.example") as client:
        client._http_client.close()
        client._http_client = httpx.Client(transport=tr)
        with pytest.raises(exception):
            _submit(client, request()).result()


def test_service_contract_imports_with_slim_dependencies():
    script = """
import sys
from importlib.abc import MetaPathFinder
class Block(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'docling_parse', 'pypdfium2', 'qwen_vl_utils', 'jsonschema'}:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, Block())
from docling.datamodel.service import ExtractDocumentsOptions, ExtractSourcesRequest, ExtractionDocumentResult, ExtractionTaskResult
from docling.service_client import DoclingServiceClient, AsyncDoclingServiceClient
from docling.datamodel.extraction import ExtractionItem
req = ExtractSourcesRequest(extraction_spec={'native_template': {'invoice': 'verbatim-string'}}, sources=[{'kind': 'http', 'url': 'https://example.com/r.pdf'}])
assert req.extraction_spec.native_template['invoice'] == 'verbatim-string'
assert req.options == ExtractDocumentsOptions()
assert ExtractionDocumentResult.model_fields['items'].annotation == list[ExtractionItem]
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_storage_credentials_are_not_redacted_on_submission():
    from docling.datamodel.service.sources import GoogleDriveCredentials
    from docling.datamodel.service.targets import GoogleDriveTarget

    target = GoogleDriveTarget(
        path_id="folder-42",
        refresh_token="refresh-42",
        credentials=GoogleDriveCredentials(
            client_id="id",
            project_id="project",
            auth_uri="https://accounts.example/auth",
            token_uri="https://accounts.example/token",
            auth_provider_x509_cert_url="https://accounts.example/certs",
            client_secret="caller-secret",
            redirect_uris=["http://localhost"],
        ),
    )
    original = request().model_copy(update={"target": target})
    tr, calls = transport(True)
    with DoclingServiceClient(url="https://service.example") as client:
        client._http_client.close()
        client._http_client = httpx.Client(transport=tr)
        value = _submit(client, original).result()
    assert type(value) is PresignedUrlConvertDocumentResponse
    assert (
        json.loads(calls[0].content)["target"]["credentials"]["client_secret"]
        == "caller-secret"
    )
    assert (
        original.target.credentials.client_secret.get_secret_value() == "caller-secret"
    )


def _doc(status=ConversionStatus.SUCCESS, source_index=0, filename="report.pdf"):
    return ExtractionDocumentResult(
        source_index=source_index,
        source_uri=f"file://{filename}",
        filename=filename,
        status=status,
        items=[],
    )


# Rejections as docling-serve sends them (the extract route validates the
# target with a closed model, so the detail is the list form).
INBODY_ONLY = {
    "detail": [
        {
            "type": "literal_error",
            "loc": ["body", "target", "kind"],
            "msg": "Input should be 'inbody'",
        }
    ]
}
PRESIGNED_ONLY = {
    "detail": [
        {
            "type": "literal_error",
            "loc": ["body", "target", "kind"],
            "msg": "Input should be 'presigned_url'",
        }
    ]
}
NO_ARTIFACT_STORAGE = {
    "detail": (
        "Presigned URL target requires artifact storage to be configured "
        "and enabled on the server."
    )
}
ARTIFACT_URL = "https://storage.example/{index}.extraction.json"


def _counts(documents):
    return {
        "num_converted": len(documents),
        "num_succeeded": sum(
            d.status in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS)
            for d in documents
        ),
        "num_failed": sum(d.status == ConversionStatus.FAILURE for d in documents),
        "processing_time": 0.1,
    }


def _presigned_payload(documents, *, without_file=()):
    """The presigned result of the server: one result file for each document."""
    return PresignedUrlConvertResponse(
        **_counts(documents),
        documents=[
            DocumentArtifactItem(
                source_index=d.source_index,
                source_uri=d.source_uri,
                filename=d.filename,
                status=d.status,
                errors=d.errors,
                artifacts=[]
                if index in without_file
                else [
                    ArtifactRef(
                        artifact_type="extraction",
                        mime_type="application/json",
                        uri=ARTIFACT_URL.format(index=index),
                    )
                ],
            )
            for index, d in enumerate(documents)
        ],
    ).model_dump(mode="json")


def _result_handler(documents, *, rejections=None, without_file=()):
    """A fake server that obeys the target of the request.

    ``rejections`` maps a target kind to the 422 body for it. The result has
    the form of the target that the server accepted.
    """
    rejections = INBODY_REJECTS_PRESIGNED if rejections is None else rejections
    calls = []
    accepted = []

    def handle(req):
        calls.append(req)
        if req.method == "POST":
            kind = json.loads(req.content)["target"]["kind"]
            if kind in rejections:
                return httpx.Response(422, json=rejections[kind])
            accepted.append(kind)
            return httpx.Response(
                200,
                json={
                    "task_id": "extract-1",
                    "task_type": "extract",
                    "task_status": "success",
                },
            )
        if accepted[-1] == "presigned_url":
            return httpx.Response(
                200, json=_presigned_payload(documents, without_file=without_file)
            )
        payload = ExtractDocumentResponse(**_counts(documents), documents=documents)
        return httpx.Response(200, json=payload.model_dump(mode="json"))

    return handle, calls


INBODY_REJECTS_PRESIGNED = {"presigned_url": INBODY_ONLY}


def _result_transport(documents, **kwargs):
    handle, calls = _result_handler(documents, **kwargs)
    return httpx.MockTransport(handle), calls


def _extract_client(documents, **kwargs):
    tr, calls = _result_transport(documents, **kwargs)
    client = DoclingServiceClient(url="https://service.example")
    client._http_client.close()
    client._http_client = httpx.Client(transport=tr)
    return client, calls


def _target_kinds(calls):
    return [
        json.loads(c.content)["target"]["kind"] for c in calls if c.method == "POST"
    ]


@pytest.fixture
def result_files(monkeypatch):
    """Serve result files by URL in place of the storage of the deployment."""
    files: dict[str, bytes | Exception] = {}
    downloaded: list[str] = []

    def read(uri):
        downloaded.append(uri)
        content = files[uri]
        if isinstance(content, Exception):
            raise content
        return content

    async def read_async(self, uri):
        return read(uri)

    monkeypatch.setattr(
        _BaseDoclingServiceClient,
        "_download_artifact_bytes",
        lambda self, uri: read(uri),
    )
    monkeypatch.setattr(
        _BaseDoclingServiceClient, "_download_artifact_bytes_async", read_async
    )

    def store(documents):
        for index, document in enumerate(documents):
            files[ARTIFACT_URL.format(index=index)] = (
                document.model_dump_json().encode()
            )

    return SimpleNamespace(files=files, downloaded=downloaded, store=store)


SPEC = ExtractionSpec(native_template={"invoice": "verbatim-string"})


def test_extract_returns_single_document_and_uploads_file_inline(tmp_path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    client, calls = _extract_client([_doc()])
    with client:
        document = client.extract(pdf, spec=SPEC, page_range=(2, 3))
    # Same result type as the local DocumentExtractor.
    assert isinstance(document, DocumentExtractionResult)
    assert document.input.file.name == "report.pdf"
    assert document.input.format == InputFormat.PDF
    assert json.loads(calls[0].content)["options"]["page_range"] == [2, 3]
    # Local files ride inline as a base64 file source, not multipart.
    source = json.loads(calls[0].content)["sources"][0]
    assert source["kind"] == "file"
    assert base64.b64decode(source["base64_string"]) == b"%PDF-1.4 fake"
    # This server permits only the in-body target, so the client fell back.
    assert _target_kinds(calls) == ["presigned_url", "inbody"]


def test_extract_raises_when_source_expands_server_side():
    client, _ = _extract_client([_doc(source_index=0), _doc(source_index=1)])
    with client, pytest.raises(ExtractionError, match="expanded to 2"):
        client.extract("https://example.com/report.pdf", SPEC)


@pytest.mark.parametrize(
    "source",
    [
        ["https://example.com/a.pdf"],
        S3SourceRequest(
            endpoint="s3.example.com",
            access_key="key",
            secret_key="secret",
            bucket="docs",
        ),
    ],
)
def test_extract_rejects_expandable_sources_before_submission(source):
    client, calls = _extract_client([_doc()])
    with client, pytest.raises(TypeError, match="extract_all"):
        client.extract(source, SPEC)
    assert calls == []


S3_DICT = {
    "kind": "s3",
    "endpoint": "s3.example.com",
    "access_key": "key",
    "secret_key": "secret",
    "bucket": "docs",
}


@pytest.mark.parametrize("dict_sources", [S3_DICT, [S3_DICT, S3_DICT]])
def test_submit_extract_accepts_dict_sources_like_submit_batch(dict_sources):
    client, calls = _extract_client([_doc()])
    with client:
        client.submit_extract(dict_sources, SPEC)
    sent = json.loads(calls[0].content)["sources"]
    expected = dict_sources if isinstance(dict_sources, list) else [dict_sources]
    assert [(item["kind"], item["bucket"]) for item in sent] == [
        ("s3", "docs") for _ in expected
    ]
    assert sent[0]["secret_key"] == "secret"


def test_zip_sources_are_rejected_before_submission(tmp_path):
    archive = tmp_path / "bundle.zip"
    archive.write_bytes(b"PK\x03\x04")
    client, calls = _extract_client([_doc()])
    with client:
        for source in ("https://example.com/bundle.zip", archive):
            with pytest.raises(ValidationError, match="extraction sources"):
                client.submit_extract(source, SPEC)
        # convert() keeps its own message; it used to fail as a missing local file.
        with pytest.raises(ValidationError, match="ZIP URLs are not accepted"):
            client.convert("https://example.com/bundle.zip")
    assert calls == []


def test_extract_failure_status_respects_raises_on_error():
    client, _ = _extract_client([_doc(status=ConversionStatus.FAILURE)])
    with client:
        with pytest.raises(ExtractionError):
            client.extract("https://example.com/report.pdf", SPEC)
    client, _ = _extract_client([_doc(status=ConversionStatus.FAILURE)])
    with client:
        document = client.extract(
            "https://example.com/report.pdf", SPEC, raises_on_error=False
        )
    assert document.status == ConversionStatus.FAILURE


def test_extract_exception_includes_item_errors():
    document = _doc(status=ConversionStatus.FAILURE)
    document.items = [
        ExtractionItem(
            scope=PageScope(page_no=3),
            errors=[
                ErrorItem(
                    component_type=DoclingComponentType.MODEL,
                    module_name="ExtractionVlmPipeline",
                    error_message="Model API request timed out",
                    category=FailureCategory.INFERENCE_FAILURE,
                )
            ],
        )
    ]
    client, _ = _extract_client([document])
    with (
        client,
        pytest.raises(ExtractionError, match="page 3: Model API request timed out"),
    ):
        client.extract("https://example.com/report.pdf", SPEC)


def test_extract_all_runs_one_job_per_source(monkeypatch, result_files):
    # Serve rejects more than 3 sources per request by default; one source is
    # rejected on its own to check that a failed job does not end the iterator.
    calls = []

    def handle(req):
        calls.append(req)
        if req.method == "POST":
            sources = json.loads(req.content)["sources"]
            if len(sources) > 3 or sources[0]["url"].endswith("bad.pdf"):
                return httpx.Response(422, json={"detail": "rejected"})
            return httpx.Response(
                200,
                json={
                    "task_id": sources[0]["url"].rsplit("/", 1)[-1],
                    "task_type": "extract",
                    "task_status": "success",
                },
            )
        name = req.url.path.rsplit("/", 1)[-1]
        payload = _presigned_payload([_doc(filename=name)])
        uri = f"https://storage.example/{name}.extraction.json"
        payload["documents"][0]["artifacts"][0]["uri"] = uri
        result_files.files[uri] = _doc(filename=name).model_dump_json().encode()
        return httpx.Response(200, json=payload)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(
            transport=httpx.MockTransport(handle), **kwargs
        ),
    )
    names = ["a.pdf", "b.pdf", "bad.pdf", "c.pdf", "d.pdf"]
    with DoclingServiceClient(url="https://service.example") as client:
        results = list(
            client.extract_all(
                [f"https://example.com/{name}" for name in names],
                SPEC,
                max_concurrency=2,
            )
        )

    # The presigned target is accepted: one request for each source, no fallback.
    assert _target_kinds(calls) == ["presigned_url"] * 5
    assert len(result_files.downloaded) == 4
    by_name = {d.input.file.name: d for d in results}
    assert sorted(by_name) == sorted(names)
    assert by_name["bad.pdf"].status == ConversionStatus.FAILURE
    assert all(
        by_name[n].status == ConversionStatus.SUCCESS for n in names if n != "bad.pdf"
    )


@pytest.mark.anyio
async def test_async_extract_and_extract_all():
    tr, _ = _result_transport([_doc(filename="b.pdf")])
    async with AsyncDoclingServiceClient(url="https://service.example") as client:
        await client._async_client.aclose()
        client._async_client = httpx.AsyncClient(transport=tr)
        document = await client.extract("https://example.com/b.pdf", SPEC)
        assert document.input.file.name == "b.pdf"
        results = [
            d async for d in client.extract_all(["https://example.com/b.pdf"], SPEC)
        ]
    assert [d.input.file.name for d in results] == ["b.pdf"]


@pytest.mark.anyio
async def test_oversized_local_file_is_skipped_before_upload(tmp_path):
    big = tmp_path / "big.pdf"
    big.write_bytes(b"%PDF-1.4" + b"0" * 100)
    tr, calls = _result_transport([_doc(filename="b.pdf")])
    async with AsyncDoclingServiceClient(url="https://service.example") as client:
        await client._async_client.aclose()
        client._async_client = httpx.AsyncClient(transport=tr)
        with pytest.raises(ExtractionError, match="max_file_size"):
            await client.extract(big, SPEC, max_file_size=10)
        results = [
            d
            async for d in client.extract_all(
                [big, "https://example.com/b.pdf"], SPEC, max_file_size=10
            )
        ]
    assert {d.input.file.name: d.status for d in results} == {
        "big.pdf": ConversionStatus.SKIPPED,
        "b.pdf": ConversionStatus.SUCCESS,
    }
    # Only the URL source was submitted; the big file was never uploaded.
    assert {
        json.loads(c.content)["sources"][0]["kind"] for c in calls if c.method == "POST"
    } == {"http"}


def _invoice_doc(**kwargs):
    document = _doc(**kwargs)
    document.items = [
        ExtractionItem(scope=PageScope(page_no=1), extracted_data={"total": 12.5})
    ]
    return document


def test_extract_reads_the_result_file_when_server_accepts_presigned(result_files):
    """A deployment without the in-body target must work with extract()."""
    documents = [_invoice_doc()]
    result_files.store(documents)
    client, calls = _extract_client(documents, rejections={"inbody": PRESIGNED_ONLY})
    with client:
        document = client.extract("https://example.com/report.pdf", SPEC)

    assert _target_kinds(calls) == ["presigned_url"]
    assert result_files.downloaded == [ARTIFACT_URL.format(index=0)]
    assert isinstance(document, DocumentExtractionResult)
    assert document.status == ConversionStatus.SUCCESS
    assert document.items[0].extracted_data == {"total": 12.5}


@pytest.mark.parametrize(
    "rejection",
    [
        INBODY_ONLY,
        {
            "detail": "target kind 'presigned_url' is not allowed. Allowed values: ['inbody']."
        },
        NO_ARTIFACT_STORAGE,
    ],
    ids=["closed-model", "policy-message", "no-artifact-storage"],
)
def test_extract_falls_back_to_inbody_for_each_presigned_rejection(rejection):
    client, calls = _extract_client(
        [_invoice_doc()], rejections={"presigned_url": rejection}
    )
    with client:
        document = client.extract("https://example.com/report.pdf", SPEC)

    assert _target_kinds(calls) == ["presigned_url", "inbody"]
    assert document.items[0].extracted_data == {"total": 12.5}


def test_submit_extract_without_target_uses_the_target_the_server_accepts(
    result_files,
):
    client, calls = _extract_client([_doc()], rejections={})
    with client:
        result = client.submit_extract("https://example.com/report.pdf", SPEC).result()
    assert _target_kinds(calls) == ["presigned_url"]
    assert isinstance(result, PresignedUrlConvertResponse)
    # submit_extract() returns the URLs. Only extract() downloads the files.
    assert result_files.downloaded == []

    client, calls = _extract_client([_doc()])
    with client:
        result = client.submit_extract("https://example.com/report.pdf", SPEC).result()
    assert _target_kinds(calls) == ["presigned_url", "inbody"]
    assert isinstance(result, ExtractDocumentResponse)


def test_explicit_target_is_not_replaced_and_the_error_has_the_server_text():
    client, calls = _extract_client([_doc()], rejections={"inbody": PRESIGNED_ONLY})
    with client, pytest.raises(ServiceError) as exc_info:
        client.submit_extract(
            "https://example.com/report.pdf", SPEC, target=InBodyTarget()
        )

    assert _target_kinds(calls) == ["inbody"]
    assert exc_info.value.status_code == 422
    assert exc_info.value.detail == "body.target.kind: Input should be 'presigned_url'"
    assert "Input should be 'presigned_url'" in str(exc_info.value)


def test_unrelated_validation_error_is_reported_without_a_second_request():
    rejection = {
        "detail": [
            {
                "type": "missing",
                "loc": ["body", "extraction_spec", "json_schema", "properties"],
                "msg": "Field required",
            },
            {"type": "value_error", "loc": ["body", "options"], "msg": "Bad option"},
        ]
    }
    client, calls = _extract_client(
        [_doc()], rejections={"presigned_url": rejection, "inbody": rejection}
    )
    with client, pytest.raises(ServiceError) as exc_info:
        client.extract("https://example.com/report.pdf", SPEC)

    assert _target_kinds(calls) == ["presigned_url"]
    assert exc_info.value.detail == (
        "body.extraction_spec.json_schema.properties: Field required; "
        "body.options: Bad option"
    )


def test_error_reports_both_rejections_when_no_target_is_permitted():
    client, calls = _extract_client(
        [_doc()],
        rejections={"presigned_url": NO_ARTIFACT_STORAGE, "inbody": PRESIGNED_ONLY},
    )
    with client, pytest.raises(ServiceError) as exc_info:
        client.extract("https://example.com/report.pdf", SPEC)

    assert _target_kinds(calls) == ["presigned_url", "inbody"]
    assert "Input should be 'presigned_url'" in exc_info.value.detail
    assert "requires artifact storage" in exc_info.value.detail


@pytest.mark.parametrize(
    "detail, expected",
    [
        (
            [{"loc": ["body", "x" * 5000], "msg": "m" * 5000}] * 5000,
            ("body." + "x" * 5000)[:MAX_ERROR_DETAIL_CHARS],
        ),
        (
            [{"loc": [{"a": 1}, None, "body"], "msg": "kept"}, "text", None, 7],
            "body: kept",
        ),
        ([{"loc": "body", "msg": 5}, {"msg": None}], None),
        ({"msg": "not a list"}, None),
        (7, None),
    ],
    ids=["very-large", "mixed-entries", "no-text", "object", "number"],
)
def test_hostile_validation_detail_is_limited_and_does_not_break_the_error(
    detail, expected
):
    client, _ = _extract_client([_doc()], rejections={"inbody": {"detail": detail}})
    with client, pytest.raises(ServiceError) as exc_info:
        client.submit_extract(
            "https://example.com/report.pdf", SPEC, target=InBodyTarget()
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail == expected


@pytest.mark.parametrize(
    "case, message",
    [
        ("no-file", "has no 'extraction' artifact"),
        ("download-error", "Artifact exceeds max_artifact_download_bytes"),
        ("not-json", "not a valid extraction result"),
        ("other-model", "not a valid extraction result"),
    ],
)
def test_unreadable_result_file_gives_a_failed_document(result_files, case, message):
    documents = [_invoice_doc()]
    result_files.store(documents)
    uri = ARTIFACT_URL.format(index=0)
    if case == "download-error":
        result_files.files[uri] = ArtifactDownloadError(
            "Artifact exceeds max_artifact_download_bytes (10 bytes)."
        )
    elif case == "not-json":
        result_files.files[uri] = b"<html>expired</html>"
    elif case == "other-model":
        result_files.files[uri] = b'{"items": "nothing"}'
    client, _ = _extract_client(
        documents, rejections={}, without_file=(0,) if case == "no-file" else ()
    )
    with client:
        document = client.extract(
            "https://example.com/report.pdf", SPEC, raises_on_error=False
        )

    assert document.status == ConversionStatus.FAILURE
    assert document.items == []
    assert message in document.errors[-1].error_message


def test_failed_document_without_result_file_keeps_the_server_errors(result_files):
    failed = _doc(status=ConversionStatus.FAILURE)
    failed.errors = [_item_error("The source could not be fetched")]
    client, _ = _extract_client([failed], rejections={}, without_file=(0,))
    with client:
        document = client.extract(
            "https://example.com/report.pdf", SPEC, raises_on_error=False
        )

    assert document.status == ConversionStatus.FAILURE
    assert [e.error_message for e in document.errors] == [
        "The source could not be fetched"
    ]
    assert result_files.downloaded == []


@pytest.mark.anyio
async def test_async_extract_reads_the_result_file_and_falls_back(result_files):
    documents = [_invoice_doc(filename="b.pdf")]
    result_files.store(documents)
    for rejections, kinds in (
        ({"inbody": PRESIGNED_ONLY}, ["presigned_url"]),
        ({"presigned_url": INBODY_ONLY}, ["presigned_url", "inbody"]),
    ):
        tr, calls = _result_transport(documents, rejections=rejections)
        async with AsyncDoclingServiceClient(url="https://service.example") as client:
            await client._async_client.aclose()
            client._async_client = httpx.AsyncClient(transport=tr)
            document = await client.extract("https://example.com/b.pdf", SPEC)
            results = [
                d async for d in client.extract_all(["https://example.com/b.pdf"], SPEC)
            ]
        assert _target_kinds(calls) == kinds * 2
        assert document.items[0].extracted_data == {"total": 12.5}
        assert results[0].items[0].extracted_data == {"total": 12.5}
    assert result_files.downloaded == [ARTIFACT_URL.format(index=0)] * 2
