# Docling Service Client reference

The Service Client (`docling.service_client`) offloads conversion to a **remote
`docling-serve` endpoint** instead of running models locally. Reach for it when
you want:

- **Low latency and scale** — the service keeps models warm and processes many
  documents concurrently.
- **No local ML footprint** — no torch, no OCR engines, no GPU on the calling
  machine. Install just `docling-slim[service-client]`.
- **Managed, no-ops operation** — point at a hosted endpoint and go.

Same call shape as a local `DocumentConverter`, so code ported from the SDK
stays familiar.

## Where the service runs

You convert against an **already-running** `docling-serve` instance. Two ways to
get one:

1. **Self-hosted `docling-serve`** — run the open-source API server yourself
   (containerized, on your own infra). See the Docling API server docs:
   <https://docling-project.github.io/docling/usage/api_server/>. Full control,
   your own hardware.

2. **Managed hosted service** — a provider runs `docling-serve` for you; you only
   need a service URL and API key. **Docling for IBM watsonx** is one such
   managed service: it offers a **free trial (no credit card)** — start at
   <https://www.ibm.com/products/docling> — and a **Pay-as-you-go** plan
   afterward. This is the low-latency, zero-management, scalable option when you
   don't want to operate infrastructure or provision GPUs.

The client is identical against either; only the URL and API key differ.

## Install

```bash
pip install "docling-slim[service-client]"
# (also included in the full `docling` package)
```

## Configuration

Configure the service with these settings:

```
DOCLING_SERVICE_URL=https://your-docling-service.example.com
DOCLING_SERVICE_API_KEY=your-api-key    # omit if the service is unauthenticated
```

`docling convert-remote` reads these variables from the environment. It reads
a `.env` file only on request: `--env-file PATH` reads that file, and
`--dotenv` reads `.env` in the working directory (not in a parent). It takes
only these two keys from the file, without `${VAR}` expansion, and a flag or a
real environment variable wins. Other `docling` commands do not read `.env`.

Result artifacts (presigned URLs) are downloaded only from public addresses.
If the artifact storage is on a private network (e.g. MinIO on `localhost` or
in the same cluster), list its origin:

```python
client = DoclingServiceClient(
    url=..., artifact_url_allowlist=["http://minio.storage.svc.cluster.local:9000"]
)
```

## Convert one document

```python
from docling.service_client import DoclingServiceClient

client = DoclingServiceClient(url=..., api_key=...)
result = client.convert(source="path/to/report.pdf")  # local path or http(s) URL
print(result.document.export_to_markdown())
```

Defaults (OCR, table structure, Markdown output) match a local
`DocumentConverter`. Override only when needed:

```python
from docling.datamodel.service.options import ConvertDocumentsOptions

result = client.convert(
    source="report.pdf",
    options=ConvertDocumentsOptions(...),  # per-request pipeline overrides
)
```

## Convert many concurrently

```python
for result in client.convert_all(
    source=["a.pdf", "b.pdf", "https://example.com/c.pdf"],
    max_concurrency=4,
):
    print(result.input.file.name, result.status)
```

## Chunk remotely (RAG)

```python
from docling.datamodel.base_models import OutputFormat
from docling.datamodel.service.chunking import HybridChunkerOptions
from docling.datamodel.service.options import ConvertDocumentsOptions
from docling.datamodel.service.targets import ZipTarget

job = client.submit(
    source="report.pdf",
    options=ConvertDocumentsOptions(
        to_formats=[OutputFormat.CHUNKS],
        chunking_options=HybridChunkerOptions(
            use_markdown_tables=True,
        ),
    ),
    target=ZipTarget(),
)
archive = job.result()
```

The zip contains a `{document}.chunks.jsonl` file with one chunk per line. Use
a zip or remote-storage target for chunk output; an inline target returns the
converted document without the chunk artifact.

## Async and jobs

- **Async client:** `AsyncDoclingServiceClient` mirrors the sync API with
  `await`.
- **Job lifecycle / result targets / batch:** use the `submit*` methods
  (`submit`, `submit_batch`, `submit_and_retrieve_each`,
  `submit_and_retrieve_many`) when you need explicit task handles, result
  targets (e.g. presigned URLs / S3), or per-item fan-out. These return
  `ConversionJob` handles.

Batch sources and targets (S3, presigned URLs, plugin sources) are exposed as
`BatchSourceRequestInput` / `BatchTargetRequestInput`, `S3Target`,
`PresignedUrlTarget`, etc. from `docling.service_client`.
The single-source convert endpoint rejects `.zip` URLs; batch convert accepts
them. Extraction rejects `.zip` URLs and file names.

## Source extraction

Extraction requires the matching Jobkit/Serve implementation.
The high-level `extract` / `extract_all` mirror `convert` / `convert_all` and the
local `DocumentExtractor`: pass a source and `spec=` (an `ExtractionSpec`, the
contract — what to extract), get the local `DocumentExtractionResult` back. Like
`ConversionResult` from `convert`, its `input` is a lightweight `InputDocument`
(filename and guessed format only).

```python
from docling.datamodel.extraction import ExtractionSpec
from docling.service_client import DoclingServiceClient, ExtractDocumentsOptions

spec = ExtractionSpec(
    json_schema={
        "type": "object",
        "properties": {"invoice": {"type": "string"}, "total": {"type": "number"}},
        "required": ["invoice"],
    }
)
with DoclingServiceClient(url="https://docling.example.com") as client:
    # Single source -> one document result.
    document = client.extract("https://example.com/invoice.pdf", spec=spec)
    for item in document.items:
        print(document.input.file.name, item.scope, item.extracted_data, item.errors)

    # Many sources (and connector fan-out) -> one job per source, bounded
    # concurrency, documents yielded as each job completes.
    for document in client.extract_all(["a.pdf", "b.pdf"], spec=spec):
        print(document.input.file.name, document.status)
```

`spec` is the contract: `json_schema` validates the answer, and an optional
`native_template` (NuExtract presets only) overrides the model input. See
[extraction.md](extraction.md). `options` (`ExtractDocumentsOptions`) is purely
operational — model preset, `extraction_output_mode`,
`extraction_input_channels`, `page_range`, `extraction_raw_text` — and defaults
to server defaults, e.g.
`client.extract(src, spec=spec, options=ExtractDocumentsOptions(extraction_preset="granite_vision_4_1"))`.
The top-level `page_range=` argument overrides `options.page_range`, as in
`convert`. `max_file_size=` (bytes) makes an oversized local file come back
`SKIPPED` before it is read or uploaded. `max_num_pages` is not supported; the
server applies its own limits. `extraction_output_mode="schema_constrained"`
requires `spec.json_schema` and is rejected before submission otherwise. A 422
from the server (for example a `native_template` with a generic chat preset, or
an input that the operator policy blocks) raises `ServiceError` with the server
message in `detail`.

`extract` takes one file, URL, stream, `FileSourceRequest` or
`AnyHttpSourceRequest`; iterables and connector sources raise `TypeError` before
anything is submitted (use `extract_all`). It raises `ExtractionError` if the
job returns more than one document or if the document fails and
`raises_on_error=True`.

`extract_all` runs one job per input source, at most `max_concurrency` at a time
(defaults to the client's `max_concurrency`), so it stays under serve's
`max_sources_per_request`. Results come in completion order, like `convert_all`;
match them by `input.file.name` (a connector source yields all its documents). A
source whose job fails yields one `FAILURE` result with the error and does not
stop the iterator.
`AsyncDoclingServiceClient` exposes the same `extract` / `extract_all`.

`extract` / `extract_all` select the result target as `convert` does. The client
first sends `PresignedUrlTarget()` and downloads the `<stem>.extraction.json`
file of each document. When the server rejects the presigned target (no artifact
storage, or the target is not permitted), the client sends `InBodyTarget()`. A
deployment that permits only one of the two targets thus works without a
`target` argument. A result file that cannot be downloaded or parsed gives a
`FAILURE` document with the cause in `errors`. The download uses the client
settings `artifact_download_timeout`, `max_artifact_download_bytes`, and
`artifact_url_allowlist`; the async client has the same settings.

For storage destinations, callbacks, or a job handle, use `submit_extract`. It
mirrors the wire request (`ExtractSourcesRequest`): the contract is `spec=` and
`target=` is the destination, as in `submit`. It returns
a `ConversionJob` whose in-body result is the wire `ExtractDocumentResponse`
(`ExtractionDocumentResult`s with `source_index`, `source_uri`, `filename`). The
client sends `Accept-Docling-Extraction-Version` with its own extraction result
version, so a newer server returns a result that this client can parse. With
callbacks, each `document_completed` event of an extract task has a
`model_usage` list: one entry for each model step, with `step`, `model`,
`num_predictions`, `num_failed_predictions`, `input_tokens`, and
`output_tokens`. Like `submit_batch`, it also accepts dict sources
(`ExtractSourceRequestInput`, e.g. `{"kind": "s3", ...}` or a plugin connector
kind):

```python
from docling.service_client import PresignedUrlTarget

job = client.submit_extract(
    ["https://example.com/a.pdf"], spec, target=PresignedUrlTarget()
)
result = job.result()  # PresignedUrlConvertResponse
```

`target=None` selects the target automatically, as in `submit`: presigned
first, then in-body. `job.result()` then has the type of the target that the
server accepted, and `submit_extract` does not download the files. Pass
`target=InBodyTarget()` or `target=PresignedUrlTarget()` when the code needs one
result type.

When the server rejects a request (422), `ServiceError.detail` has the server
message. For a request validation error it has one `field: message` entry for
each error, for example `body.target.kind: Input should be 'presigned_url'`.

`job.result()` is typed like `submit`: in-body gives `ExtractDocumentResponse`,
`PresignedUrlTarget` gives `PresignedUrlConvertResponse` (artifact URLs), and
S3/Azure/GCS/Google Drive targets give `PresignedUrlConvertDocumentResponse`
(counts only). See
[extraction.md](extraction.md) for templates, validation, model/channel limits,
and the separate live-verification status.

## CLI equivalent

For a one-off remote conversion without writing code:

```bash
docling convert-remote report.pdf \
  --service-url https://docling.example.com --to md --output /tmp/
```

`convert-remote` reads the same `DOCLING_SERVICE_URL` / `DOCLING_SERVICE_API_KEY`
environment, or a `.env` file with `--dotenv` / `--env-file PATH`. It prints the
service address and its source before it sends documents. Run
`docling convert-remote --help` for all flags.

## Errors

The client raises typed exceptions from `docling.service_client` — e.g.
`ConversionError`, `ServiceUnavailableError`, `TaskTimeoutError`,
`UsageLimitExceededError`, `ResultExpiredError`. Catch
`DoclingServiceClientError` to handle any of them.

`submit_and_retrieve_each()` returns conversion errors with their input items.
If the input iterable itself raises an error, such as a failed manifest read,
the client raises that error to the caller and stops iteration. This applies
to both clients, with or without ordered results.
