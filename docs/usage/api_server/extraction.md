# Extraction endpoint

The API server can run [structured extraction](../extraction.md): you send documents and an extraction spec, and you get the extracted fields as JSON.

!!! info "Availability"
    The extraction endpoint needs a docling-serve version that has it, and the Ray compute engine. With the local and the RQ engine, the endpoint answers `501`. Extraction is asynchronous only: you submit a task, wait for it, and fetch the result.

## Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/extract/source/async` | POST | submit an extraction task |
| `/v1/status/poll/{task_id}` | GET | poll the task status |
| `/v1/status/ws/{task_id}` | WebSocket | subscribe to the status |
| `/v1/result/{task_id}` | GET | fetch the result |

The status and result endpoints are the same as for conversion. See [REST API](rest_api.md).

## Python client

The Python client does the submit, the wait, and the fetch in one call. It returns the same `DocumentExtractionResult` as the local `DocumentExtractor`.

```python
from docling.datamodel.extraction import ExtractionSpec
from docling.service_client import DoclingServiceClient

spec = ExtractionSpec(
    json_schema={
        "type": "object",
        "properties": {
            "bill_no": {"type": "string"},
            "total": {"type": "number"},
        },
        "required": ["bill_no", "total"],
    }
)

with DoclingServiceClient(url="http://localhost:5001", api_key="<YOUR_KEY>") as client:
    result = client.extract("https://example.com/invoice.pdf", spec=spec)
    for item in result.items:
        print(item.scope, item.extracted_data, item.validation_status)

    # Many sources: one task for each source, results in completion order.
    for result in client.extract_all(["a.pdf", "b.pdf"], spec=spec):
        print(result.input.file.name, result.status)
```

| Method | Use it for | Returns |
|---|---|---|
| `extract(source, spec=...)` | One file, URL, or stream | `DocumentExtractionResult`. Raises `ExtractionError` when the extraction fails, unless `raises_on_error=False` |
| `extract_all(sources, spec=...)` | Many sources | An iterator of `DocumentExtractionResult`. A source that fails gives a `failure` result and does not stop the iterator |
| `submit_extract(source, spec, target=..., callbacks=...)` | A job handle, a storage target, or callbacks | A job. `job.result()` gives the server response |

`AsyncDoclingServiceClient` has the same three methods.

Pass operational settings in `options`:

```python
from docling.service_client import ExtractDocumentsOptions

result = client.extract(
    "invoice.pdf",
    spec=spec,
    options=ExtractDocumentsOptions(extraction_preset="granite_vision_4_1"),
    page_range=(1, 2),
)
```

### Result target

`extract()` and `extract_all()` select the result target for you, as `convert()` does. The client asks for presigned URLs first and downloads the result file of each document. If the server rejects that target, the client asks for the result in the response body. A deployment that permits only one of the two targets thus works with no `target` argument.

`submit_extract()` with no `target` uses the same selection, but it does not download the files. Pass `target=InBodyTarget()` or `target=PresignedUrlTarget()` when your code needs one result type.

If the artifact storage is on a private network, set `artifact_url_allowlist` on the client. See [Artifact storage on a private network](rest_api.md#artifact-storage-on-a-private-network).

### Errors

When the server rejects a request, the client raises `ServiceError`. `status_code` is the HTTP status and `detail` is the server message. For a request validation error, `detail` has one `field: message` entry for each error:

```text
body.target.kind: Input should be 'presigned_url'
```

## Request

```sh
curl -X POST "http://localhost:5001/v1/extract/source/async" \
  -H "Content-Type: application/json" \
  -H "X-Api-Key: <YOUR_KEY>" \
  -d '{
    "extraction_spec": {
      "json_schema": {
        "type": "object",
        "properties": {
          "bill_no": {"type": "string"},
          "total": {"type": "number"}
        },
        "required": ["bill_no", "total"]
      },
      "instructions": "Use the gross total."
    },
    "sources": [{"kind": "http", "url": "https://example.com/invoice.pdf"}],
    "options": {"extraction_preset": "nuextract_2b"},
    "target": {"kind": "inbody"}
  }'
```

The response is the task status:

```json
{"task_id": "<task_id>", "task_type": "extract", "task_status": "pending"}
```

### Request fields

| Field | Required | Content |
|---|---|---|
| `extraction_spec` | Yes | What to extract. See below |
| `sources` | Yes | One or more documents |
| `options` | No | Operational settings. Each field has a default |
| `target` | No | Where the result goes. See [Targets](#targets) |
| `callbacks` | No | URLs that get progress events. See [Callbacks](#callbacks) |

### `extraction_spec`

At least one of `json_schema` and `native_template` is necessary. See [The extraction spec](../extraction.md#the-extraction-spec) for the full description and examples.

| Field | Type | Content |
|---|---|---|
| `json_schema` | object | A JSON Schema (Draft 2020-12). The server validates the model output against it. With no `native_template`, the server also builds the model input from it |
| `native_template` | object | Replaces the model input with a template in the native format of the model, for example `{"bill_no": "verbatim-string"}`. NuExtract presets only. The operator must permit it |
| `instructions` | string | Free text that the server adds to the prompt. The operator can turn it off or limit its length |

### `sources`

| `kind` | Fields |
|---|---|
| `http` | `url`, and optional `headers` |
| `file` | `base64_string`, `filename` |
| A connector, for example `s3` | The coordinates and credentials of the connector |

The server limits the number of sources in one request. The Python client sends one task for each source in `extract_all()`.

### `options`

| Field | Values | Default | Content |
|---|---|---|---|
| `extraction_preset` | A preset name, or `default` | `default` | The extraction model. The operator defines the permitted presets |
| `extraction_custom_config` | object | none | A custom model configuration. Only when the operator permits it |
| `extraction_output_mode` | `prompt_only`, `schema_constrained` | `prompt_only` | `schema_constrained` makes the inference server force the answer to obey `json_schema`. It needs a `json_schema` and a configuration that the operator authorized |
| `extraction_input_channels` | `auto`, `image`, `text`, `image_and_text` | `auto` | What the model gets for each page |
| `page_range` | `[first, last]` | all pages | The pages to process. The numbers start at 1 |
| `extraction_raw_text` | `on_failure`, `always` | `on_failure` | When the result has the raw model answer |

### Checks before the task starts

The server checks the request before it queues the task. A request that fails a check gets `422` and no task. The server checks:

- the spec: at least one of the two schema fields, and the size, the number of keys, and the depth of the schema;
- the operator policy: `native_template`, `instructions`, the preset, the source kinds, and the target kind;
- the model: for example a `native_template` with a preset that has no template format;
- the result version that the client accepts.

The operator settings are in the [docling-serve configuration reference](https://github.com/docling-project/docling-serve/blob/main/docs/configuration.md).

## Result

Poll `/v1/status/poll/{task_id}` until `task_status` is `success` or `failure`. Then fetch `/v1/result/{task_id}`.

With the `inbody` target, the result is:

```json
{
  "version": "1.0.0",
  "documents": [
    {
      "version": "1.0.0",
      "source_index": 0,
      "source_uri": "https://example.com/invoice.pdf",
      "filename": "invoice.pdf",
      "status": "success",
      "errors": [],
      "items": [
        {
          "scope": {"kind": "page", "page_no": 1},
          "extracted_data": {"bill_no": "A-1024", "total": 118.5},
          "validation_status": "passed",
          "errors": [],
          "raw_text": null,
          "inference_metadata": {
            "generation_time": 1.84,
            "input_tokens": 1520,
            "output_tokens": 24,
            "stop_reason": "end_of_sequence"
          }
        }
      ]
    }
  ],
  "num_converted": 1,
  "num_succeeded": 1,
  "num_partially_succeeded": 0,
  "num_failed": 0,
  "processing_time": 2.31
}
```

### Document fields

| Field | Content |
|---|---|
| `version` | The version of the result schema |
| `source_index` | The position of the source in the request |
| `source_uri` | The document. A connector source can give many documents for one `source_index` |
| `filename` | The file name of the document |
| `status` | `success`, `partial_success`, `skipped`, or `failure` |
| `errors` | The errors of the document |
| `items` | The result items, in order |

### Item fields

| Field | Content |
|---|---|
| `scope` | `{"kind": "page", "page_no": N}` for a paginated source, or `{"kind": "document"}`. `page_no` is the page number in the source and starts at 1 |
| `extracted_data` | The extracted JSON object, or `null` |
| `validation_status` | `passed`, `failed`, `not_requested` (no `json_schema`), or `not_run` (the model call or the parsing failed) |
| `errors` | The errors of this item |
| `raw_text` | The raw model answer. By default only for an item that failed. See `extraction_raw_text` |
| `inference_metadata` | `input_tokens`, `output_tokens`, `generation_time`, and `stop_reason` of the model call. A token count is `null` when the engine does not report it |

A client must ignore fields that it does not know. New optional fields can appear in a later minor version.

## Targets

| `target.kind` | The result of `/v1/result/{task_id}` |
|---|---|
| `inbody` | The documents and their items, as shown above |
| `presigned_url` | For each document, a download URL of its result file. Needs artifact storage on the server |
| A storage target (`s3`, `azure_blob`, `google_cloud_storage`, `google_drive`) | Only the counts. The server writes the result files to the storage |

The operator defines the permitted targets. Database and vector targets are not supported for extraction.

### The result file

For the `presigned_url` and the storage targets, the server writes one JSON file for each document: `<name>.extraction.json`. Its content is one document object, with the same fields as an entry of `documents` in the in-body result.

The `presigned_url` result lists the file as an artifact of the type `extraction`:

```json
{
  "documents": [
    {
      "source_index": 0,
      "source_uri": "https://example.com/invoice.pdf",
      "filename": "invoice.pdf",
      "status": "success",
      "errors": [],
      "artifacts": [
        {
          "artifact_type": "extraction",
          "mime_type": "application/json",
          "uri": "https://storage.example.com/.../invoice.extraction.json?signature=..."
        }
      ]
    }
  ],
  "num_converted": 1,
  "num_succeeded": 1,
  "num_failed": 0,
  "processing_time": 2.31
}
```

## Result version

The result schema has a version, independent of the `DoclingDocument` version. A client states the newest version that it can read in a request header:

```sh
-H "Accept-Docling-Extraction-Version: 1.0.0"
```

| The request has | The server does |
|---|---|
| No header | Returns its latest version |
| A version older than the server version | Converts the result to that version, in the response body and in the result files |
| A version newer than the server version | Returns its own version |
| A value that is not a version, or a version that the server cannot produce | Answers `422` |
| A request whose result cannot be expressed in the accepted version | Answers `422` and does not start the task |

The Python client sends the header automatically, with the version that it was built for. Send the header from your own client too, so that a server upgrade does not change the result that you get.

## Callbacks

A task can send progress events to your service. Add `callbacks` to the request:

```json
"callbacks": [
  {"url": "https://my-service.example.com/docling-events", "headers": {"Authorization": "Bearer <TOKEN>"}}
]
```

The server sends each event as a POST with the task id and a `progress` object. The events are `set_num_docs`, `document_completed`, `update_processed`, and `task_completed`.

For an extraction task, the `document_completed` event reports the model usage of the document:

```json
{
  "task_id": "<task_id>",
  "progress": {
    "kind": "document_completed",
    "document": {
      "source": "https://example.com/invoice.pdf",
      "status": "success",
      "model_usage": [
        {
          "step": "extraction",
          "model": "nuextract_2b",
          "num_predictions": 12,
          "num_failed_predictions": 1,
          "input_tokens": 18450,
          "output_tokens": 2310
        }
      ]
    },
    "total_processed": 1,
    "total_docs": 1
  }
}
```

| Field | Content |
|---|---|
| `step` | The model step. For extraction it is `extraction`. Ignore a step that you do not know: later versions can add steps |
| `model` | The name of the model that the server selected |
| `num_predictions` | The number of model calls for the document. For a paginated source, it is one for each processed page |
| `num_failed_predictions` | The calls with no data, with an error, or with a failed validation. They are included in `num_predictions` |
| `input_tokens`, `output_tokens` | The sum over the calls. `null` when the engine does not report the count |

The server tries to deliver each event a small number of times and then drops it. If you need exact numbers, read the task result: each item has the same token counts in `inference_metadata`.
