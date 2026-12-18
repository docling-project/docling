# Structured extraction

Structured extraction reads selected fields from a document and returns them as JSON objects. Conversion gives you the full `DoclingDocument`; extraction gives you only the data that you ask for, for example the number and the total of an invoice.

You describe the data with an `ExtractionSpec`. Docling sends each page (or the full document) to an extraction model and returns one result item for each model answer.

!!! note
    Extraction uses a vision-language model. Install the formats and the engine that you use:

    ```sh
    pip install "docling-slim[extract-core,format-pdf,models-vlm-inline]"
    ```

There are two ways to run an extraction:

| You want to… | Use |
|---|---|
| Run the model in your Python process | `DocumentExtractor` (this page) |
| Send the documents to a Docling API server | the [extraction endpoint](api_server/extraction.md) and the Python client |

Both ways use the same `ExtractionSpec` and return the same result items.

## Quick start

```python
from pydantic import BaseModel

from docling.datamodel.extraction import ExtractionSpec
from docling.document_extractor import DocumentExtractor


class Invoice(BaseModel):
    bill_no: str
    total: float


extractor = DocumentExtractor()
spec = ExtractionSpec.from_pydantic(Invoice)

result = extractor.extract(source="invoice.pdf", spec=spec)
for item in result.items:
    print(item.scope, item.extracted_data, item.validation_status)
```

`extract_all(source=[...], spec=spec, raises_on_error=False)` returns one result for each source.

## The extraction spec

An `ExtractionSpec` has three fields. At least one of `json_schema` and `native_template` is necessary.

| Field | Type | Role |
|---|---|---|
| `json_schema` | object | A JSON Schema (Draft 2020-12). It is the contract: Docling validates the model output against it. Without a `native_template`, Docling also builds the model input from it |
| `native_template` | object | Optional. Replaces the model input with a template in the native format of the model. It does not change the validation |
| `instructions` | string | Optional. Free text that Docling adds to the prompt |

The two schema fields give three combinations:

| The spec has | The model gets | The output is validated |
|---|---|---|
| `json_schema` | The converted schema | Against `json_schema` |
| `json_schema` and `native_template` | `native_template`, as is | Against `json_schema` |
| `native_template` | `native_template`, as is | Not validated |

### A JSON schema

Use this in most cases. The schema is the only input, and each result item tells you if the output obeys it.

```python
spec = ExtractionSpec(
    json_schema={
        "type": "object",
        "properties": {
            "bill_no": {"type": "string"},
            "total": {"type": "number"},
        },
        "required": ["bill_no", "total"],
    },
    instructions="Use the gross total.",
)
```

`ExtractionSpec.from_pydantic(Invoice)` builds the same spec from a Pydantic model. It uses `Invoice.model_json_schema()`. Python validators of the model do not run.

### A JSON schema and a native template

Some models have a template format with types that a JSON Schema cannot express. NuExtract, for example, has `verbatim-string` for text that the model must copy exactly. Add a `native_template` to control the model input, and keep the `json_schema` for the validation.

```python
spec = ExtractionSpec(
    json_schema={
        "type": "object",
        "properties": {
            "bill_no": {"type": "string"},
            "total": {"type": "number"},
        },
        "required": ["bill_no", "total"],
    },
    native_template={"bill_no": "verbatim-string", "total": "number"},
)
```

Docling does not check that the template and the schema agree. If they do not agree, the items get `validation_status="failed"`.

### A native template only

The template goes to the model as is, and the output is not validated. Each item has `validation_status="not_requested"`.

```python
spec = ExtractionSpec(
    native_template={"bill_no": "verbatim-string", "total": "number"}
)
```

### Which input does a model accept?

| Preset | `json_schema` | `native_template` |
|---|---|---|
| `nuextract_2b` (default), `nuextract_3` | Converted to a NuExtract template | Accepted |
| `granite_vision_4_1`, `lift` | Added to the prompt as text | Rejected: the model has no template format |

The conversion to a NuExtract template supports objects, arrays of one type, scalar types, string enums, `const`, and nullable types. Annotations and constraints (`description`, `required`, `minimum`, `pattern`) do not go to the model, but they stay in the validation. A schema with no equivalent, for example a `oneOf` between two object shapes, is rejected before the model runs. The error tells you to add a `native_template`.

## The result

`extract()` returns a `DocumentExtractionResult`.

| Field | Content |
|---|---|
| `input` | The input document |
| `status` | `success`, `partial_success`, or `failure` |
| `errors` | The errors of the document |
| `items` | One `ExtractionItem` for each model answer, in order |

Each `ExtractionItem` has these fields:

| Field | Content |
|---|---|
| `scope` | The part of the document that the item is for: `{"kind": "page", "page_no": 3}` or `{"kind": "document"}` |
| `extracted_data` | The extracted JSON object. `None` when the model output is not valid JSON |
| `validation_status` | `passed`, `failed`, `not_requested` (no `json_schema`), or `not_run` (the model call or the parsing failed) |
| `errors` | The errors of this item |
| `raw_text` | The text that the model returned |
| `inference_metadata` | Data about the model call: `input_tokens`, `output_tokens`, `generation_time`, `stop_reason`. The token counts are `None` when the engine does not report them |

A paginated input (PDF, image) gives one item for each selected page, with a page scope. `page_no` is the page number in the source, and it starts at 1. An input with no pages (DOCX, HTML, Markdown) gives one item with a document scope.

A model frequently writes `null` for a value that the input does not have. Docling accepts such a `null` where the schema does not permit it:

- For a property that expects an array, `null` becomes an empty array.
- In an array, a `null` element is removed.
- For other properties, the property is removed. If the schema lists the property in `required`, the item fails the validation.

A `null` that the schema permits stays in `extracted_data`. `raw_text` always has the model output without changes.

Docling does not repair or change other values that fail the validation. The item gets `validation_status="failed"`, and `extracted_data` is `None`.

## Models and engines

Select the model with a preset:

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.extraction_options import ExtractionVlmOptions
from docling.datamodel.pipeline_options import VlmExtractionPipelineOptions
from docling.document_extractor import DocumentExtractor, ExtractionFormatOption
from docling.pipeline.extraction_vlm_pipeline import ExtractionVlmPipeline

pipeline_options = VlmExtractionPipelineOptions(
    vlm_options=ExtractionVlmOptions.from_preset("granite_vision_4_1")
)
extractor = DocumentExtractor(
    extraction_format_options={
        InputFormat.PDF: ExtractionFormatOption(
            pipeline_cls=ExtractionVlmPipeline, pipeline_options=pipeline_options
        ),
    }
)
```

| Preset | Input channels | Engines |
|---|---|---|
| `nuextract_2b` (default) | Image, text | Transformers, API |
| `nuextract_3` | Image, text | Transformers, vLLM API |
| `granite_vision_4_1` | Image | Transformers, API |
| `lift` | Image, text | Transformers, vLLM API |

An API engine sends the pages to a remote endpoint. It needs `enable_remote_services=True` and an `ApiVlmEngineOptions` endpoint.

### Output mode

`output_mode` is a field of `ExtractionVlmOptions`.

| `output_mode` | Behavior |
|---|---|
| `prompt_only` (default) | The model gets the schema or the template in the prompt. Docling validates the answer |
| `schema_constrained` | The inference server also forces the answer to obey `json_schema`. It needs a `json_schema` and a vLLM API engine |

Docling validates the answer against `json_schema` in the two modes.

## Formats and input channels

| Format | What the model gets |
|---|---|
| PDF, image | Page images |
| DOCX, HTML, Markdown | Text |
| DCLX | Text, and page images when the archive has them |

`VlmExtractionPipelineOptions.input_channels` selects `AUTO` (default), `IMAGE`, `TEXT`, or `IMAGE_AND_TEXT`. `AUTO` uses images when the source and the model support them, and text if not. A channel that the source or the model does not support is rejected.

## Use the API server

The Python client for the [Docling API server](api_server/index.md) has the same interface:

```python
from docling.service_client import DoclingServiceClient

with DoclingServiceClient(url="http://localhost:5001") as client:
    result = client.extract("https://example.com/invoice.pdf", spec=spec)
    for item in result.items:
        print(item.scope, item.extracted_data, item.validation_status)
```

See [Extraction endpoint](api_server/extraction.md) for the request, the result, the targets, and the callbacks.

## The older `template` argument

`DocumentExtractor.extract(template=...)` still works and gives a deprecation warning. It returns the older `ExtractionResult` with `pages`. It is not the same input as `ExtractionSpec.native_template`. Use `spec=` in new code.

## Examples

- [Information extraction notebook](../examples/extraction.ipynb)
- [Extraction with the service client](../examples/service_client/extract.py)
