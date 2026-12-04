# %% [markdown]
# Use the AssetFeed OCR model as a remote VLM in the Docling VLM pipeline.
#
# What this example does
# - Sends each page image to the AssetFeed OCR model through its
#   OpenAI-compatible chat completions endpoint.
# - Reads the text that the model returns as Markdown.
#
# Prerequisites
# - Install Docling (`pip install docling`). With `docling-slim`, add the
#   `format-pdf-docling` and `format-markdown` extras.
# - Create an API key at https://assetfeed.com/api-keys and set it in the
#   `ASSETFEED_API_KEY` environment variable. Free accounts get 100 credits a
#   month. See https://assetfeed.com/pricing. Requests paid for with free-plan credits may be stored for up to 24 months and used to train AssetFeed models (inference data policy: https://assetfeed.com/inference-data-policy).
# - Try the model in the browser first: https://assetfeed.com/models/ocr
#   (API reference: https://assetfeed.com/models/ocr/api).
#
# How to run
# - From the repo root: `python docs/examples/vlm_pipeline_assetfeed_ocr.py`.
#
# Notes
# - The endpoint is `https://api.assetfeed.com/api/v1/models/chat/completions`
#   and the model is `assetfeed/assetfeed-ocr-v1`.
# - A request has up to 8 images, each up to 15 MB. Docling sends one page
#   image per request.
# - The model returns the text in the image. It does not return a document
#   structure, so the converted document holds the text of each page.
# - Remote services are off by default in Docling. This example sets
#   `enable_remote_services=True`.

# %%

import os
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.pipeline_options_vlm_model import ResponseFormat
from docling.datamodel.stage_model_specs import VlmModelSpec
from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions, VlmEngineType
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline

ASSETFEED_URL = "https://api.assetfeed.com/api/v1/models/chat/completions"
ASSETFEED_MODEL = "assetfeed/assetfeed-ocr-v1"


def build_converter(api_key: str, url: str = ASSETFEED_URL) -> DocumentConverter:
    model_spec = VlmModelSpec(
        name="AssetFeed OCR",
        default_repo_id=ASSETFEED_MODEL,
        prompt="Read the text in this image.",
        response_format=ResponseFormat.MARKDOWN,
        supported_engines={VlmEngineType.API},
    )
    vlm_options = VlmConvertOptions(
        model_spec=model_spec,
        engine_options=ApiVlmEngineOptions(
            engine_type=VlmEngineType.API,
            url=url,
            headers={"Authorization": f"Bearer {api_key}"},
            params={"model": ASSETFEED_MODEL},
            timeout=120,
        ),
        scale=1.0,
    )
    pipeline_options = VlmPipelineOptions(
        vlm_options=vlm_options,
        enable_remote_services=True,  # Required for API engines
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                pipeline_cls=VlmPipeline,
            )
        }
    )


def main():
    api_key = os.environ.get("ASSETFEED_API_KEY")
    if not api_key:
        print("Set ASSETFEED_API_KEY to run this example. Skipping.")
        return

    data_folder = Path(__file__).parent / "../../tests/data"
    input_doc_path = data_folder / "pdf/sources/2305.03393v1-pg9.pdf"

    result = build_converter(api_key).convert(input_doc_path)
    print(result.document.export_to_markdown())


if __name__ == "__main__":
    main()
