## Model prefetching and offline usage

By default, models are downloaded automatically upon first usage. If you would prefer
to explicitly prefetch them for offline use (e.g. in air-gapped environments) you can do
that as follows:

**Step 1: Prefetch the models**

Use the `docling-tools models download` utility:

```sh
$ docling-tools models download
Downloading layout model...
Downloading tableformer model...
Downloading form field classifier model...
Downloading picture classifier model...
Downloading code formula model...
Downloading rapidocr torch ch models...
Downloading rapidocr onnxruntime ch models...
Models downloaded into $HOME/.cache/docling/models.
```

To prefetch EasyOCR recognition models for specific languages, repeat
`--easyocr-lang` with the same values used by `EasyOcrOptions.lang` -- EasyOCR's own codes, or
BCP-47 tags behind the `iso:` prefix:

```sh
$ docling-tools models download easyocr --easyocr-lang iso:zh-Hans --easyocr-lang ja
```

To prefetch an OpenAI-format Whisper checkpoint for native ASR, select its model
name. The file is stored directly in the output directory, so the directory can
be copied to an artifact store and used with `--artifacts-path`:

```sh
docling-tools models download whisper_tiny --output-dir /models
docling --asr-model whisper_tiny_native --artifacts-path /models audio.wav
```

The native Distil-Whisper presets work the same way. Their OpenAI-format
checkpoints come from Hugging Face and are stored in the output directory in the
Hugging Face cache layout:

```sh
docling-tools models download whisper_distil_small_en --output-dir /models
docling --asr-model whisper_distil_small_en_native --artifacts-path /models audio.wav
```

The WhisperS2T presets use their `--asr-model` names. Each one downloads its
CTranslate2 model in `float16` (for CUDA) and `float32` (for CPU), plus the
small word-alignment model that word timestamps use if the preset needs one,
into the output directory in the Hugging Face cache layout:

```sh
docling-tools models download whisper_small_en_s2t --output-dir /models
docling --asr-model whisper_small_en_s2t --artifacts-path /models audio.wav
```

`docling-tools models download --all` does not include ASR models. Add `--asr`
to prefetch all native Whisper model sizes, English-only variants, and
Distil-Whisper presets:

```sh
docling-tools models download --all --asr --output-dir /models
```

This requires the `audio` extra and downloads OpenAI-format checkpoints. It does
not prefetch Transformers-format, MLX, `mlx-audio`, or WhisperS2T models. Prefetch a
WhisperS2T preset by its name, as shown above.

Alternatively, models can be programmatically downloaded using `docling.utils.model_downloader.download_models()`.

Also, you can use `download-hf-repo` parameter to download arbitrary models from HuggingFace by specifying repo id:

```sh
$ docling-tools models download-hf-repo ds4sd/SmolDocling-256M-preview
Downloading ds4sd/SmolDocling-256M-preview model from HuggingFace...
```

**Step 2: Use the prefetched models**

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

artifacts_path = "/local/path/to/models"

pipeline_options = PdfPipelineOptions(artifacts_path=artifacts_path)
doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

Or using the CLI:

```sh
docling --artifacts-path="/local/path/to/models" FILE
```

Or using the `DOCLING_ARTIFACTS_PATH` environment variable:

```sh
export DOCLING_ARTIFACTS_PATH="/local/path/to/models"
python my_docling_script.py
```

## Using remote services

The main purpose of Docling is to run local models which are not sharing any user data with remote services.
Anyhow, there are valid use cases for processing part of the pipeline using remote services, for example invoking OCR engines from cloud vendors or the usage of hosted LLMs.

In Docling we decided to allow such models, but we require the user to explicitly opt in to communicating with external services.

```py
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions(enable_remote_services=True)
doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

When the value `enable_remote_services=True` is not set, the system will raise an exception `OperationNotAllowed()`.

_Note: This option is only related to the system sending user data to remote services. Control of pulling data (e.g. model weights) follows the logic described in [Model prefetching and offline usage](#model-prefetching-and-offline-usage)._

### List of remote model services

The options in this list require the explicit `enable_remote_services=True` when processing the documents.

- `PictureDescriptionApiOptions`: Using vision models via API calls.
- `KserveV2OcrOptions`: OCR on a KServe v2 inference server (e.g. Triton).
- `ApiKserveV2ObjectDetectionEngineOptions`: Object-detection layout models served by a KServe v2 inference server, set as the layout `engine_options`.
- `ApiKserveV2ImageClassificationEngineOptions`: Picture classification served by a KServe v2 inference server, set as the classifier `engine_options`.
- `ApiVlmEngineOptions`: VLM stages (VLM conversion, code/formula enrichment, picture description) calling an OpenAI-compatible API, set as the stage `engine_options`.
- `ApiVlmOptions`: VLM pipeline models calling an OpenAI-compatible API.


## Adjust pipeline features

The example file [custom_convert.py](../examples/custom_convert.py) contains multiple ways
one can adjust the conversion pipeline and features.

### Page backend lifetime and page images

Page backends are temporary conversion resources. The internal pipeline attribute
`keep_backend` preserves them for processing stages that still need them, such as
enrichment. It is not a `PipelineOptions` field and does not keep backends available
after conversion. Final pipeline cleanup unloads remaining page backends, clears
their references, and unloads the input document backend before returning the
conversion result. Do not use the private `page._backend` to render images after
conversion.

The threaded `StandardPdfPipeline` releases page backends after page assembly when
`keep_backend` is false. Enrichments that require backends keep them until final
cleanup. This early release reduces memory use, but does not guarantee constant
memory usage: retained backends, requested images, and the converted document can
grow with the number of pages.

To use page images after PDF conversion, set `generate_page_images=True` and choose
`images_scale` before converting:

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions(generate_page_images=True, images_scale=2.0)
converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
result = converter.convert("document.pdf")
for page_no, page in result.document.pages.items():
    if page.image is not None:
        page.image.pil_image.save(f"page-{page_no}.png")
```

`images_scale=1.0` corresponds to 72 DPI; `2.0` produces 144 DPI page images.
These are images generated during conversion. They do not provide later rendering
at arbitrary resolutions. To request another resolution, convert the source again
with a different `images_scale`. See the [figure export example](../examples/export_figures.py)
for page and element image export.

### Extract native PDF form fields

Set `PdfPipelineOptions(extract_form_fields=True)` (CLI: `--extract-form-fields`)
to convert native PDF widgets (AcroForm) into format-neutral `FieldItem` objects
with fillable `FieldValueItem` children. Each field key comes from printed text
associated with its widget by page geometry. The key can be text inside or
beside the widget's cell, or a paragraph that contains the widget. Checkbox and
radio option text becomes an option key. A shared prompt introduces several
options and stays as ordinary text. Additional context becomes a field hint.
A widget inside a detected table goes into its table cell instead (a rich table
cell holding the field). Its key comes only from text printed in that same
cell; the table's row and column headers already carry the association.
Text used as a field key leaves the body text; a section header or formula
used as a key stays inside the key, as a field heading or a formula. PDF field
names are not used as keys.

Fields keep the native order of their widgets. Page geometry places them
among the text printed around them: the reading-order model orders the text
only, never the widgets. Fields outside a detected form region go in field
regions of their own between the page's other elements, one region per run
of consecutive fields.

Here, **key** means text that names one or more field values, and **hint** means
extra context. **Layout label** means an element class (`DocItemLabel`).
**Caption** means a document caption associated with a picture, table, code
block, or form; it does not mean a field key or hint.

The docling-parse backend supplies the widgets. Scanned or flattened forms,
backends without page widgets and full-page OCR produce no field items; table
cells need `do_table_structure=True`. Raw widget metadata is not stored in the
`DoclingDocument`; keep parsed pages with `generate_parsed_pages=True` when
that PDF-specific data is needed. Field items are not supported by the DocTags
export.

By default (`form_field_keying="classifier"`), a small gradient-boosted tree
model chooses the keys of widgets outside detected tables. The model scores
geometric key candidates together with candidates
built from the page's words: a part of a text line (for example, "Name" and
"Date of birth" on the line "Name ____ Date of birth ____"), up to three stacked
lines, a caption along the widget's row, or a header above it in its column.
Each widget takes its best candidate. The model file holds the trees as arrays,
and numpy evaluates them on the CPU. The model is downloaded from Hugging Face
(`docling-project/docling-form-field-classifier`, at a pinned revision) the
first time, or read from `artifacts_path` after `docling-tools models download
form_field_classifier` (part of the default download). With `form_field_keying="geometric"` (Python API
only), an integer program chooses the keys over the geometric candidates alone,
with no model. Widgets in detected tables keep the keys of
their own cells. A page without word cells uses the integer program, and so
does a page above the classifier's size limits (far more words, text lines or
candidate keys than real forms have), with a warning in the log. The model
file is checked when the pipeline starts: an `artifacts_path` downloaded with an
older Docling version does not have it, so download `form_field_classifier`
into it or use `form_field_keying="geometric"`. A text line leaves the body only
when the keys use all of its words; a line that is only partly a key stays in
the body, and so does a line from OCR.

### Image resolution and scale

Page coordinates use 72 points per inch. For image inputs, embedded DPI metadata
determines the physical page size; missing DPI, `(1, 1)` DPI and `(0, 0)` DPI are treated as 72 DPI.
Rendering at scale `n` produces `n` pixels per document point.

### Control PDF table extraction options

You can control if table structure recognition should map the recognized structure back to PDF cells (default) or use text cells from the structure prediction itself.
This can improve output quality if you find that multiple columns in extracted tables are erroneously merged into one.


```python
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions

pipeline_options = PdfPipelineOptions(do_table_structure=True)
pipeline_options.table_structure_options.do_cell_matching = False  # uses text cells predicted from table structure model

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

Since docling 1.16.0: You can control which TableFormer mode you want to use. Choose between `TableFormerMode.FAST` (faster but less accurate) and `TableFormerMode.ACCURATE` (default) to receive better quality with difficult table structures.

```python
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode

pipeline_options = PdfPipelineOptions(do_table_structure=True)
pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE  # use more accurate TableFormer model

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```


### Use visible PDF rules for reading order

For PDFs whose columns or horizontal bands are separated by visible rules, the
rule-based reading-order stage can use those rules as additional structural
signals. This is enabled by default. Disable it when needed:

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions(use_reading_order_separators=False)
doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

The option uses visible vector geometry exposed by the PDF backend. Separator
geometry affects ordering only and is not added to the resulting document.

The same option is available from the CLI. Use `--no-reading-order-separators`
to disable it. `--output-file` selects an exact destination when converting one
input to one output format:

```bash
uv run docling convert --from pdf --to dclx \
  --output-file ./Elsevier-with-separators.dclx \
  ./Elsevier.pdf

uv run docling convert --from pdf --to dclx \
  --no-reading-order-separators \
  --output-file ./Elsevier-without-separators.dclx \
  ./Elsevier.pdf
```


### Control PDF parser threads

The PDF parser and the model pipeline use separate thread settings.
`PdfPipelineOptions.accelerator_options.num_threads` controls CPU threads for
model inference, while `ThreadedDoclingParseBackendOptions.parser_threads`
controls the docling-parse backend.

For the standard PDF pipeline, configure parser threads on `PdfFormatOption`:

```python
from docling.datamodel.backend_options import ThreadedDoclingParseBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions()

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options,
            backend_options=ThreadedDoclingParseBackendOptions(parser_threads=8),
        )
    }
)
```

The equivalent CLI option is independent of `--num-threads`:

```sh
docling --pipeline native --from pdf --parser-threads 8 FILE
```

### Set a PDF conversion timeout

Set `document_timeout` on the pipeline options to limit PDF processing time.
With the threaded docling-parse backend, the standard PDF pipeline cancels
queued pages and discards unread results when it detects the timeout. The native
and VLM pipelines stop consuming pages and cancel pending work during teardown.
Teardown waits for already-claimed parser pages to finish, so conversion can
return after the configured timeout.

### Extract the native content of a PDF

`NativePdfPipeline` uses docling-parse alone: one text item per native text cell
and one picture per embedded bitmap, without layout, OCR or table models.

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import NativePdfPipelineOptions
from docling.document_converter import DocumentConverter, NativePdfFormatOption

pipeline_options = NativePdfPipelineOptions()
pipeline_options.generate_page_images = True
pipeline_options.images_scale = 2.0

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: NativePdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

Set `generate_page_images=False` to skip rendering. `parser_threads` configures
docling-parse independently of model-inference `accelerator_options.num_threads`.

```sh
docling --pipeline native --from pdf FILE
docling --pipeline native --from pdf --parser-threads 8 FILE
```

If the backend ends before returning all requested pages, the native pipeline
logs a warning and records an error for each missing page. If any pages were
converted, the result is `PARTIAL_SUCCESS`. If none were converted, the result
is `FAILURE`. If `document_timeout` stops the conversion, each page that was not
converted gets a `TIMEOUT` error. Use `--fail-on partial` to make the CLI exit
with code 1 for a partial conversion.


### Keep the original characters in PDF text

By default, the docling-parse backend normalizes some Unicode characters in the
extracted text. For example, dash and minus variants become `-`, so
`pages 3–5` becomes `pages 3-5`. The `do_char_normalization` backend option
controls this step (it is passed to docling-parse
`DecodeConfig.do_char_normalization`). Set it to `False` to keep the characters
as the PDF encodes them:

```python
from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            backend_options=PdfBackendOptions(do_char_normalization=False)
        )
    }
)
```

The option applies only to the docling-parse backend. Some characters can still
be normalized when the option is off; see the docling-parse documentation for
the exact set.

### Recover PDF heading levels

The layout model marks section headers but not how deep they sit, so by default every heading in a
PDF comes out at level 1. Docling can infer the levels from the PDF bookmarks, from outline
numbering and from the heading's font styling:

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    HeadingHierarchyOptions,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions()
pipeline_options.heading_hierarchy_options = HeadingHierarchyOptions(enabled=True)

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

See [PDF heading levels](./heading_levels.md) for the signals, their precedence and all options.

### Recover superscript and subscript in PDFs

A PDF draws superscript and subscript text as smaller glyphs moved off the baseline, so by
default "E = mc²" comes out as "E = mc 2". Docling can mark these runs with
`formatting.script`, which the HTML export renders as `<sup>` and `<sub>`:

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    ScriptPositionOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions()
pipeline_options.script_position_options = ScriptPositionOptions(enabled=True)

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

A text item holding superscript or subscript text keeps its place, and its text moves into
an inline group of runs that the item holds.

The runs keep a space beside a script only where the PDF shows a gap, so that "On the 21 st of
June" becomes `21<sup>st</sup> of June`. Markdown and plain text have no script marks, so they
give "21st of June".


### Use embedded PDF images for picture items

The standard PDF pipeline normally creates `PictureItem` images by cropping
the corresponding region from the rendered page. For PDF files, enable
`PdfPipelineOptions(use_embedded_picture_images=True)` to use the embedded
PDF image directly when the picture region contains one safe image object.
The extracted image keeps its native pixel dimensions.

Docling uses the rendered crop as a fallback when the region contains multiple
images, text, vector shapes, masks, or other content, or when the embedded
image cannot be matched safely. This option affects picture images only. It
does not change page images or the image used by the layout model.

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions(
    generate_picture_images=True,
    use_embedded_picture_images=True,
)

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
result = doc_converter.convert("document.pdf")
```

The equivalent CLI option is:

```sh
docling convert document.pdf --use-embedded-picture-images
```

### Merge tables that continue across pages

Tables are detected one page at a time, so by default a table that runs over a page break comes
out as one table per page. Docling can join the fragments into one table:

```python
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableContinuationOptions,
)

pipeline_options = PdfPipelineOptions()
pipeline_options.table_continuation_options = TableContinuationOptions(enabled=True)
```

On the command line, use `--table-continuation`.

A table is joined to the table right before it when the two are on consecutive pages with
nothing in between, have the same number of columns, and the left edges of their columns line up
(within `max_column_shift`, a fraction of the page width). A continuation with its own caption is
kept apart, unless the caption says it is continued. In the merged table:

- a header that repeats on each page is kept once, and rows that table structure wrongly flagged
  as headers at the top of a page are cleared;
- a record that the page break cut in two is joined back into one row (`repair_split_rows`);
- `prov` has one entry per page, and every cell keeps its bounding box in the coordinates of its
  own page.

The DocLang export writes the merged table as one threaded `<table>` fragment per page.

The step works only from layout and is deliberately conservative. A pair that fails any check
stays as two tables, exactly as without the option. It does not merge:

- fragments with body content between them in reading order, such as a paragraph or a picture
  (page headers and footers do not count);
- fragments on pages that are not consecutive;
- fragments whose column count differs, for example when table structure merged or split a
  column on one page, or whose columns are shifted (a different page layout or a rotated table);
- a continuation with a caption of its own that does not say it is continued;
- a continuation with rich cells or other nested content;
- a continuation that starts with a header of its own: a filled header row with text over every
  column where the first table has only numbers, which does not repeat the first table's header.

Two different tables that share a column grid can still be joined when nothing sets them apart, for
example when the first table has no column of numbers, or when table structure missed the header of
the second. A merged table also keeps rows that subtotal a page, such as "Carried forward" and
"Brought forward", so leave those out before you sum a column.

To see why a pair was or was not merged, enable debug logging for
`docling.models.stages.table_continuation`: each candidate pair is logged with its reason.
`TableContinuationModel(options).merge_continued_tables(document)` also returns these decisions,
and works on an already converted `DoclingDocument`.

### PowerPoint and Excel charts

A chart on a PowerPoint slide or an Excel sheet becomes a picture classified by
its kind, with the data it plots in the picture's `meta.tabular_chart` and its
title as the caption. The first column of the data holds the categories, under the title of
the category axis, and each series gets a column. Dates on the category axis
are written as ISO 8601 dates, such as `2012-01-01`.

A combination chart, such as columns with a line on a secondary axis, gets one
classification prediction per chart type. The back-most plot comes first, so
it stays the main prediction, and the series of every plot are in the data:

```python
from docling.document_converter import DocumentConverter

deck = DocumentConverter().convert("deck.pptx").document
for picture in deck.pictures:
    if picture.meta is not None and picture.meta.classification is not None:
        kinds = [p.class_name for p in picture.meta.classification.predictions]
        print(kinds)  # for example ['bar_chart', 'line_chart']
```

The picture itself is empty unless you set `render_chart_images=True` in
`MsPowerpointBackendOptions` or `MsExcelBackendOptions`. That draws each chart
with LibreOffice.

The chart types that Office 2016 added (waterfall, treemap, sunburst, funnel,
Pareto, histogram, and box and whisker) also become classified pictures on a
PowerPoint slide. Their data is the data that the chart is drawn from, as the
file stores it. Each level of a treemap or sunburst gets a category column, outer
level first. A histogram has no categories, so its data has only the value
column. Office calculates histogram bins, quartiles and Pareto percentages each
time it draws the chart, and the file does not store them, so they are not in
the data. The picture shows the image that PowerPoint stores for these charts,
when the file has one. LibreOffice does not draw them, so `render_chart_images`
has no effect on them.

### Apple iWork options

Pages (`.pages`), Numbers (`.numbers`) and Keynote (`.key`) share their
options, since they share their container.

In a Pages document, headers, footers and footnotes go into the `furniture`
content layer and comments into `notes`. In a Keynote presentation, each slide
becomes a chapter group holding what is on it, and the presenter notes and
comments of that slide go into `notes` under it. In a Numbers spreadsheet, each
sheet becomes a page and a sheet group, and the sticky notes on it and the
comments on its cells go into `notes`. Either way those layers stay out of the
reading order by default; to include them in an export, pass the extra layers
explicitly (this applies to any `DoclingDocument`, not just these):

```python
from docling_core.types.doc import ContentLayer
from docling.document_converter import DocumentConverter

converter = DocumentConverter()

# Pages: headers, footers and footnotes are furniture, comments are notes.
report = converter.convert("report.pages").document
print(report.export_to_markdown(
    included_content_layers={
        ContentLayer.BODY,
        ContentLayer.FURNITURE,
        ContentLayer.NOTES,
    }
))

# Keynote: the presenter notes and comments of each slide are notes.
deck = converter.convert("deck.key").document
print(deck.export_to_markdown(
    included_content_layers={ContentLayer.BODY, ContentLayer.NOTES}
))

# Numbers: the sticky notes and the cell comments of each sheet are notes.
budget = converter.convert("budget.numbers").document
print(budget.export_to_markdown(
    included_content_layers={ContentLayer.BODY, ContentLayer.NOTES}
))
```

A chart on a Keynote slide or a Numbers sheet becomes a picture classified by
its kind, with the data it plots in the picture's `meta.tabular_chart` and its
title as the caption, which is the shape the PowerPoint backend gives a chart. Neither app keeps
a picture of a chart, so the picture itself is empty unless you opt in to
`render_chart_images`. That rebuilds each chart from its data as an Office chart
and draws it with LibreOffice, so it needs a LibreOffice installation. The image
has the chart's kind, data and title but not its colours or fonts, and a mixed,
two-axis, bubble or interactive chart gets none:

```python
from docling.datamodel.backend_options import IWorkBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, IWorkKeynoteFormatOption

converter = DocumentConverter(
    format_options={
        InputFormat.IWORK_KEYNOTE: IWorkKeynoteFormatOption(
            backend_options=IWorkBackendOptions(render_chart_images=True)
        )
    }
)
deck = converter.convert("deck.key").document
for picture in deck.pictures:
    if picture.meta is not None and picture.meta.tabular_chart is not None:
        print(picture.caption_text(deck), picture.meta.tabular_chart.chart_data)
```

The same option draws the charts of a Numbers spreadsheet, passed through
`IWorkNumbersFormatOption` instead. Charts are read from Keynote 6 and later, and
from Numbers documents of either generation; a chart in an iWork '09
presentation is not read.

A Numbers table cell that is filled with an image becomes a `RichTableCell`. Its
group holds the cell's text and the picture, as for a picture in a Word table
cell. The image of a cell is read only from documents that Numbers saved since
2017.

`sheet_names` converts only the sheets it names, and `page_range` narrows the
selection further, since each sheet is a page:

```python
from docling.datamodel.backend_options import IWorkBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, IWorkNumbersFormatOption

doc_converter = DocumentConverter(
    format_options={
        InputFormat.IWORK_NUMBERS: IWorkNumbersFormatOption(
            backend_options=IWorkBackendOptions(sheet_names=["Summary", "Q1"])
        )
    }
)
```

The container is untrusted input, so size limits apply. They can be tuned with
`IWorkBackendOptions`, which all three formats take:

```python
from docling.datamodel.backend_options import IWorkBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import (
    DocumentConverter,
    IWorkKeynoteFormatOption,
    IWorkNumbersFormatOption,
    IWorkPagesFormatOption,
)

limits = IWorkBackendOptions(max_total_bytes=50 * 1024 * 1024)
doc_converter = DocumentConverter(
    format_options={
        InputFormat.IWORK_PAGES: IWorkPagesFormatOption(backend_options=limits),
        InputFormat.IWORK_NUMBERS: IWorkNumbersFormatOption(backend_options=limits),
        InputFormat.IWORK_KEYNOTE: IWorkKeynoteFormatOption(backend_options=limits),
    }
)
```

### AsciiDoc comments

AsciiDoc comments carry editorial notes, review remarks and blocks that were
disabled on purpose, so the backend keeps them in the `notes` content layer
instead of dropping them. A run of `//` lines is one note and a `////` block is
another; the line breaks inside each one are kept, because a commented-out block
is markup rather than prose. Exports leave `notes` out by default, so comments
reach an export only when you ask for the layer:

```python
from docling_core.types.doc import ContentLayer
from docling.document_converter import DocumentConverter

doc = DocumentConverter().convert("manual.adoc").document
print(doc.export_to_markdown())  # body only, comments left out
print(doc.export_to_markdown(
    included_content_layers={ContentLayer.BODY, ContentLayer.NOTES}
))
```

A `//` line inside a `----` listing or a `....` literal block is code, not a
comment, and stays in the block. To drop comments entirely rather than keep
them in `notes`, turn `capture_comments` off:

```python
from docling.datamodel.backend_options import AsciiDocBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import AsciiDocFormatOption, DocumentConverter

converter = DocumentConverter(
    format_options={
        InputFormat.ASCIIDOC: AsciiDocFormatOption(
            backend_options=AsciiDocBackendOptions(capture_comments=False)
        )
    }
)
```

### Docling JSON input

A `DoclingDocument` JSON file can be converted again, e.g. to re-export it to
another format. Image references in that JSON which point at local files (bare
paths, relative paths or `file:` URIs, for pictures, tables and page images
alike) are ignored by default and a warning is logged: the images are dropped
from the loaded document, together with their size and resolution. Embedded
`data:` images and `http(s)` URLs are kept.

This also applies to a document saved with `ImageRefMode.REFERENCED`, whose
images are separate files. To load those images again from a JSON file you
trust, enable local fetching on the backend options:

```python
from docling.datamodel.backend_options import DeclarativeBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, DoclingJSONFormatOption

converter = DocumentConverter(
    format_options={
        InputFormat.JSON_DOCLING: DoclingJSONFormatOption(
            backend_options=DeclarativeBackendOptions(enable_local_fetch=True)
        )
    }
)
doc = converter.convert("saved_document.json")
```

Relative image paths are resolved against the current working directory. The
`docling` CLI has no option for this and always ignores local image references
in JSON input; save the document with `ImageRefMode.EMBEDDED` if it has to go
through the CLI again with its images.

### JATS figure alternative text

JATS figure alternative text is stored in `picture.meta.description.text`, not
in the caption. A nonblank direct `<fig><alt-text>` takes precedence. If it is
absent or blank, Docling uses the direct `<graphic><alt-text>` only when the
figure has one graphic rendition. Multiple alternative texts or graphic
renditions are not combined or selected arbitrarily. Text inside `<alternatives>`
and `<long-desc>` is not used for this description.

Descriptions are retained even when image fetching is disabled. Default Markdown
export includes them; use `blocked_meta_names={"description"}` to exclude them.

### JATS tables published as images

When a JATS `<table-wrap>` has a graphic but no table markup, Docling stores
the table as a picture. The picture's `footnotes` list references direct and
grouped `<fn>` notes from `<table-wrap-foot>` in source order. To include their
text in Markdown, use `doc.export_to_markdown(traverse_pictures=True)`.

### Load local JATS figure images

JATS figure images require both `fetch_images=True` and
`enable_local_fetch=True` on `JatsBackendOptions`. For a `DocumentStream`, set
`source_uri` to the source document path or its `file://` URI. The source
document need not exist, but its directory must contain the referenced images.
Relative figure paths stay within that directory. Remote image references and
remote source URIs do not enable downloads, even with `enable_remote_fetch=True`.

File URIs with no authority or with `localhost` work on all supported platforms.
Other authorities, such as `file://server/share/article.nxml`, require Windows
UNC paths. JATS skips file URIs that identify only a filesystem root or a UNC
share root, including empty file URIs normalized to `file:///`. Use a document
location such as `file:///path/to/article.nxml` instead.

Missing or damaged images produce a warning. The figure, its caption, and the
rest of the article remain in the converted document. SVG figures are skipped.

### Fetch HTML images from local files

Set `fetch_images=True` and `enable_local_fetch=True` on `HTMLBackendOptions`.
For stream inputs, set `source_uri` to the HTML file path or its `file://` URI.
Relative image URLs are decoded once: `figure%20one.png` refers to `figure one.png`.
The URL query and fragment are not part of the filename. Files outside the
source document's directory are still blocked by the directory-confinement check.

### Fetch HTML images from remote hosts

The HTML backend only downloads images referenced by a page when you opt in with
`fetch_images=True` and `enable_remote_fetch=True` (the CLI equivalent is
`--html-image-fetch remote`). Downloads connect only to public, globally
routable addresses: every address of a host is checked, every redirect is
checked again before it is followed (up to `max_redirects`), and downloads stop
at `max_remote_image_bytes`. An image larger than `max_image_pixels` (width x
height, default 89,478,485) is skipped with a warning, and the rest of the
document converts; the Markdown backend has the same option. When `render_page=True`, the browser requests
remote resources through the same download path, and navigating the page away
from the source document is refused.

`headers` adds HTTP headers, such as credentials, to these downloads. They are
sent only to the origin of the source document and dropped on redirects to
other origins. To send them to other hosts, such as a CDN, list the allowed
origins in `headers_allowed_origins` (this replaces the default, so include the
source origin too if it needs the headers). For a local file or a stream
without a remote `source_uri`, headers are only sent when
`headers_allowed_origins` is set.

```python
from docling.datamodel.backend_options import HTMLBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, HTMLFormatOption

html_options = HTMLBackendOptions(
    fetch_images=True,
    enable_remote_fetch=True,
    headers={"Authorization": "Bearer TOKEN"},
    headers_allowed_origins=["https://example.com", "https://cdn.example.com"],
)
converter = DocumentConverter(
    format_options={
        InputFormat.HTML: HTMLFormatOption(backend_options=html_options)
    }
)
result = converter.convert("https://example.com/page.html")
```

On the CLI, pass `--html-image-headers` with a JSON object and repeat
`--html-image-headers-origin` for each allowed origin.

When a proxy is configured through the `HTTP_PROXY` / `HTTPS_PROXY`
environment variables, downloads go through the proxy and Docling does not check
the destination addresses; the proxy is then responsible for restricting which
destinations it connects to.

### XBRL taxonomy references

The XBRL backend reads the schemas and linkbases that an instance document
references. It needs `enable_local_fetch=True`, `enable_remote_fetch=True`, or
both, and applies them to every reference:

- Local paths and `file:` URLs are read only with `enable_local_fetch=True`. The
  instance document and the `taxonomy` folder (including its taxonomy packages)
  are always read.
- `http(s)` URLs are downloaded only with `enable_remote_fetch=True`. Without
  it, they resolve from the Arelle web cache only. Downloads connect only to
  public, globally routable addresses, and every redirect is checked again.
  With a proxy, the destination address is checked before the request goes to
  the proxy.
- Other URL schemes are refused.

A refused reference stops the conversion of an XBRL instance with an error that
lists it.

The same options apply to inline XBRL (iXBRL) reports. Docling recognizes them
by the inline XBRL namespace that the root `html` element declares, and converts
them with the XBRL backend. The document contains the full HTML text of the
report and, as key-value items, its numeric facts. When the facts cannot be
read (no `xbrl` extra, no fetch option set, or a taxonomy that does not load),
Docling logs a warning and converts the report as HTML only.

Each numeric fact keeps its reported dimensions in its key-value graph. A
`TO_VALUE` link connects the fact's key to each dimension value cell, whose
`orig` is `dimension` and whose text is `dimension: <axis> = <member>`.
Axes and explicit members use expanded names in Clark notation
(`{namespace URI}localName`), so a rebound prefix cannot merge different
namespaces and different prefixes for the same name give the same value.
Typed members use XML with namespace
declarations, which keeps child elements and attributes instead of flattening
them into text. Dimensions from both `segment` and `scenario` are included;
absent default dimensions are not inferred. These values also remain in the
saved document JSON.

Reports from SEC EDGAR reference their company-specific extension taxonomy with
a relative path. When you convert from a URL with `enable_remote_fetch=True`,
Docling resolves these references against the URL of the report. For a local
file or a stream, put the extension taxonomy in the `taxonomy` folder, or set
`XBRLBackendOptions.source_uri` to the URL where the report was published. A
file in the `taxonomy` folder takes precedence over a remote one.

Docling takes the value of an iXBRL fact from Arelle, which applies the inline
XBRL transformation named in the `format` attribute of the fact. If Arelle does
not implement the transformation (for example `ixt-sec:numwordsen`, which turns
the text "one" into the number 1), the value of the fact is
`(ixTransformValueError)`. The value of the same fact in the XBRL instance of the
filing is the number.

## Impose limits on the document size

You can limit the file size and number of pages which should be allowed to process per document:

```python
from pathlib import Path
from docling.document_converter import DocumentConverter

source = "https://arxiv.org/pdf/2408.09869"
converter = DocumentConverter()
result = converter.convert(source, max_num_pages=100, max_file_size=20971520)
```

## Convert ZIP archives

Docling expands generic ZIP archives into separate documents. Use
`convert_all()` to convert every supported archive member:

```python
from docling.document_converter import DocumentConverter

converter = DocumentConverter()
results = list(converter.convert_all(["documents.zip"]))
```

`convert()` returns one result. It raises `ConversionError` when its source
contains multiple documents. Use `convert_all()` for a ZIP archive with more
than one member. By default, `convert_all()` raises on the first failed member.
Pass `raises_on_error=False` to receive failure results and continue with later
members. The configured file-size limit applies to each member and to the total
size of successfully read members.
For image inputs, the page count is checked against `max_num_pages` before any
page is decoded, and each page (for example each frame of a multi-page TIFF) is
decoded only when it is processed. The `max_image_pixels` backend option limits
the pixels (width x height) of one page; the default, 89,478,485, is the default
of Pillow's `Image.MAX_IMAGE_PIXELS`. A larger first page rejects the document,
and a larger later page fails that page. Image inputs are decoded only as PNG,
JPEG, TIFF, GIF, BMP or WEBP. The METS-GBS backend (`MetsGbsBackendOptions`)
applies the same limit to each page image and to the page size in the hOCR, and
skips a larger page with a warning:

```python
from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, ImageFormatOption

converter = DocumentConverter(
    format_options={
        InputFormat.IMAGE: ImageFormatOption(
            backend_options=PdfBackendOptions(max_image_pixels=50_000_000)
        )
    }
)
```

Docling also applies default limits to the expansion of a generic ZIP archive.
A member larger than 256 MiB (`max_zip_member_size`) fails, and a member that
takes the total above 1 GiB (`max_zip_expanded_size`) fails. The other members
still convert. An archive with more than 10,000 members (`max_zip_member_count`)
fails as a whole, and Docling reads none of its members. A lower
`max_file_size` replaces the two size limits. Pass the limits as keyword
arguments to `convert()` or `convert_all()`:

```python
results = list(
    converter.convert_all(
        ["documents.zip"],
        max_zip_member_size=512 * 1024 * 1024,
        max_zip_expanded_size=4 * 1024 * 1024 * 1024,
        max_zip_member_count=50_000,
    )
)
```

### Limits on the decompressed size of DOCX, XLSX, PPTX and EPUB files

DOCX, XLSX, PPTX and EPUB files are ZIP archives, so a small file can decompress to a
much larger size. Docling checks the decompressed sizes that the archive declares
before it parses the file, and stops each read once the decompressed bytes go
above the limit. A file that exceeds a limit fails to convert with an
`ArchiveLimitError`, which is a `DocumentLoadError`.

| Option | `MsWordBackendOptions` / `MsExcelBackendOptions` / `MsPowerpointBackendOptions` | `EpubBackendOptions` |
| --- | --- | --- |
| `max_file_bytes` | 128 MiB per member | 10 MB per content document |
| `max_total_bytes` | 512 MiB for all members | 100 MB for all content documents |
| `max_member_count` | 10,000 members | 1,000 content documents |

The DOCX, XLSX and PPTX limits apply to every member of the package, because
python-docx, openpyxl and python-pptx load the package members into memory. The EPUB limits
apply to the container, the package document and the content documents in the
spine, and also to the members extracted for image processing. Raise the limits
for large trusted files:

```python
from docling.datamodel.backend_options import (
    MsExcelBackendOptions,
    MsPowerpointBackendOptions,
    MsWordBackendOptions,
)
from docling.datamodel.base_models import InputFormat
from docling.document_converter import (
    DocumentConverter,
    ExcelFormatOption,
    PowerpointFormatOption,
    WordFormatOption,
)

doc_converter = DocumentConverter(
    format_options={
        InputFormat.DOCX: WordFormatOption(
            backend_options=MsWordBackendOptions(max_file_bytes=512 * 1024 * 1024)
        ),
        InputFormat.XLSX: ExcelFormatOption(
            backend_options=MsExcelBackendOptions(max_total_bytes=2 * 1024**3)
        ),
        InputFormat.PPTX: PowerpointFormatOption(
            backend_options=MsPowerpointBackendOptions(max_file_bytes=256 * 1024 * 1024)
        ),
    }
)
```

### Limit on repeated cells in ODS files

An ODS sheet can repeat a row or a cell many times with one attribute
(`table:number-rows-repeated` or `table:number-columns-repeated`). The ODS
backend processes each copy, so a small file can declare millions of cells.
`OdsBackendOptions.max_repeated_cells` limits the cells that repetition adds to
a workbook, in addition to the cells written in the file. The default is
100,000. Trailing empty rows and cells do not count. When a workbook goes over
the limit, each repetition keeps only the copies that fit, Docling logs a
warning, and the cells written in the file are kept. Raise the limit for large
trusted files:

```python
from docling.datamodel.backend_options import OdsBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, OdsFormatOption

doc_converter = DocumentConverter(
    format_options={
        InputFormat.ODS: OdsFormatOption(
            backend_options=OdsBackendOptions(max_repeated_cells=1_000_000)
        ),
    }
)
```

## Convert from binary PDF streams

You can convert PDFs from a binary stream instead of from the filesystem as follows:

```python
from io import BytesIO
from docling.datamodel.base_models import DocumentStream
from docling.document_converter import DocumentConverter

buf = BytesIO(your_binary_stream)
source = DocumentStream(name="my_doc.pdf", stream=buf)
converter = DocumentConverter()
result = converter.convert(source)
```

## Track conversion progress

To see progress without writing any code, turn on the built-in printer:

```python
from docling.document_converter import DocumentConverter

converter = DocumentConverter(show_progress=True)
result = converter.convert("report.pdf")
```

It prints to stderr one line per document, a progress bar for its pages and
one for each enrichment step (picture classification or description, chart
extraction, code and formulas):

```text
[1] Converting report.pdf
  pages: 100%|██████████| 9/9 [00:49<00:00,  6.23s/page]
  DocumentPictureClassifier: 100%|██████████| 6/6 [00:00<00:00, 12.90item/s]
Finished report.pdf: success
```

On a terminal the bars fill up in docling orange while the document converts.
For plain bars, pass `ProgressPrinter(color=False)` as the callback or set the
`NO_COLOR` environment variable, which also works for the CLI. In a log file
or a pipe each bar is written once as a count, such as `pages 9/9`. For a batch,
give the printer the number of documents to get `[3/12]` instead of `[3]`:

```python
from docling.utils.progress import ProgressPrinter

printer = ProgressPrinter(total_documents=len(sources))
for result in DocumentConverter(progress_callback=printer).convert_all(sources):
    ...
```

With `settings.perf.doc_batch_concurrency > 1`, each document keeps its own
bar and the labels carry the document index, for example `[2] pages 9/9`.

On the command line the same output is on by default when stderr is a
terminal. `--no-progress` or `--quiet` turns it off, and `--progress` turns it
on for pipes and log files. While the bars are shown, the CLI prints its log
lines above them. If your own program logs to the terminal while
`show_progress=True` draws bars, wrap the conversion in
`tqdm.contrib.logging.logging_redirect_tqdm()` for the same effect.

### Your own progress callback

Pass a `progress_callback` to drive your own progress bar or forward the
events elsewhere. Given to `convert`, `convert_all` or `convert_string`, it
receives the events of that call only, so one converter can serve several
callers, such as the tasks of a service. Given to the `DocumentConverter`
constructor, it receives the events of every call. The callback receives one
event object at a time (see `docling.datamodel.progress`):

| Event | When |
| --- | --- |
| `DocumentStartedProgress` | An input document is picked up, including inputs that are then skipped. |
| `PhaseStartedProgress` | The document enters the `initialize` (pipeline set-up, slow only while the models of a new pipeline load), `build`, `assemble` or `enrich` phase. Every format reports them. |
| `PageCompletedProgress` | A page went through all page-level models, table structure included. PDF and image pipelines only. |
| `EnrichmentProgress` | Item counts of one enrichment step, reported per batch. `step` is a stable `EnrichmentStep` (`code_formula`, `picture_classification`, `picture_description`, `chart_extraction`, or `other` for enrichment models docling does not know); `label` is a readable name for display. |
| `DocumentCompletedProgress` | The document finished, with its `ConversionStatus`. Always the last event of a document, also when it failed. |

Every event carries `document_index`, the position of the document in the
`convert_all` call, and `document_name`. The events are Pydantic models, so
they are easy to forward, for example as JSON to a web client:

```python
from docling.datamodel.progress import ConversionProgressEvent
from docling.document_converter import DocumentConverter


def forward(event: ConversionProgressEvent) -> None:
    print(event.model_dump_json())  # or push it to a queue or websocket


converter = DocumentConverter()
result = converter.convert("report.pdf", progress_callback=forward)
```

```text
{"kind":"document_started","document_index":1,"document_name":"report.pdf"}
{"kind":"phase_started","document_index":1,"document_name":"report.pdf","phase":"initialize"}
...
{"kind":"page_completed","document_index":1,"document_name":"report.pdf","page_no":2,"success":true,"completed_pages":1,"total_pages":9}
...
```

Things to know:

- Pages can finish out of order. Use `completed_pages`, not `page_no`, for
  the progress value. `total_pages` counts the pages selected by `page_range`.
- Enrichment runs after the last page, on the whole document, so the page bar
  reaching 100% does not mean the document is done. Watch the
  `EnrichmentProgress` events, or wait for `DocumentCompletedProgress`.
- The VLM pipeline enriches the pictures of each page before it reports the
  page, so its page count already covers that work and it sends no
  `EnrichmentProgress`.
- Failed pages, and pages cut by `document_timeout`, are reported with
  `success=False`, so `completed_pages` always reaches `total_pages`.
- Exceptions raised by the callback are logged and ignored.
- For a single document all events come from the thread that called
  `convert`. With `settings.perf.doc_batch_concurrency > 1` several documents
  report at once from worker threads, so the callback must be thread-safe.

## Limit resource usage

You can limit the CPU threads used by Docling by setting the environment variable `OMP_NUM_THREADS` accordingly. The default setting is using 4 CPU threads.

Peak memory on large or image-heavy PDFs is driven by how many decoded pages are held at once.
`queue_max_size` bounds the pages buffered between pipeline stages, and `max_concurrent_results`
bounds the pages the threaded docling-parse backend decodes ahead of the pipeline:

```python
from docling.datamodel.backend_options import ThreadedDoclingParseBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions(queue_max_size=1)

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options,
            backend_options=ThreadedDoclingParseBackendOptions(max_concurrent_results=1),
        )
    }
)
```

`max_pages_in_flight` bounds how many pages of one document are inside the pipeline at the same time,
across all stages. By default it is twice the largest of `ocr_batch_size`, `layout_batch_size` and
`table_batch_size`, and at least 8. Lower it when large batch sizes still use too much memory,
for example `PdfPipelineOptions(layout_batch_size=64, max_pages_in_flight=64)`.
A value below the largest batch size makes stages run partial batches.

### Releasing input resources

After conversion, call `result.input.release()` when you have finished any work
that needs the input backend. This unloads the backend, closes input streams it
owns, and drops the backend reference. The converted document and input metadata
remain available, so you can still export or otherwise use the result:

```python
result = converter.convert(source)
result.input.release()
print(result.document.export_to_markdown())
```

Calling `release()` more than once is safe, including when the pipeline has
already unloaded the backend or the input was rejected before a backend opened.
Do not call it while conversion or another operation is using the input backend.
If cleanup raises an exception, the backend reference is retained so you can
retry `release()`.
