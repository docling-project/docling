# OCR in Docling

## Overview

Docling supports multiple OCR engines that can be installed as extra packages:

- [RapidOCR](https://github.com/RapidAI/RapidOCR)
- [Nemotron-OCR](https://huggingface.co/nvidia/nemotron-ocr-v2)
- [EasyOCR](https://github.com/jaidedai/easyocr)
- [ocrmac](https://github.com/straussmaximilian/ocrmac)
- [tesseract-CLI](https://github.com/tesseract-ocr/tesseract)
- [tesserocr](https://github.com/sirfz/tesserocr)

Docling can also send OCR requests to a remote inference server, see [KServe v2](#kserve-v2).

## Language selection

Every OCR engine takes its languages through the same field, `OcrOptions.lang`.

An entry of `lang` is written in one of exactly two forms:

- A code of the engine you selected, handed to that engine untouched: `deu`, `ch`,
  `script/Cyrillic`
- A **[BCP-47 (RFC 5646)](https://en.wikipedia.org/wiki/IETF_language_tag) language tag** behind the
  **`iso:` prefix**, canonicalized to a `(language, script)` pair and then mapped onto that engine's
  own notation: `iso:de`, `iso:en-US`, `iso:zh-Hant`

```python
from docling.datamodel.pipeline_options import TesseractCliOcrOptions

TesseractCliOcrOptions(lang=["deu", "eng"])          # -> tesseract -l deu+eng
TesseractCliOcrOptions(lang=["iso:de", "iso:en"])    # the same thing, said portably
```

By default a language is written in the spelling native to the selected OCR engine. An alternative
syntax is to provide the language in [BCP-47 format](https://en.wikipedia.org/wiki/IETF_language_tag)
prefixed with `iso:` (e.g. `iso:el`). There is no need to provide the script, unless it is a
non-default script. For example if you want serbian latin you *must* specific the script `sr-Latn`
because the default script for serbian is Cyrillic.

All OCR engines report which language codes they support via the `supported_ocr_languages()` API
call. This method returns a list of the `native` and the `BCP47` supported languages.


### The tags docling refuses

Three BCP-47 tags name something other than a language and are rejected behind `iso:`:

| Tag   | Means                 | Say this instead                                                                       |
| ----- | --------------------- | -------------------------------------------------------------------------------------- |
| `mul` | multiple languages    | The engine's own code for its multilingual model, e.g. `multilingual` for Nemotron-OCR |
| `und` | undetermined          | An empty list, or a language written in the script you want                            |
| `zxx` | no linguistic content | Turn OCR off: `--no-ocr`, or `do_ocr=False`                                            |

An **empty list** is how you say "let the engine decide".
On the CLI, omitting `--ocr-lang` applies the engine's default languages; an empty value,
`--ocr-lang ""`, is how you ask for the `lang=[]` column below:

| Engine            | `lang=[]`                          |
| ----------------- | ---------------------------------- |
| Tesseract (both)  | Per-page orientation and script    |
|                   | detection; needs the `osd` file    |
| EasyOCR           | English (`en`)                     |
| RapidOCR          | The Simplified Chinese default     |
| KServe            | Sends `en`                         |
| Nemotron-OCR      | The English model                  |
| ocrmac            | Vision's own automatic behaviour   |

The KServe client is the exception to everything in this page: it canonicalizes nothing at all.
Only the deployed model knows which languages it serves, so `lang` is neither validated nor mapped
-- the first entry is sent to the server exactly as written, and the rest are dropped with a
warning. Use the codes your deployment expects (`english`, `chinese`, `ch`, ...); an `iso:` tag is
only right if the server itself speaks that prefix, which no deployment does.

### Native engine codes

A language input without the `iso:` prefix is native to the selected OCR engine. The input is
validated against the vocabulary of that engine and propagated verbatim to it.


```python
from docling.datamodel.pipeline_options import RapidOcrOptions

RapidOcrOptions(lang=["ch"]).lang          # -> ["ch"]
RapidOcrOptions(lang=["iso:zh-Hans"]).lang # -> ["iso:zh-Hans"], the same PP-OCR recognizer
```

Two cases need the bare code:

- the model has no `(language, script)` name at all -- see
  [Models no tag can name](#when-an-engine-has-no-model)
- you want the engine's reading of a code that is also a tag for something else -- see
  [Codes that shadow a tag](#codes-that-shadow-a-tag)


| Engine            | What it accepts as a bare code                                        |
| ----------------- | --------------------------------------------------------------------- |
| RapidOCR          | Any PP-OCR token the resolved backbone serves: `ch`, `chinese_cht`,   |
|                   | `japan`, `korean`, `ka`, `eslav`, `rs_latin`, `french`, `german`,     |
|                   | and the script recognizers `latin`, `cyrillic`, `arabic`,             |
|                   | `devanagari`                                                          |
| Tesseract (both)  | Any installed traineddata name: `chi_sim`, `chi_tra`, `srp_latn`,     |
|                   | `aze_cyrl`, `uzb_cyrl`, `deu_latf`, `frk`, `script/<Name>`, and       |
|                   | files you trained yourself                                            |
| EasyOCR           | Any EasyOCR code: `ch_sim`, `ch_tra`, `rs_latin`, `rs_cyrillic`,      |
|                   | `tjk`, `ang`, `mah`, `tab`                                            |
| Nemotron-OCR      | `english`, `multilingual`                                             |
| ocrmac            | Any recognition language the running macOS reports, e.g. `en-US`,     |
|                   | `zh-Hans`                                                             |
| KServe            | Everything -- `lang` is sent verbatim either way                      |


### Codes that shadow a tag

A handful of engine codes are also BCP-47 subtags for an unrelated language. Bare, they are always
the engine's own reading:

| Code  | Bare, it reaches                                 | `iso:<code>` means         |
| ----- | ------------------------------------------------ | -------------------------- |
| `ch`  | PP-OCR's `ch`, Chinese Simplified                | `ch-Latn`, Chamorro        |
| `ang` | EasyOCR's `ang`, Angika                          | `ang-Latn`, Old English    |
| `frk` | Tesseract's `frk`, German Fraktur                | `frk-Latn`, Frankish       |
| `tab` | EasyOCR's `tab`, which is Cyrillic Tabasaran     | `tab-Latn`, Tabasaran      |
| `ka`  | PP-OCR's `ka`, Kannada; Tesseract has no such    | `ka-Geor`, Georgian, which |
|       | file, so it is an error there                    | PP-OCR cannot serve at all |
| `mah` | EasyOCR's Magahi                                 | `mh-Latn`, Marshallese     |

Write the tag when you mean the language, and the bare code when you mean the model:

```python
RapidOcrOptions(lang=["iso:zh-Hans"])        # Chinese Simplified, said portably
RapidOcrOptions(lang=["ka"])                 # PP-OCR's Kannada recognizer
TesseractCliOcrOptions(lang=["iso:de-Latf"]) # German Fraktur, said portably
EasyOcrOptions(lang=["ang"])                 # EasyOCR's Angika recognizer
```

### When an engine has no model

An exception is raised whenever an OCR engine cannot serve the input language. Docling never quietly
substitutes a different recognizer. The message reports what that engine *can* serve in a spelling
you can paste straight back into `lang`:

- `Engine codes:` -- the engine's own name for every model no tag can reach, written bare
- `Supported:` -- the canonical tags, each in its shortest spelling and carrying the `iso:` prefix

```console
TesseractOcrCli has no model for the OCR language 'iso:th-Thai'. No traineddata file 'tha' is installed. Engine codes: jpn_vert, script/Cyrillic. Supported: iso:de, iso:en, iso:ja, iso:zh.
```

Engines that run one language at a time (RapidOCR, Nemotron-OCR) take the **first** tag and warn
about the rest. The KServe client also sends only the first entry.


## Replace a broken PDF text layer

Some PDFs look correct on screen, but their text copies out as garbage, for example `8VceZWZTReV`
instead of `Certificate`. This happens when a font does not map its glyphs to real characters. With
`replace_broken_text_layer`, Docling detects these pages and reads them with OCR instead. Other
pages keep their PDF text.

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions(
    do_ocr=True,
    ocr_options=RapidOcrOptions(replace_broken_text_layer=True),
)
doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)
```

The option is off by default and works with every OCR engine. Pick an engine and `lang` that can
read the language of the document. A replaced page keeps its low `parse_score` in the
[confidence scores](confidence_scores.md), because the score describes the PDF text layer.

```bash
docling report.pdf --replace-broken-text-layer
```

Docling detects a broken page from characters that do not belong in text, such as control
characters, `�`, or private-use characters, on the page or in many of its lines. These checks work
for every script. For Latin letters, it also detects accented letters that stand for another
script, for example `Îò÷¸ò ïîêàçûâàåò` for Russian text, and letters with too few vowels, as in
the example above. The vowel check uses no language profile, so it works the same for every
Latin-script language. One broken cell on an otherwise good page does not replace the page.

Docling cannot detect a page whose text uses the right alphabet but the wrong letters, or the right
letters in the wrong order, for example `Cartifecita` instead of `Certificate`. Such pages keep
their PDF text. To read every page with OCR, set `mode=OcrMode.FULL_PAGE` (`--ocr-mode full_page`).


## RapidOCR

The engine's own vocabulary, in its own codes, is listed in
[Native OCR engines](OCR_native.md#rapidocr).

### RapidOCR language input

RapidOCR runs a **single** language per conversion. If `lang` holds more than one tag the first is
used and the rest are dropped with a warning.

An `iso:` tag resolves to a PP-OCR recognizer in this order: an explicit entry in the table below,
then the primary subtag if PP-OCR has it under that name, then the script family, then an error.
The following table shows how the language resolution works:

| You write                                            | PP-OCR token            | PP-OCR version    |
| ---------------------------------------------------- | ----------------------- | ----------------- |
| `iso:zh-Hans` / `iso:zh-Hant`                        | `ch` / `chinese_cht`    | v6                |
| `iso:ja`                                             | `japan`                 | v6                |
| `iso:ko`                                             | `korean`                | v5 / v4           |
| `iso:en`, `iso:de`, `iso:fr`, and the other v6 codes | the primary subtag      | v6                |
| `iso:sr-Latn`                                        | `rs_latin`              | v6                |
| `iso:ru`, `iso:uk`, `iso:be`                         | `eslav`                 | v5                |
| other Cyrillic-script languages                      | `cyrillic`              | v5 / v4           |
| Arabic and Devanagari (script languages)             | `arabic` / `devanagari` | v5 / v4           |
| `iso:el`, `iso:ta`, `iso:te`, `iso:th`               | `el`, `ta`, `te`, `th`  | v5                |
| `iso:kn`                                             | `ka` (PP-OCR's Kannada) | v4                |
| `iso:ka-Geor` (Georgian)                             | -- (`ka` is Kannada)    | **error**         |
| `ka`                                                 | `ka` (PP-OCR's Kannada) | v4                |
| `latin`, `cyrillic`, `arabic`, `devanagari`          | the token itself        | v5 / v4           |
| any other PP-OCR token                               | the token itself        | wherever it lives |
| an empty list                                        | `ch`                    | the default       |

`chinese` and `english` are the spellings docling used before OCR languages were canonicalized.
They still resolve, onto `ch` and `en`, so older configurations keep working -- but each one logs
a warning naming the PP-OCR code to write instead, and neither is reported by
`supported_ocr_languages()`.

### RapidOCR model size

For languages that resolve to PP-OCRv6 (see the table above), the detection and recognition
checkpoints are available in three sizes:

| Size     | Notes                                                    |
| -------- | --------------------------------------------------------- |
| `tiny`   | Not available for every PP-OCRv6 language (e.g. Japanese). |
| `small`  | Default.                                                   |
| `medium` |                                                             |

`tiny`, `small`, and `medium` are three separate checkpoints for the same detection/recognition
task. Docling does not benchmark or recommend one over another -- if the choice matters for your
documents, measure it on your own workload and hardware.

<u>Notices</u>:

- `model_size` only affects the PP-OCRv6 detection and recognition checkpoints. It has no effect on
  languages served by PP-OCRv5 or PP-OCRv4 (see the language table above) -- those always use their
  normal model assets, and a non-default `model_size` in that case logs a warning rather than
  silently doing nothing or raising an error.
- The classification checkpoint is unaffected by `model_size` in every case: it is always the
  PP-OCRv4 `mobile` model.
- A `model_size` unsupported for the resolved language and PP-OCR version -- `tiny` with Japanese,
  for instance -- raises `RapidOcrModelSizeNotSupportedError` immediately, rather than failing
  later during download or inference.

Python configuration:

```python
from docling.datamodel.pipeline_options import RapidOcrOptions

options = RapidOcrOptions(lang=["en"], model_size="tiny")
```

CLI conversion:

```sh
docling convert --from pdf --to dclx --ocr-engine rapidocr --ocr-lang en --ocr-option model_size=tiny document.pdf
```

`--ocr-option KEY=VALUE` sets any field of the selected engine's options class and can be
repeated. The value is read as JSON when possible (`text_score=0.6`, `use_det=false`,
`lang=["en"]`), otherwise as a string. An unknown key is an error. Run
`docling options ocr rapidocr` to list the keys, types, and defaults of an engine.
`--layout-option` and `--table-structure-option` do the same for the layout and table
structure engines.

CLI prefetch (for offline/`artifacts_path` use). `--rapidocr-model-size` is a single value applied
to every `--rapidocr-backend-lang` pair given (or to the default pair, if none are given) -- unlike
`--rapidocr-backend-lang`, which is repeatable:

```sh
docling-tools models download rapidocr --rapidocr-backend-lang onnxruntime:en --rapidocr-model-size tiny
```

### RapidOCR page orientation

RapidOCR turns a tall text line a quarter turn counter-clockwise before it reads the line, and its
line classifier (`use_cls`) only flips single lines by 180 degrees. A scanned page that is turned
counter-clockwise or upside down is read as garbage, or only in part.

With `detect_orientation`, RapidOCR first reads each OCR region as it is. If it finds at least 3
lines and fewer than half of them score 0.8 or more, it reads the region again at the other three
orientations. It keeps the first orientation in which at least half of the lines score 0.8 or more
and the text with such scores is at least twice as long. The text boxes are mapped back onto the
page. A region that reads well is read only once, and no extra package or model is needed.

```python
from docling.datamodel.pipeline_options import RapidOcrOptions

options = RapidOcrOptions(detect_orientation=True)
```

### RapidOCR CPU workers

By default, RapidOCR reads the pages of a document one after the other. On a CPU with free cores,
set `num_workers` to read several pages at the same time:

```python
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions

pipeline_options = PdfPipelineOptions(
    ocr_options=RapidOcrOptions(num_workers=4),
    accelerator_options=AcceleratorOptions(num_threads=8),
)
```

Each worker passes a page on as soon as it is read. The page order in the converted document does
not change. The workers share `accelerator_options.num_threads`, with at least one inference thread
each: the example gives each of the 4 workers 2 threads. Each worker has its own RapidOCR reader, so
memory use grows with the number of workers. The best values depend on the CPU.

`num_workers` applies to the default `StandardPdfPipeline`. It is ignored on CUDA.


## EasyOCR

The engine's own vocabulary, in its own codes, is listed in
[Native OCR engines](OCR_native.md#easyocr).

### EasyOCR language input

EasyOCR takes several languages at once. Its own codes -- `ch_tra`, `rs_cyrillic`, `tjk` -- are
written bare. A BCP-47 tag behind `iso:` is translated into one of them: `iso:zh-Hant` becomes
`ch_tra`, `iso:sr-Cyrl` becomes `rs_cyrillic`, `iso:tg` becomes `tjk`. EasyOCR then picks the one
checkpoint covering every requested code, by the script they share, so `iso:ru` reaches the
Cyrillic model unnamed. The grouping is in [Native OCR engines](OCR_native.md#easyocr).

## Nemotron-OCR

The engine's own vocabulary, in its own codes, is listed in
[Native OCR engines](OCR_native.md#nemotron-ocr).

### Nemotron-OCR language input

A request reaches one of three answers:

- `english` selects the English recognizer, and so do `iso:en` and an empty list.
- `multilingual` selects the multilingual one, as do the five languages it is trained on:
  `iso:zh`, `iso:zh-Hant`, `iso:ja`, `iso:ko` and `iso:ru`.
- Any other Latin-script language whose alphabet the English recognizer can spell is routed to it
  as a best effort: `iso:de`, `iso:fr`, `iso:pl`, `iso:sr-Latn` and about 170 more. NVIDIA
  validates none of these, so docling logs a warning saying that the accuracy on them is untested.
  The full set is what `supported_ocr_languages()` reports.

Everything else raises.


## Tesseract - TesserOCR

The engine's own vocabulary, in its own codes, is listed in
[Native OCR engines](OCR_native.md#tesseract-tesserocr).

### Tesseract language input

A traineddata file is named by its own stem: `deu`, `chi_tra`, `script/Latin`, `jpn_vert`,
`ita_old`, or a file you trained yourself. That is the only way to reach the ones no tag describes.

Tesseract's own vocabulary *is* ISO 639-2/T, so most `iso:` tags map straight through: `iso:de`
becomes `deu`, `iso:el` becomes `ell`, `iso:cs` becomes `ces`. Docling handles the deviations for
you -- `iso:zh-Hant` becomes `chi_tra`, `iso:sr-Latn` becomes `srp_latn`, `iso:az-Cyrl` becomes
`aze_cyrl`, `iso:ku` becomes `kmr`.

Languages are checked against the installed tessdata **at construction time**, so a missing
traineddata file fails immediately with the installed set in the message, instead of failing
per page during conversion. That set is reported back in the spelling you would write: an `iso:`
tag where one exists, and the bare file name for everything else.

An empty `lang` list runs Tesseract's per-page orientation and script detection. That requires
the `osd` traineddata; without it, `lang=[]` raises with an install hint.

### Tesseract CLI render resolution

By default, Docling supplies the render resolution (`72 * scale` DPI) to Tesseract
CLI for orientation detection and text recognition. If this hint causes
missing or misread text on a scan, set `embed_render_dpi=False` to let Tesseract
determine the resolution as it did with Docling 2.143.0. The rendered image
dimensions stay the same.

```python
from docling.datamodel.pipeline_options import TesseractCliOcrOptions

options = TesseractCliOcrOptions(lang=["eng"], embed_render_dpi=False)
```

```sh
docling convert --ocr-engine tesseract --ocr-lang eng --ocr-option embed_render_dpi=false scan.pdf
```

## OcrMac

The engine's own vocabulary, in its own codes, is listed in
[Native OCR engines](OCR_native.md#ocrmac).

### OcrMac language input

Vision's vocabulary is BCP-47 with regions. Docling therefore matches an `iso:` tag against the
languages the running macOS reports, instead of mapping it through a table: `iso:de` finds `de-DE`,
`iso:pt` finds `pt-BR`, `iso:zh-CN` finds `zh-Hans`. A tag with no close match raises.

Some Vision codes carry a region that is not ISO valid like `vi-VT`. Such cases should be passed as
bare/native inputs. An empty `lang` list lets Vision choose.

## KServe v2

`KserveV2OcrOptions` runs OCR on a model served by a KServe v2-compatible inference server, such as
Triton Inference Server, over gRPC or HTTP. Page crops are sent to that server, so the pipeline
must opt in to remote services with `enable_remote_services=True`; otherwise building the pipeline
raises `OperationNotAllowed`. See [Using remote services](../usage/advanced_options.md#using-remote-services).

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import KserveV2OcrOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions(
    do_ocr=True,
    enable_remote_services=True,
    ocr_options=KserveV2OcrOptions(
        url="localhost:8001",
        transport="grpc",
        model_name="rapidocr",
        lang=["en"],
    ),
)
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
)
```

The server receives `lang` verbatim, and only its first entry, see [Language selection](#language-selection).
