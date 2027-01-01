Docling can parse various documents formats into a unified representation (Docling
Document), which it can export to different formats too — check out
[Architecture](../concepts/architecture.md) for more details.

Below you can find a listing of all supported input and output formats.

## Supported input formats

| Format | Description |
|--------|-------------|
| PDF | |
| DOCX, XLSX, PPTX | Default formats in MS Office 2007+, based on Office Open XML |
| DOC, XLS, PPT | Legacy binary Office formats (97–2004); requires LibreOffice |
| RTF | Rich Text Format; requires LibreOffice |
| ODT, ODS, ODP | OpenDocument Format for text documents, spreadsheets, and presentations |
| EPUB | Electronic Publication format for e-books |
| Pages | Apple Pages documents (`.pages`), both container generations (Pages 5+ and iWork '09); requires the `format-iwork` extra |
| Numbers | Apple Numbers spreadsheets (`.numbers`), both container generations (Numbers 3+ and iWork '09); requires the `format-iwork` extra |
| Keynote | Apple Keynote presentations (`.key`), every container generation (Keynote 6+, the flattened package Keynote 2018+ writes, and iWork '09); requires the `format-iwork` extra |
| Markdown | |
| MediaWiki wikitext | `.wiki`, `.wikitext`, and gzip-compressed copies |
| AsciiDoc | Human-readable, plain-text markup language for structured technical content |
| LaTeX | Scientific document preparation system |
| HTML, XHTML | |
| MHTML, MHT | MIME HTML archives |
| CSV | |
| PNG, JPEG, TIFF, BMP, WEBP | Image formats |
| WAV, MP3, M4A, AAC, OGG, FLAC | Audio formats (requires `audio` or `asr` extra — see [Processing audio and video](processing_audio_media.md)) |
| MP4, AVI, MOV, MKV, WEBM | Video formats — audio track is extracted and transcribed (requires `audio` or `asr` extra, and `ffmpeg`) |
| WebVTT | Web Video Text Tracks format for displaying timed text |
| BoxNote | Box Notes collaborative note format |
| Email | MIME (`.eml`) and Outlook (`.msg`) email messages; attachment names can optionally be listed via `EmailBackendOptions` |
| AFP | IBM Advanced Function Presentation / MO:DCA |
| iCalendar | Calendar files |
| Jupyter notebook | `.ipynb` notebooks (nbformat 4 and later) with Markdown, code and raw cells and their stored outputs; requires the `format-web` extra in Docling Slim |

For Markdown, CSV, and AsciiDoc, a byte-order mark (BOM) selects the text encoding
unless the backend's `encoding` option is set. If the bytes are not valid in the
BOM-detected encoding, conversion fails with an error that names the encoding
and retains the decoder error as its cause.

For XML format detection, Docling reads a UTF-16 byte-order mark in either
byte order. The XML backend receives the original bytes.

In HTML, a `<span>` with a non-empty `data-math-tex` attribute produces a formula
item from the attribute value. The span can contain a visible preview.

HTML tables support omitted end tags for `<thead>`, `<tbody>`, `<tfoot>`, and
`<colgroup>` at table group boundaries.

In Markdown prose, inline HTML `<br>` tags become hard line breaks in paragraphs,
headings, and list items. Code spans, code blocks, and escaped tags stay literal.
The document representation keeps heading line breaks; Markdown export normalizes
them to spaces in plain headings. Headings with formatted inline content follow
the existing Markdown hard-break serialization. Inline HTML inside Markdown table
cells follows separate handling.

PowerPoint equations stored as Office Math (OMML) in text shapes are converted to
LaTeX formula items. Equations mixed with text or list content retain their order.
Word and PowerPoint equations use LaTeX math notation for symbols such as arrows,
superscript digits, and fractions. For example, Markdown exports an inline
equation containing x→0 as `$x \rightarrow 0$`.

Video and audio on PPTX and ODP slides become tracks, with their poster frame or
icon as the cover. The `video` or `audio` of the track gives the path of the media
file inside the package, or the link of a linked file. Set `keep_media=True` in the
pipeline options to hold the media file in the track, and `do_media_conversion=True`
to also transcribe it (`--keep-media` and `--convert-media` on the CLI)
(see [Video and audio in slides](processing_audio_media.md#video-and-audio-in-slides)).

Email conversion prefers non-empty plain-text bodies. When it uses an HTML body,
text in `<footer>` elements is retained in the furniture content layer. Default
Markdown exports omit this layer; include `ContentLayer.FURNITURE` in
`included_content_layers` to export it.

Email conversion also reads the calendar parts of a message, such as meeting
invitations, cancellations and attached `.ics` files. Their events are added under
a "Calendar" heading after the body, with the same fields as iCalendar input. An
event that the message carries both inline and as an attachment is added once. An
event description that repeats the body text, as Outlook writes it, is left out. Set
`EmailBackendOptions.parse_calendar_invitations` to `False` to leave them out.

### Jupyter notebooks

Use `InputFormat.IPYNB` in the SDK or `--from ipynb` in the CLI. The notebook is
read as JSON and nothing in it is executed. Docling maps the cells as follows:

| Notebook content | Docling item |
|------------------|--------------|
| Markdown cells | Parsed with the Markdown backend. Consecutive cells are parsed together, so a list or a section can continue in the next cell |
| Markdown cell attachments (`![](attachment:plot.png)`) | Picture with the embedded image |
| Code cells | Code item in the kernel language. A cell magic such as `%%bash` or `%%sql` sets the language of its cell |
| Image outputs (PNG, JPEG, GIF, WebP) | Picture |
| HTML outputs, such as a pandas DataFrame | Parsed with the HTML backend, so a table becomes a table item |
| Markdown and LaTeX outputs | Parsed with the Markdown backend, and a formula item |
| Text outputs, streams and errors | Code item without a language. ANSI color codes are removed |
| Raw cells | Text item |

A display output with several representations contributes the first one that
gives content, in the order of the table. An image that cannot be decoded, or an
HTML output that renders nothing (such as a widget), falls back to the next
representation, usually `text/plain`.

Set the options in `JupyterNotebookBackendOptions`:

| Option | Default | Description |
|--------|---------|-------------|
| `include_outputs` | `True` | Add the stored outputs after each code cell |
| `include_raw_cells` | `True` | Add the content of raw cells |
| `max_image_data_base64_bytes` | 20 MB | Largest decoded embedded image; larger images are skipped |
| `max_image_pixels` | 89,478,485 | Largest embedded image in pixels; larger images are skipped |
| `max_output_chars` | 100,000 | Characters kept from one text output; the rest is marked as truncated |

Embedded images are always decoded within these limits. A Markdown cell image
with a remote URL is fetched only when `enable_remote_fetch` is set. Local image
paths are not read. Notebooks in nbformat 3 or older fail with an error that
asks to upgrade them.

```python
from docling.datamodel.backend_options import JupyterNotebookBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, JupyterNotebookFormatOption

converter = DocumentConverter(
    format_options={
        InputFormat.IPYNB: JupyterNotebookFormatOption(
            backend_options=JupyterNotebookBackendOptions(include_outputs=False)
        )
    }
)
result = converter.convert("analysis.ipynb")
print(result.document.export_to_markdown())
```

For LaTeX input, front matter such as authors, affiliations, institutes, email
addresses, and dates is stored as text items. Inline formulas remain formula
children. The `metadata`, `authors`, and `affiliations` groups record source roles.
`\thanks` and `\altaffiliation` use footnote items in these groups. Retained
source commands use the furniture layer and do not appear in default Markdown.
Code items from `minted` and `lstlisting` keep the language that the environment
declares, such as `\begin{minted}{python}` or `[language=Python]`.

Schema-specific support:

| Format | Description |
|--------|-------------|
| DocLang XML | XML format following [DocLang](https://doclang.ai); supported extensions: `.dclg`, `.dclg.xml`, and generic `.xml` with a `<doclang>` root element |
| DocLang archive | Zipped DocLang bundle including page images; supported extension: `.dclx` |
| USPTO XML | XML format followed by [USPTO](https://www.uspto.gov/patents) patents |
| JATS XML | XML format followed by [JATS](https://jats.nlm.nih.gov/) articles |
| XBRL XML | XML format for business and financial reporting following [XBRL](https://www.xbrl.org/) standard; also inline XBRL (iXBRL) reports in `.htm`, `.html` and `.xhtml` files; needs the `xbrl` extra (iXBRL reports convert as HTML without it) |
| MediaWiki XML | MediaWiki page exports (`.xml`, `.xml.gz`) |
| EBCDIC | Mainframe fixed-width data files; needs the COBOL record layout passed through `EbcdicBackendOptions`; supported extensions: `.ebc`, `.ebcdic` |
| Docling JSON | JSON-serialized [Docling Document](../concepts/docling_document.md); images referencing local files are ignored unless enabled, see [Docling JSON input](./advanced_options.md#docling-json-input) |

### MediaWiki

Use `InputFormat.MEDIAWIKI` in the SDK or `--from mediawiki` in the CLI. Each
MediaWiki XML export or wikitext file produces one Docling document. Both can use
gzip compression. For a multi-page XML export, Docling imports the latest
revision of each page in export order. The SDK also accepts a generic ZIP as a
batch and converts each supported member to its own document.

The parser runs locally and preserves headings, emphasis, links, lists, tables,
formulas, code languages, and file captions. Pictures retain their captions
without loading the image. The parser extracts named fields from common infobox
and taxobox templates. It approximates selected templates for dates, lists,
units, language text, and citations. It retains text from presentation templates
such as `{{Small|…}}` and `{{Mono|…}}`. It leaves out other templates and all
Lua modules. The `format-html` extra enables MediaWiki conversion in Docling Slim.

The parser uses these limits by default. You can set them with
`MediaWikiBackendOptions`.

| Option | Default | Limit |
|--------|---------|-------|
| `max_total_bytes` | 512 MiB | Input size after any decompression |
| `max_file_bytes` | 16 MiB | Standalone wikitext size after any decompression |
| `max_page_chars` | 4,194,304 | Characters in a page revision or standalone wikitext file |
| `max_total_tokenizer_work` | 33,554,432 | Wikitext tokenizer work units per input, shared across all pages |
| `max_inline_reference_bytes` | 16 MiB | Total rendered inline citation bytes per input, including repeated citations |

The XML reader limits each retained metadata field to 8,192 characters and
discards other XML content as it reads. The wikitext parser keeps list markers
beyond level 32 as text. If tokenization exceeds the page work limit, Docling
logs a warning and keeps that page as plain text. The input work limit counts
the characters scanned before tokenization and the tokenizer reads, including
work on pages kept as plain text. If the input work limit is exceeded, the
conversion fails.

By default, MediaWiki conversion omits `<ref>` citations and drops empty
sections. Regular superscripts remain. Set `preserve_bold=False` or
`preserve_italic=False` to remove that style and keep its text. This example
keeps italic formatting, removes bold formatting, and lists citations.

```python
from docling.datamodel.backend_options import MediaWikiBackendOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, MediaWikiFormatOption

converter = DocumentConverter(format_options={
    InputFormat.MEDIAWIKI: MediaWikiFormatOption(
        backend_options=MediaWikiBackendOptions(
            reference_mode="list", preserve_bold=False
        )
    )
})
result = converter.convert("article.wiki")
```

`reference_mode="inline"` places citation text in superscript at each use.
`reference_mode="list"` uses numbered superscripts and places the referenced
entries at `<references />` or `{{reflist}}`, or appends a References section
when there is no matching list. Named references are reused, including forward
definitions. Unresolved names are omitted. Groups have separate numbering.
`reference_mode="omit"` is the default. This is an approximation of MediaWiki
citation rendering and does not execute templates or Lua.

## Supported output formats

| Format | Description |
|--------|-------------|
| HTML | Both image embedding and referencing are supported |
| Markdown | |
| JSON | Lossless serialization of Docling Document |
| DocLang XML | XML serialization following [DocLang](https://doclang.ai); CLI output format: `doclang` |
| Text | Plain text, i.e. without Markdown markers |
| [Doctags](https://arxiv.org/pdf/2503.11576) | Markup format for efficiently representing the full content and layout characteristics of a document |
| WebVTT | Web Video Text Tracks format for displaying timed text |
| DocLang archive | Zipped DocLang bundle including page images; CLI output format: `dclx` |
| Chunks (JSONL) | Chunked document output for RAG pipelines; configurable via `--chunks-type`, `--chunks-max-tokens`, `--chunks-tokenizer` |
| LaTeX | Standalone `.tex` document; images are emitted as placeholders |
