## Introduction

A *document serializer* (AKA simply *serializer*) is a Docling abstraction that is
initialized with a given [`DoclingDocument`](./docling_document.md) and returns a
textual representation for that document.

Besides the document serializer, Docling defines similar abstractions for several
document subcomponents, for example: *text serializer*, *table serializer*,
*picture serializer*, *list serializer*, *inline serializer*, and more.

Last but not least, a *serializer provider* is a wrapper that abstracts the
document serialization strategy from the document instance.

## Base classes

To enable both flexibility for downstream applications and out-of-the-box utility,
Docling defines a serialization class hierarchy, providing:

- base types for the above abstractions: `BaseDocSerializer`, as well as
  `BaseTextSerializer`, `BaseTableSerializer` etc, and `BaseSerializerProvider`, and
- specific subclasses for the above-mentioned base types, e.g. `MarkdownDocSerializer`.

You can review all methods required to define the above base classes [here](https://github.com/docling-project/docling-core/blob/main/docling_core/transforms/serializer/base.py).

From a client perspective, the most relevant is `BaseDocSerializer.serialize()`, which
returns the textual representation, as well as relevant metadata on which document
components contributed to that serialization.

## Use in `DoclingDocument` export methods

Docling provides predefined serializers for Markdown, HTML, and DocTags.

The respective `DoclingDocument` export methods (e.g. `export_to_markdown()`) are
provided as user shorthands — internally directly instantiating and delegating to
respective serializers.

## Format-specific behaviors

### Saving and restoring a document

Use **Docling JSON** to keep the document's origin, page dimensions, and
bounding boxes. By default, `save_as_json()` keeps full coordinate precision
and uses `ImageRefMode.EMBEDDED` for images. This example saves and reloads
the document from a conversion result named `result`.

```python
from pathlib import Path

from docling_core.types.doc import DoclingDocument

path = Path("document.json")
result.document.save_as_json(path)
restored = DoclingDocument.load_from_json(path)
```

**DocLang XML** can preserve text and table structure without preserving every
field of a `DoclingDocument`. For example, a round trip can lose the original
`origin` metadata and page dimensions.

- `export_to_doclang()` maps bounding boxes to an integer grid. `xsize` and
  `ysize` set the grid resolution. A finer grid can still round coordinates.
- To include available table cell locations, pass
  `DocLangParams(add_table_cell_location=True)` to `DocLangDocSerializer`.
- `export_to_doclang()` omits picture sources by default. Even if the XML
  includes image URIs, `DocLangDocDeserializer().deserialize_str(xml)` alone
  does not load the images.

A **DocLang archive** (`.dclx`) packages the XML with assets such as page and
picture images. The same limits apply to the document structure. Keep the
archive if you need its audio or video files. JSON stores references to these
files without the recordings.

### Table cell spans

Docling's internal table model (`TableData.grid`) preserves full span metadata
for every cell - `row_span`, `col_span`, `start_row_offset_idx`, and
`start_col_offset_idx`. How that metadata is rendered depends on the output
format:

| Format | Span handling |
|----------|---------------|
| JSON | Preserved. The full `TableData` model is serialized losslessly, including all span fields. |
| Doclang | Preserved. Tables are serialized via OTSL with explicit continuation tokens (`LCEL` for colspan, `UCEL` for rowspan, `XCEL` for both). |
| DocTags | Preserved. Tables are serialized via OTSL, which natively encodes span structure. |
| HTML | Preserved. Cells are emitted with native `rowspan` / `colspan` attributes. |
| Markdown | **Flattened.** Markdown tables have no span syntax, so the serializer writes cell text at the origin position only; all other grid positions covered by the span are rendered as empty cells. |
| LaTeX | **Flattened.** The `tabular` environment is emitted without `\multirow` / `\multicolumn` commands for now. |
| WebVTT | **Not applicable.** Tables are not serialized (WebVTT is a subtitle/caption format). |


If your downstream workflow depends on accurate table structure (e.g. merged
header cells), prefer `export_to_html()` or `export_to_dict()` over
`export_to_markdown()`. Alternatively, you can override the default table
serializer for any format by subclassing `BaseTableSerializer` and passing your
implementation when instantiating the document serializer.


## Examples

For an example showcasing how to use serializers, see
[here](../examples/serialization.ipynb).
