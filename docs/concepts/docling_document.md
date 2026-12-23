With Docling v2, we introduced a unified document representation format called `DoclingDocument`. It is defined as a
pydantic datatype, which can express several features common to documents, such as:

* Text, Tables, Pictures, and more
* Sections with levels, and groups
* Disambiguation between main body and headers, footers (furniture)
* Layout information (i.e. bounding boxes) for all items, if available
* Provenance information

The definition of the Pydantic types is implemented in the module `docling_core.types.doc`, more details in [source code definitions](https://github.com/docling-project/docling-core/tree/main/docling_core/types/doc).

It also brings a set of document construction APIs to build up a `DoclingDocument` from scratch.

## Example document structures

To illustrate the features of the `DoclingDocument` format, in the subsections below we consider the
`DoclingDocument` converted from `tests/data/word_sample.docx` and we present some side-by-side comparisons,
where the left side shows snippets from the converted document
serialized as YAML and the right one shows the corresponding parts of the original MS Word.

### Basic structure

A `DoclingDocument` exposes top-level fields for the document content, organized in two categories.
The first category is the _content items_, which are stored in these fields:

- `texts`: All items that have a text representation (paragraph, section heading, equation, ...). Base class is `TextItem`.
- `tables`: All tables, type `TableItem`. Can carry structure annotations.
- `pictures`: All pictures, type `PictureItem`. Can carry structure annotations.
- `key_value_items`: All key-value items.

All of the above fields are lists and store items inheriting from the `DocItem` type. They can express different
data structures depending on their type, and reference parents and children through JSON pointers.

The second category is _content structure_, which is encapsulated in:

- `body`: The root node of a tree-structure for the main document body
- `furniture`: The root node of a tree-structure for all items that don't belong into the body (headers, footers, ...)
- `groups`: A set of items that don't represent content, but act as containers for other content items (e.g. a list, a chapter)

All of the above fields are only storing `NodeItem` instances, which reference children and parents
through JSON pointers.

The reading order of the document is encapsulated through the `body` tree and the order of _children_ in each item
in the tree.

### Flat structure and section levels

By default, the structure is flat. Titles, section headers, paragraphs, lists, tables and pictures are siblings, in
reading order, under their container (the body, a group, a list item or a table cell). The content of a section is
not under its heading: it follows the heading. All converters (PDF, Office, HTML, Markdown, LaTeX, XML, ...) give the
same flat structure for the same content.

`SectionHeaderItem.level` gives the depth of a section. The title (`TitleItem`) is not a section level, so the
highest section of the source is level 1. A level that the source skips stays skipped (for example `<h2>` and then
`<h4>` give levels 1 and 3). A section ends at the next heading with the same or a lower level.

To find the content of a section, read the items after its heading:

```python
from docling.document_converter import DocumentConverter
from docling_core.types.doc import DocItem, SectionHeaderItem

doc = DocumentConverter().convert("https://arxiv.org/pdf/2206.01062").document

# The items of each section, in reading order: (heading, level, items).
sections: list[tuple[SectionHeaderItem, int, list[DocItem]]] = []
for item, _depth in doc.iterate_items():
    if isinstance(item, SectionHeaderItem):
        sections.append((item, item.level, []))
    elif sections:
        sections[-1][2].append(item)
```

Formatted text is in an `InlineGroup`: one run for each part with its own formatting, link, code or formula. A
paragraph with formatting is an `InlineGroup` in the body. A title, section header or list item with formatting has
`text=""`, and a leading `InlineGroup` child holds its runs. These `InlineGroup` children are the text of the item,
not content that follows it.

### Hierarchical structure

Earlier versions of some converters put the content of a section under its heading. To get this structure, set the
pipeline option `hierarchical_document_structure`:

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import ConvertPipelineOptions
from docling.document_converter import DocumentConverter, HTMLFormatOption

options = ConvertPipelineOptions(hierarchical_document_structure=True)
converter = DocumentConverter(
    format_options={InputFormat.HTML: HTMLFormatOption(pipeline_options=options)}
)
```

All pipeline options (for example `PdfPipelineOptions`) have the same field. With the option, the content of a section is under its heading, and
a section is under the heading of the section that contains it, by the heading levels. The example below shows the
items of the first page under the `title` item (`#/texts/1`).

![doc_hierarchy_1](../assets/docling_doc_hierarchy_1.png)

Know these limits of the hierarchical structure:

- It is only as good as the heading levels. In the output of the PDF and VLM pipelines, the levels come from a
  model. If all headings have the same level, all sections are siblings.
- A title or heading in the furniture (for example the `<title>` of an HTML page) is a section only for other
  furniture items. Body content does not go under it.
- Code that follows the children of a heading works only with the option. Code that reads the items after a heading
  and the heading levels works with both structures.

### Grouping

Groups contain other items, for example the items of a list. The group items are stored in the top-level `groups`
field. Below example (with `hierarchical_document_structure=True`) shows the items under the heading "Let's swim"
(`#/texts/5`): text items and groups, which contain the list elements.

![doc_hierarchy_2](../assets/docling_doc_hierarchy_2.png)

<!--
### Tables

TBD

### Pictures

TBD

### Provenance

TBD
 -->
