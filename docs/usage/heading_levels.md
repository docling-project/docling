When Docling reads a PDF, the layout model tells it *this block is a section header* — but not how
deep that header sits in the document. Every heading therefore arrives at level 1, so a report
whose real structure runs `PART I` → `1. Definitions` → `1.1 Interpretation` → `(a)` comes out as
a flat stack of `#` headings. Everything downstream that leans on the hierarchy loses out too:
Markdown and DocTags exports, hierarchical chunking, and any table of contents you build yourself.

Docling can put those levels back. The heading-hierarchy stage runs right after reading order and
rewrites `SectionHeaderItem.level` from three signals it reads out of the document itself — no
extra model to run, nothing to download. It is **disabled by default**, because a wrong level is
worse than a missing one for pipelines already tuned around flat headings.

## Enable it

```python
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    HeadingHierarchyOptions,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

pipeline_options = PdfPipelineOptions()
pipeline_options.heading_hierarchy_options = HeadingHierarchyOptions(enabled=True)

converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
)
doc = converter.convert("report.pdf").document
print(doc.export_to_markdown())
```

On a paper with numbered sections, that turns a flat run of headings into (abridged):

```text
L1  TableFormer: Table Structure Understanding with Transformers.
L1  Abstract
L1  1. Introduction
L1  4. The TableFormer model
  L2  4.1. Model architecture.
L1  5. Experimental Results
  L2  5.1. Implementation Details
```

Levels show up wherever the hierarchy is expressed: `#`/`##`/`###` in Markdown, the
`section_header_level_N` tags in DocTags, and the heading path that the hierarchical chunker
attaches to every chunk. A runnable version of the above lives in
[the heading levels example](../examples/heading_levels.py).

## Where the levels come from

Three signals are consulted, and the first one that has something to say about a given heading
wins. Precedence is applied per heading, not per document, so a half-finished outline or a
document that numbers only its top sections still gets the best available answer everywhere else.

| Order | Signal | Option | Reads |
| ----- | ------ | ------ | ----- |
| 1 | Bookmarks | `use_bookmarks` | the PDF outline / table of contents |
| 2 | Numbering | `use_numbering` | the marker at the start of the heading text |
| 3 | Visual style | `use_style` | font size, weight, slant and letter case of the heading |

### Bookmarks

If the PDF carries an outline, that outline *is* the author's own declared hierarchy, so it is
treated as authoritative. Docling matches each bookmark to a detected heading by title and page,
comparing them with and without their numbering prefix — a bookmark reading "Definitions" still
finds the heading "1.1 Definitions", and a truncated bookmark still finds its full heading.
`bookmark_match_threshold` sets how close the titles have to be before Docling believes the match.

Two things are worth knowing about this pass:

- Layout models sometimes classify a heading as a list item. When such an item matches a bookmark
  confidently, it is **promoted** to a section header, keeping its number, text and position. It
  leaves its list, which is split at that place. Apart from the opt-in demotion described below,
  this is the only structural change the stage makes.
- Bookmarks that match nothing are simply dropped. A stale or partial outline can only add
  correct levels, never take away the ones numbering and style would have found. The opt-in
  demotion described below is the exception.

!!! note "Which backends supply bookmarks"

    The pypdfium2 and docling-parse backends both return the title, depth, target page and
    vertical position of each bookmark. An entry without a resolvable target page is matched by
    title alone, with a stricter similarity threshold to compensate. Backends with no embedded
    outline, image inputs among them, report nothing and the stage moves on to numbering.

#### Demoting headings that a complete outline leaves out

The layout model sometimes labels a line as a section header when it is not one: a running
header, a bold lead-in, a theorem label. When the PDF has a complete outline, the outline already
says which headings are real. Set `demote_unmatched_headings=True` to turn every detected heading
that matches no bookmark into plain text in that case. Matched headings keep the bookmark level as
usual, and standard unnumbered headings that outlines often skip (Abstract, Keywords,
Acknowledgements, References, Bibliography, Appendix) are always kept, also when they are set with
letter spacing (`A B S T R A C T`). A heading also counts as matched when its section number
or its title belongs to a bookmark that matched no heading, because a bookmark title can differ
from the printed heading (for example, unresolved LaTeX references in the bookmark) and a
bookmark can point to another page.

Many outlines are partial, so Docling demotes nothing unless the outline looks complete. All of
these must be true:

- the outline has more than one level (a flat outline usually lists only the chapters);
- every detected heading with a dotted number, such as `2.1`, matches a bookmark;
- at least half of the detected headings match a bookmark;
- no two of the headings to demote share a heading-like style: larger than the body text, bold,
  or set in a font face other than the body text's (this also catches bold and italic fonts whose
  names carry no readable style, such as the TeX font `CMBX10`). A family of such headings usually
  means that the outline omits a level. Without font names (OCR text, the pypdfium2 backend),
  every heading counts as heading-like.

These checks cannot prove that the outline is complete. A real heading still becomes text when it
is the only one that the outline omits, or when the omitted headings are set like body text
without a dotted number. The document title, which outlines seldom list, usually becomes text too.

The option is off by default and never promotes body text. Its style check compares the headings
with the body text, so with the option on the pipeline keeps all text lines of each page (not the
characters or words) until the stage has run. You do not need `generate_parsed_pages=True`.

```python
pipeline_options.heading_hierarchy_options = HeadingHierarchyOptions(
    enabled=True,
    demote_unmatched_headings=True,
)
```

### Numbering

For everything the outline does not cover, the leading marker of the heading text is the most
reliable signal — on legal and regulatory documents far more reliable than styling, which tends to
be uniform throughout. Docling recognizes keyword markers (`PART`, `TITLE`, `BOOK`, `DIVISION`, `SUBDIVISION`, `CHAPTER`,
`ARTICLE`, `SECTION`, `CLAUSE`, `SCHEDULE`, `ANNEX`, `APPENDIX`, `RULE`, `§`), Roman and Arabic
numerals, dotted decimals and parenthesized letters, and ranks them in this default order:

```text
part  →  chapter  →  division  →  subdivision  →  article  →  roman_u  →  arabic  →  alpha_u  →  alpha_l  →  roman_l
PART I   CHAPTER 1   DIVISION I   SUBDIVISION A   ARTICLE 1     I.          1.          A.          (a)         (i)
```

`DIVISION` and `SUBDIVISION` are ordinary words too, so they are read as markers only when a number, letter, or Roman numeral follows.
The other keywords are also ordinary words. They are read as markers when they stand alone (`APPENDIX`, `Annex:`), or when the next word contains a digit (`Rule 12(b)`), is a letter or a Roman numeral, or is a number word (`CHAPTER ONE`).
For example, `Rule Definition` and `Part-Year Method` are not markers.

The default order places `part`/`title` above `division`; in codes where a `Division` sits above a `Title` (some US omnibus acts), reorder with `numbering_schemes` so `division` comes first.

If you pinned a custom `numbering_schemes` from before `division`/`subdivision` existed, add the two families to your list, or those headings fall to the lowest rank.

Dotted decimals share the `arabic` rank and sort by their depth, so `1.1` lands one level below
`1.` and `1.1.1` one below that. If your documents follow a different convention, reorder the
scheme names with `numbering_schemes` (highest level first).

A lone `I.` is genuinely ambiguous — Roman one, or the ninth letter? The markers around it decide
first: `V.` after `IV.` is Roman five, and `I.` between `H.` and `J.` is the ninth letter, also in a
document that has both Roman sections and lettered subsections. When they do not decide, Docling
looks at the rest of the document: if unambiguous Roman markers (`II.`, `III.`) appear elsewhere it
reads as Roman, if unambiguous letters (`B.`, `F.`) appear it reads as alpha, and with no evidence
either way `I`/`i` default to Roman, which is the common legal case.

#### Keywords in other languages

The built-in keywords are English. Digits, Roman numerals and `§` work in any language, but a
heading such as `Rozdział 1` or `Art. 5` carries its level in a word that Docling does not know.
`numbering_keywords` adds words to the scheme families:

```python
HeadingHierarchyOptions(
    enabled=True,
    numbering_keywords={"chapter": ["rozdział"], "article": ["art.", "artykuł"]},
)
```

The added words follow the rules of the built-in ones:

- Letter case does not matter, and accented letters match in composed and decomposed form.
- A word is a marker when it stands alone (`Załącznik`) or when an enumerator follows
  (`Rozdział 1`, `ROZDZIAŁ II`). `Rozdział ogólny` is not a marker.
- A word added to `division` or `subdivision` is a marker only when an enumerator follows. Use
  these two families for words that are also common nouns.
- Write the dot of an abbreviation as part of the word. `art.` reads `Art. 5` and `Art.5` as
  keyword plus enumerator, and it does not read `Art. Deco` as a marker.

Many legal traditions have more keyword levels than the five built-in families. A key that is not
a built-in family defines a new one, and `numbering_schemes` gives it a place:

```python
HeadingHierarchyOptions(
    enabled=True,
    numbering_keywords={
        "tytul": ["tytuł"],
        "dzial": ["dział"],
        "rozdzial": ["rozdział"],
        "oddzial": ["oddział"],
        "article": ["art.", "artykuł"],
    },
    numbering_schemes=[
        "tytul", "dzial", "rozdzial", "oddzial", "article",
        "roman_u", "arabic", "alpha_u", "alpha_l", "roman_l",
    ],
)
```

A new family that `numbering_schemes` does not list is an error, because it would have no place
in the hierarchy.

A word that you list replaces its built-in family. `Section` is built into the `article` family,
but in EU acts a Section holds Articles. Move the word to a family of its own:

```python
HeadingHierarchyOptions(
    enabled=True,
    numbering_keywords={"section": ["section"]},
    numbering_schemes=[
        "part", "chapter", "section", "article",
        "roman_u", "arabic", "alpha_u", "alpha_l", "roman_l",
    ],
)
```

Some documents spell the number (`DZIAŁ PIERWSZY`, `TÍTULO PRIMERO`, `Article premier`). The
built-in number words are English, so add the ones your documents use:

```python
HeadingHierarchyOptions(
    enabled=True,
    numbering_keywords={"part": ["dział"]},
    numbering_number_words=["pierwszy", "drugi", "trzeci"],
)
```

!!! note "Enumerator before the keyword"

    A keyword marker starts with the keyword. Headings that put the enumerator first, such as
    `Erster Teil` or `第一章`, are not read as keyword markers.

### Visual style

Headings with neither a bookmark match nor a recognizable marker fall back to how they look on the
page. They are ranked by font size first and then — when `use_font_style` is on — by weight, slant
and letter case, so headings that share a size are still separated: bold above regular, upright
above italic, all caps above mixed case.

When the document also has numbered headings, the style rank of an unnumbered heading is not used
as its level directly. Style and numbering each count their levels from 1, so style level 3 and
numbering level 3 are not necessarily the same depth. Docling therefore compares the style of each
unnumbered heading with the typical style of the numbered headings at each level:

| The unnumbered heading is styled… | It gets… |
| --------------------------------- | -------- |
| like the numbered headings of one level | that level |
| between the styles of two levels | the upper of the two, so the numbered headings after it nest below it |
| more prominently than every numbered heading | the top level |
| less prominently than every numbered heading | a level below the deepest numbered level |

The numbered headings keep their levels. For example, a title set between `II. General Terms` and
the `1.`, `2.`, `3.` sections that follow it gets the level of `II.`, so the sections nest below it
and not beside it. This placement needs at least two numbered headings with a known style. A
single numbered heading, such as `U.S. Citizens` read as the letter marker `U.`, does not set the
scale for the others.

A document can also style its levels out of order, for example a list of `Chapter 2: …` entries
in small print before large `1.` sections, or a large `5.1.2 Release Notes` title before them. When
a deeper level is more prominent than a level above it, Docling counts the numbered headings on
both sides. If fewer of them support the deeper level, it does not place other headings.

Font size deserves a word of explanation. Docling measures a heading's size as the median height
of the text cells under it, which is the height of the glyphs actually on that line rather than
the declared point size. "Securing and protecting" therefore measures a couple of points taller
than "Contents" in the very same font, purely because of the descenders. Treating every distinct
height as its own level would invent levels out of that noise, so sizes within
`style_size_tolerance` (5% by default) are merged into one. That merging is also what gives weight
and slant something to do: with every heading alone in its own size bucket, a tie-breaker never
runs.

Weight and slant are read from the embedded PDF font names — `Helvetica-Bold`,
`NKDKGK+HelveticaNeueLTPro-Bd`, `Times-Italic`. Nothing standardizes how style is encoded in that
string, only foundry convention, so the parser is deliberately conservative: it matches style
words as whole tokens and honors abbreviations only when they form a complete part of the name.
`Avenir-Book` is a regular weight while the family `Bookman` is not, and the `LT` in
`HelveticaNeueLTPro` is a foundry tag rather than "light". A name it cannot read leaves the
heading at regular weight, and the ranking quietly degrades to font size alone.

!!! note "Scanned pages and OCR"

    OCR produces no font metadata, so weight and slant are unavailable on scanned documents and
    the style signal ranks by size only. Bookmarks and numbering are unaffected.

## Levels are relative to the document

Docling does not assign absolute depths. It collects the distinct signals actually present and
compresses them into contiguous levels, so a document that starts at `1.` starts at level 1
instead of being pushed down by a `PART` that never appears:

| Headings | Levels |
| -------- | ------ |
| `I. Introduction`, `1. Background`, `2. Motivation`, `II. Methods` | 1, 2, 2, 1 |
| `1. A`, `1.1 B`, `1.1.1 C` | 1, 2, 3 |
| `PART I`, `1.`, `1.1`, `(a)`, `(b)`, `(i)`, `(ii)` | 1, 2, 3, 4, 4, 5, 5 |

The third row is also where the ambiguity rule shows up: it is the `(ii)` that makes `(i)` Roman.
Drop it and the lone `(i)` reads as the letter *i*, landing at the same level as `(a)`.

The same compression applies to style: if every heading in a document is bold, weight adds no
levels at all. In a document that mixes numbered and unnumbered headings, the unnumbered ones are
placed on the numbering levels, as [Visual style](#visual-style) describes. Levels deeper than
`max_level` (6 by default) are clamped.

## What the stage changes

It rewrites `SectionHeaderItem.level`, and — only through a confident bookmark match — promotes a
mis-classified list item to a section header outside the list. With `demote_unmatched_headings`, it
also turns headings that a complete outline does not list into text items. It never adds, removes or
reorders anything else, and a heading for which no signal applies keeps the level it already had.
Enable the stage on a document where nothing is recognizable and the output is exactly what you had
before.

## Options

All of these live on `HeadingHierarchyOptions`, set as
`PdfPipelineOptions.heading_hierarchy_options`.

| Option | Default | Description |
| ------ | ------- | ----------- |
| `enabled` | `False` | Master switch for the stage. |
| `use_bookmarks` | `True` | Use the PDF outline as the authoritative signal. |
| `use_numbering` | `True` | Use the leading numbering marker of the heading text. |
| `use_style` | `True` | Fall back to the heading's visual style. |
| `use_font_style` | `True` | Refine the style fallback with font weight, slant and all-caps detection. Ignored when `use_style` is off. |
| `style_size_tolerance` | `0.05` | Relative difference below which two font sizes count as one. Higher merges more sizes into a single level. |
| `numbering_schemes` | `None` | Override the scheme precedence, highest level first. |
| `numbering_keywords` | `{}` | Extra keyword markers, as a mapping from a scheme family to its words. A new family name must be in `numbering_schemes`. |
| `numbering_number_words` | `[]` | Extra number words that count as the enumerator after a keyword. |
| `max_level` | `6` | Deepest level assigned; anything deeper is clamped. |
| `bookmark_match_threshold` | `0.8` | Minimum title similarity (0–1) for a bookmark to claim a heading. Higher is stricter. |
| `demote_unmatched_headings` | `False` | When the outline looks complete, demote headings that match no bookmark to text. |

Signals can be switched off individually, which is worth doing when you know what your corpus
looks like. Legal filings with immaculate numbering and erratic typography do better with
`use_style=False`; a design report with no numbering at all leans entirely on style.

```python
pipeline_options.heading_hierarchy_options = HeadingHierarchyOptions(
    enabled=True,
    use_style=False,  # bookmarks and numbering only
    max_level=4,
)
```

!!! note "Parsed pages and the style signal"

    The style fallback reads the text lines of the headings from the parsed PDF cells. The
    pipeline keeps only those lines until the heading-hierarchy stage has run, so you do not need
    `generate_parsed_pages=True`. Set it only if you want the full parsed pages in the result.
    With `demote_unmatched_headings`, it keeps all text lines of each page instead, because the
    demotion compares the headings with the body text.

## From the command line

```console
docling --heading-hierarchy report.pdf
```

The flag turns the stage on with the default options. `docling convert-remote` accepts the same
flag and forwards it to the service as `do_pdf_heading_hierarchy`.

## Through the API server

[docling-serve](./api_server/index.md) exposes the same feature as `do_pdf_heading_hierarchy`,
with the fine-tuning under `pdf_heading_hierarchy_options`. The nested `enabled` flag is set for
you from `do_pdf_heading_hierarchy`, so you only send the options you actually want to change:

```json
{
  "do_pdf_heading_hierarchy": true,
  "pdf_heading_hierarchy_options": {
    "use_bookmarks": false,
    "max_level": 4
  }
}
```

## Applying it to a document you already have

The inference itself does not need a pipeline. `HeadingHierarchyModel.assign_heading_levels()`
works on a plain `DoclingDocument`, which is handy for re-levelling a document you converted
earlier, or for trying out scheme orders without re-running layout:

```python
from docling.datamodel.pipeline_options import HeadingHierarchyOptions
from docling.models.stages.heading_hierarchy.heading_hierarchy_model import (
    HeadingHierarchyModel,
)

model = HeadingHierarchyModel(options=HeadingHierarchyOptions(use_style=False))
model.assign_heading_levels(doc)  # modifies doc in place
```

With no parsed pages and no outline to hand, only numbering can apply, so `use_style=False` simply
says so explicitly. Pass `parsed_pages=` and `outline=` if you have them.
