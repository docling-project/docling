# Docling

This file provides guidance to AI coding agents when working with code in this
repository.

## Communication

Use ASD-STE100 Simplified Technical English when you communicate with the user.
Use short sentences, active voice, and consistent terms. Keep code identifiers,
API names, and quoted source text exact. State the result and any limits clearly.

## Project overview

Docling is a Python SDK and CLI for converting PDFs, Office files, HTML,
Markdown, audio, images, XML, and other formats into a unified
`DoclingDocument` representation for downstream AI workflows.

## Project structure

```text
docling/                 # main Python package
docling/.agents/skills/  # usage skills shipped inside the package (see below)
packages/docling/        # full docling meta-package
packages/docling-slim/   # slim package readme
tests/                   # pytest suite and test data
docs/                    # MkDocs documentation and examples
scripts/                 # project maintenance scripts
```

## Skills

- **Development skills** (for contributors working *on* Docling) live in
  [`.agents/skills/`](.agents/skills/) at the repo root, e.g. `dignified-python`
  and `building-pydantic-ai-agents`.
  Select the applicable skills from the
  [task routes](.agents/skills/skill-router.json). For PR reviews and re-reviews,
  use [review](.agents/skills/review/SKILL.md) before you assess the changes.
- **Usage skills** (for agents *using* Docling to convert documents) are shipped
  inside the package at
  [`docling/.agents/skills/docling/`](docling/.agents/skills/docling/SKILL.md).
  They are packaged into the wheel/sdist so they are discoverable via
  `uvx`-style library skills once `docling` is installed. Keep them in sync with
  the CLI, the SDK (`PipelineOptions`), the Service Client, and the
  `docling-slim` extras when user-facing behavior changes.

## Key commands

```bash
make setup          # install CI-style dev environment
make test           # run pytest
make check          # run read-only local checks
make validate       # run mutating hooks on the current changeset
```

## Code standards

- Keep public APIs typed and compatible with Python 3.10+.
- Use `uv add` or project-local dependency patterns when dependencies change.
- Add focused tests for behavior changes; regenerate reference data only when
  conversion outputs intentionally change.
- Prefer structured models over loose dictionaries for durable schema-like data. Use Pydantic models or dataclasses when data crosses module boundaries, is serialized, or represents a stable contract. Exceptions may apply for internal datatypes and trivial data structures.
- Prefer `pathlib.Path` for path-handling code. Use `Path` operations instead of `os.path` in new or edited code unless an API explicitly requires string paths.
- Avoid `hasattr(...)`, broad `getattr(...)`, and similar attribute-probing patterns. These usually hide interface uncertainty. If such a check is genuinely required for compatibility with a documented third-party API, keep it narrowly scoped and explain in a comment.
- Do not add trivial or self-validating tests. Tests should verify meaningful application behavior, regressions, or integration boundaries, not restate assumptions about well-established library functionality or implementation details introduced only to validate the agent’s own code changes. Avoid mock-heavy tests unless mocking is the clearest way to exercise a real contract or failure mode.

## Document structure: flat

All backends must build the same `DoclingDocument` structure for the same
content. This structure is flat. Follow these rules in each backend and in each
change to a backend.

- Put titles, section headers, paragraphs, lists, tables, pictures, and other
  blocks as siblings, in reading order, under their container. A container is
  the body, the furniture, a group, a list item, or a table cell. Do not put the
  content of a section under its `TitleItem` or `SectionHeaderItem`. The heading
  level shows where a section starts and stops.
- An `InlineGroup` holds the runs of one paragraph. Each run is a `TextItem`
  with its own `formatting` and `hyperlink`. Keep the whitespace of the source
  in the run where the source has it.
- An `InlineGroup` that is a child of a text item is inline content of that
  item. Every `InlineGroup` child counts, not only the first. Thus, do not use
  an `InlineGroup` child for content that follows the item.
- A paragraph with one text run is one `TextItem`, with its formatting and
  link. A paragraph with multiple runs is an `InlineGroup`. Keep a sole
  inline code span in an `InlineGroup` so it stays distinct from a code block.
- A title, section header, or list item with one text run keeps its `text`,
  `formatting` and `hyperlink`. For multiple runs, a formula or a code span,
  set `text` to `""` and put the runs in a leading `InlineGroup` child.
- Build this structure in the parser. Do not build a nested structure and then
  call `DoclingDocument._flatten()` in the backend.
- In a flat document, `SectionHeaderItem.level` is the only record of the
  section depth. Set it from the source; do not count the nesting of items. The
  title is a `TitleItem` and is not a section level, so the highest section of
  the source is level 1. Keep a level that the source skips (for example
  `<h2>` then `<h4>`).
- The pipeline does not flatten the output: the backend gives the flat
  structure. With the pipeline option `hierarchical_document_structure=True`,
  the pipeline calls `_hierarchize()`: the content of a section is then under
  its heading. Do not add a backend option for this.

### Labels and captions

- Give a paragraph the label `DocItemLabel.TEXT`. Do not use
  `DocItemLabel.PARAGRAPH` in a backend.
- A caption is a `TextItem` with the label `DocItemLabel.CAPTION`. Each caption
  is in the `captions` of exactly one `FloatingItem` (a `PictureItem`,
  `TableItem`, `CodeItem`, ...). There is no caption without an owner.
  - Attach the caption to the item that it describes: give it as `caption=`
    to `add_picture` or `add_table`, or append its reference to `captions`.
  - When the source has an explicit caption but no item for it (for example
    the `<figcaption>` of a `<video>`, or `\captionof{table}` outside a
    float), add an empty item that owns the caption. Use the kind of item that
    the source gives (a table for a table caption), else a picture. Use
    `add_empty_owner` or `give_captions_an_owner` in
    `docling/backend/utils/captions.py`. The empty item comes just before its
    caption, in the same container and content layer.
  - Do not change the label of an explicit caption to `TEXT` to avoid an
    empty item. Only text that is not a caption in the source (for example an
    AsciiDoc block title on a paragraph or a list) is not a caption.
  - In a float with more than one caption or item (for example a figure with
    subfigures), a nested float keeps its own captions; the outer float takes
    only the captions that are still without an owner.

### Tests for the flat structure

`DoclingDocument._flatten()` must be a no-op on the output of every backend
and pipeline. The pipeline does not flatten, so the tests are the only check.

- Each ground-truth test checks the converted document two times:
  1. It compares the converted document with the ground truth.
  2. It applies `_flatten()` to a copy of the document. The copy must be
     exactly the same as the converted document. Then it compares the copy
     with the ground truth again, in the same way as step 1.
- `verify_document` and `check_conversion_result_v2` in
  `tests/verify_utils.py` do both steps. Use one of them in each new backend
  or pipeline test with a ground truth. A test that compares only an export
  (for example Markdown) calls `flattened_copy` and compares the export of the
  copy again.
- If step 2 fails, fix the backend. Do not call `_flatten()` in the backend
  or in the pipeline, and do not remove the check from the test.
- `tests/generate_flat_document.py` writes two documents from one content
  model in `tests/data/<format>/sources/`, for HTML, LaTeX, DOCX, Markdown,
  AsciiDoc, MediaWiki, JATS, ODT, and inline XBRL (in
  `tests/data/xbrl/ixbrl/`):
  - `flat_basic`: a title, headings, paragraphs, bold, italic, a link, and a
    list. Each backend must give the same tree and the same DocLang.
  - `flat_document`: the corner cases: all combinations of formatting, and
    inline code, formulas, and links in text, headings, nested lists, and
    table cells.
- Each `Format` in the generator has `limits` (features that the format
  cannot express, for example underline in Markdown) and `gaps` (features
  that the format can express but the backend loses). The generator writes
  `flat_document` without these features. Then
  `tests/test_flat_document_structure.py` checks that each backend gives the
  same tree and the same DocLang as the HTML backend for the same content,
  and compares the DocLang with
  `tests/data/<format>/groundtruth/flat_document.dclg`.
- The comparison with HTML cannot find an error that the HTML backend has
  too. Thus `HAND_WRITTEN` in `tests/test_flat_document_structure.py` has
  small documents with an expected tree that is written by hand, not taken
  from a backend: for example a heading with one italic run, or a list item
  with only a formula. Each format must give that tree. If you find an error
  that more than one backend has, add a document there.
- Each gap has a strict expected-failure test (`test_backend_gap`). If you fix
  a gap, remove it from `gaps`, run the generator, and regenerate the
  reference data. Do not add a gap to make a test pass: add a gap only for
  a backend limit that is out of scope, and give the reason.
- If you add a backend for a format with headings or inline formatting, add a
  writer and a `Format` to the generator. If you add a case, add it to the
  content model: each writer gets it. The test also converts each source in
  `tests/data` with its declarative backend, without the pipeline, and checks
  that `_flatten()` changes nothing, that no item has the label `PARAGRAPH`,
  and that each caption is in the `captions` of a floating item.

## Security: input documents are not trusted

- Do not trust a number that the document declares, such as a `colspan`, a
  repeat count, a cell range, or a point count. A small file can declare a very
  large value. Limit the value before you allocate memory or loop on it. For
  table spans, use `clamp_span` in `docling/backend/utils/table_spans.py`. For
  other values, add an explicit maximum.
- Read ZIP members only through `check_archive_limits` and `read_member` in
  `docling/backend/utils/archive_limits.py`. Apply limits for each document, not
  only for each member. Process a member one time, also when many items refer
  to it.
- Apply `max_image_pixels` before you decode or resize an image. Decode pages
  on demand. Permit only the expected Pillow formats.
- Parse XML with `resolve_entities=False, load_dtd=False, no_network=True`.
- Keep the work linear in the input size. Do not use nested quantifiers on
  document text. Do not query the full tree for each cell or item.
- Send each URL or path from a document through `ImageResourceLoader`. Each new
  code path must obey `enable_remote_fetch`, `enable_local_fetch`,
  `enable_remote_services`, and `allow_external_plugins`.
- Do not send configured headers or credentials to a host that a document names.
- An external program (LibreOffice, ffmpeg, Tectonic, a browser) must be opt-in.
  Set a timeout, use no shell, and restrict file and network access. A deny-list
  of commands is not sufficient.
- A new option must default to the safe value. Do not read configuration from
  the working directory. Do not set a remote endpoint as a default.
- Add a test with a small hostile input for each guard. The test must fail
  without the guard.

## When making changes

1. Keep edits scoped and consistent with the surrounding module.
2. Update docs/examples when user-facing behavior changes.
3. Run targeted tests for touched behavior.
4. For reference output changes, use `DOCLING_GEN_TEST_DATA=1 uv run pytest`
   and review generated data carefully.

## Before finishing

Run `make validate` before considering a task complete. If hooks modify files,
review the changes and rerun `make validate` until it passes cleanly. Also run
the affected tests for the files or behavior you changed. Use `make check` when
you need a read-only verification pass.
