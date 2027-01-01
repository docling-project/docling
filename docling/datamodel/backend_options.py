# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from enum import Enum
from pathlib import Path, PurePath
from typing import Annotated, Literal, Optional, Union
from urllib.parse import urlparse

from pydantic import (
    AnyHttpUrl,
    AnyUrl,
    BaseModel,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    PrivateAttr,
    SecretStr,
    conint,
    field_validator,
    model_validator,
)

# Default limit on the pixels of one decoded image or image frame. It is the
# default of Pillow's ``Image.MAX_IMAGE_PIXELS`` (about 268 MB once decoded to
# RGB), fixed here so that the limit does not depend on global Pillow state.
DEFAULT_MAX_IMAGE_PIXELS = 89_478_485


class BaseBackendOptions(BaseModel):
    """Common options for all declarative document backends."""

    enable_remote_fetch: bool = Field(
        False, description="Enable remote resource fetching."
    )
    enable_local_fetch: bool = Field(
        False, description="Enable local resource fetching."
    )


class DeclarativeBackendOptions(BaseBackendOptions):
    """Default backend options for a declarative document backend."""

    kind: Literal["declarative"] = Field("declarative", exclude=True, repr=False)


class TextBackendOptions(BaseBackendOptions):
    """Options common to the backends that decode a whole file as plain text."""

    encoding: Optional[str] = Field(
        None,
        description=(
            "Character encoding of the document, as a Python codec name such as "
            '"shift_jis" or "koi8-r". When set, the file is decoded with it and '
            "nothing is guessed. When unset, a byte-order mark is honoured, then "
            "UTF-8 is tried, then cp1252; anything else raises."
        ),
    )


class MediaWikiBackendOptions(BaseBackendOptions):
    """Options for MediaWiki wikitext conversion."""

    kind: Literal["mediawiki"] = Field("mediawiki", exclude=True, repr=False)
    reference_mode: Literal["omit", "inline", "list"] = Field(
        "omit", description="Omit references, render inline, or render a numbered list."
    )
    preserve_bold: bool = Field(True, description="Preserve bold inline formatting.")
    preserve_italic: bool = Field(
        True, description="Preserve italic inline formatting."
    )
    max_total_bytes: PositiveInt = Field(
        512 * 1024 * 1024, description="Maximum decompressed input size in bytes."
    )
    max_file_bytes: PositiveInt = Field(
        16 * 1024 * 1024, description="Maximum standalone wikitext size in bytes."
    )
    max_page_chars: PositiveInt = Field(
        4 * 1024 * 1024, description="Maximum wikitext characters per page revision."
    )
    max_total_tokenizer_work: PositiveInt = Field(
        32 * 1024 * 1024,
        description="Maximum wikitext tokenizer work units per input file.",
    )
    max_inline_reference_bytes: PositiveInt = Field(
        16 * 1024 * 1024,
        description="Maximum rendered inline reference bytes per input file.",
    )


class CsvBackendOptions(TextBackendOptions):
    """Options specific to the CSV backend."""

    kind: Literal["csv"] = Field("csv", exclude=True, repr=False)


class CalendarBackendOptions(TextBackendOptions):
    """Options specific to the iCalendar backend."""

    kind: Literal["calendar"] = Field("calendar", exclude=True, repr=False)


class AsciiDocBackendOptions(TextBackendOptions):
    """Options specific to the AsciiDoc backend."""

    kind: Literal["asciidoc"] = Field("asciidoc", exclude=True, repr=False)
    fetch_images: Annotated[
        bool,
        Field(
            description=(
                "Whether the backend should access remote or local resources to parse "
                "images in the AsciiDoc document."
            )
        ),
    ] = False
    source_uri: Annotated[
        AnyUrl | PurePath | None,
        Field(
            description=(
                "The URI that originates the AsciiDoc document. If provided, the backend "
                "will use it to resolve relative image paths."
            ),
        ),
    ] = None
    capture_comments: Annotated[
        bool,
        Field(
            description=(
                "Whether to keep AsciiDoc comments (`//` lines and `////` blocks) in "
                "the notes content layer, which exports leave out by default. When "
                "disabled, comments are dropped."
            )
        ),
    ] = True


class HTMLBackendOptions(BaseBackendOptions):
    """Options specific to the HTML backend.

    This class can be extended to include options specific to HTML processing.
    """

    kind: Literal["html"] = Field("html", exclude=True, repr=False)
    render_page: bool = Field(
        False,
        description=(
            "Render HTML in a headless browser to capture page images and "
            "element bounding boxes."
        ),
    )
    render_page_width: int = Field(
        794, description="Render page width in CSS pixels (A4 @ 96 DPI)."
    )
    render_page_height: int = Field(
        1123, description="Render page height in CSS pixels (A4 @ 96 DPI)."
    )
    render_page_orientation: Literal["portrait", "landscape"] = Field(
        "portrait", description="Render page orientation."
    )
    render_print_media: bool = Field(
        True, description="Use print media emulation when rendering."
    )
    render_wait_until: Literal["load", "domcontentloaded", "networkidle"] = Field(
        "networkidle",
        description="Playwright wait condition before extracting the DOM.",
    )
    render_wait_ms: int = Field(
        0, description="Extra delay in milliseconds after load."
    )
    render_device_scale: float = Field(
        1.0, description="Device scale factor for rendering."
    )
    page_padding: int = Field(
        0,
        description=(
            "Padding in CSS pixels applied to the HTML body before rendering."
        ),
    )
    render_full_page: bool = Field(
        False,
        description=("Capture a single full-height page image instead of paginating."),
    )
    render_dpi: int = Field(
        96, description="DPI used for page images created from rendering."
    )
    fetch_images: bool = Field(
        False,
        description=(
            "Whether the backend should access remote or local resources to parse "
            "images in an HTML document."
        ),
    )
    source_uri: Optional[Union[AnyUrl, PurePath]] = Field(
        None,
        description=(
            "The URI that originates the HTML document. If provided, the backend "
            "will use it to resolve relative paths in the HTML document."
        ),
    )
    headers: Annotated[
        dict[str, str] | None,
        Field(
            description=(
                "HTTP headers to include when fetching remote images. Use for "
                "authentication (e.g., API keys, bearer tokens) or custom headers "
                "required by image servers. They are only sent to the origins in "
                "`headers_allowed_origins`, and are dropped on redirects to other "
                "origins."
            ),
            examples=[{"Authorization": "Bearer TOKEN"}, {"X-API-Key": "your-api-key"}],
            repr=False,
        ),
    ] = None
    headers_allowed_origins: Annotated[
        list[str] | None,
        Field(
            description=(
                "Origins (scheme, host and optional port, e.g. "
                "`https://cdn.example.com`) that receive `headers`. When None, "
                "headers are only sent to the origin of the source document "
                "(`source_uri`); for local files and streams without a remote "
                "`source_uri` they are then not sent at all."
            ),
            examples=[["https://example.com", "https://cdn.example.com:8443"]],
        ),
    ] = None
    add_title: bool = Field(
        True, description="Add the HTML title tag as furniture in the DoclingDocument."
    )
    infer_furniture: bool = Field(
        True, description="Infer all the content before the first header as furniture."
    )
    max_image_data_base64_bytes: PositiveInt = Field(
        20 * 1024 * 1024,  # 20 MB
        description="The maximum number of base64 data bytes that the backend will accept.",
    )
    max_remote_image_bytes: PositiveInt = Field(
        20 * 1024 * 1024,  # 20 MB
        description="The maximum number of bytes for remote image downloads.",
    )
    max_image_pixels: PositiveInt = Field(
        DEFAULT_MAX_IMAGE_PIXELS,
        description=(
            "The maximum number of pixels (width x height) of an embedded or "
            "fetched image. Larger images are skipped with a warning."
        ),
    )
    max_redirects: Annotated[int, Field(ge=0)] = Field(
        5,
        description="Maximum number of HTTP redirects to follow when fetching remote resources. Set to 0 to disable redirects.",
    )

    @field_validator("headers_allowed_origins")
    @classmethod
    def _check_origins(cls, value: list[str] | None) -> list[str] | None:
        for origin in value or []:
            parsed = urlparse(origin)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError(
                    f"Invalid origin {origin!r}: expected an http(s) URL such as "
                    "'https://cdn.example.com'"
                )
        return value


class MarkdownBackendOptions(TextBackendOptions):
    """Options specific to the Markdown backend."""

    kind: Literal["md"] = Field("md", exclude=True, repr=False)
    fetch_images: bool = Field(
        False,
        description=(
            "Whether the backend should access remote or local resources to parse "
            "images in the markdown document."
        ),
    )
    source_uri: Optional[Union[AnyUrl, PurePath]] = Field(
        None,
        description=(
            "The URI that originates the markdown document. If provided, the backend "
            "will use it to resolve relative paths in the markdown document."
        ),
    )
    max_image_data_base64_bytes: PositiveInt = Field(
        20 * 1024 * 1024,  # 20 MB
        description="The maximum number of base64 data bytes that the backend will accept.",
    )
    max_image_pixels: PositiveInt = Field(
        DEFAULT_MAX_IMAGE_PIXELS,
        description=(
            "The maximum number of pixels (width x height) of an embedded or "
            "fetched image. Larger images are skipped with a warning."
        ),
    )


class JatsBackendOptions(BaseBackendOptions):
    """Options specific to the JATS XML backend."""

    kind: Literal["xml_jats"] = Field("xml_jats", exclude=True, repr=False)
    fetch_images: bool = Field(
        False,
        description=(
            "Whether the backend should access local resources to parse figure "
            "images in a JATS document."
        ),
    )
    source_uri: Optional[Union[AnyUrl, PurePath]] = Field(
        None,
        description=(
            "The URI that originates the JATS document. If provided, the backend "
            "will use it to resolve relative figure paths."
        ),
    )


class EpubBackendOptions(BaseBackendOptions):
    """Options specific to the EPUB backend."""

    kind: Annotated[Literal["epub"], Field(exclude=True, repr=False)] = "epub"
    fetch_images: Annotated[
        bool, Field(description="Whether to fetch and process images from the EPUB.")
    ] = False
    max_total_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "Maximum cumulative size in bytes of the content documents read "
                "from the EPUB archive, and of all data extracted from it for "
                "image processing"
            )
        ),
    ] = 100 * 1024 * 1024  # 100 MB
    max_file_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "Maximum size in bytes for any single file read or extracted "
                "from the EPUB archive"
            )
        ),
    ] = 10 * 1024 * 1024  # 10 MB
    max_member_count: Annotated[
        PositiveInt, Field(description="Maximum number of archive members to process")
    ] = 1000


class JupyterNotebookBackendOptions(BaseBackendOptions):
    """Options specific to the Jupyter notebook (.ipynb) backend.

    Images embedded in the notebook (cell outputs and Markdown cell
    attachments) are always decoded, within the limits below. Remote images
    that a Markdown cell links to are fetched only when ``enable_remote_fetch``
    is set. Local image paths are not read.
    """

    kind: Annotated[Literal["ipynb"], Field(exclude=True, repr=False)] = "ipynb"
    include_outputs: Annotated[
        bool,
        Field(
            description=(
                "Add the stored outputs of code cells (text, images, tables, "
                "formulas and errors) after each cell."
            )
        ),
    ] = True
    include_raw_cells: Annotated[
        bool, Field(description="Add the content of raw cells as text.")
    ] = True
    max_image_data_base64_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "The maximum number of decoded bytes of one embedded image. "
                "Larger images are skipped with a warning."
            )
        ),
    ] = 20 * 1024 * 1024  # 20 MB
    max_image_pixels: Annotated[
        PositiveInt,
        Field(
            description=(
                "The maximum number of pixels (width x height) of an embedded "
                "image. Larger images are skipped with a warning."
            )
        ),
    ] = DEFAULT_MAX_IMAGE_PIXELS
    max_output_chars: Annotated[
        PositiveInt,
        Field(
            description=(
                "The maximum number of characters kept from one text output, "
                "such as a long log. The rest is cut off and marked as truncated."
            )
        ),
    ] = 100_000


class PdfBackendOptions(BaseBackendOptions):
    """Backend options for pdf document backends."""

    _materialize_char_cells: bool = PrivateAttr(default=False)

    kind: Literal["pdf"] = Field("pdf", exclude=True, repr=False)
    password: Optional[SecretStr] = None
    enforce_same_font: bool = Field(
        True,
        description=(
            "Whether docling-parse should split text cells at font boundaries. "
            "Disable this when PDFs use separate fonts for base glyphs and "
            "diacritics that should remain in the same text cell."
        ),
    )
    do_char_normalization: bool = Field(
        True,
        description=(
            "Passed to docling-parse `DecodeConfig.do_char_normalization`. "
            "When enabled, docling-parse normalizes some Unicode characters "
            "in the extracted text, for example dash and minus variants "
            "become '-'. Disable this to keep the characters as the PDF "
            "encodes them."
        ),
    )
    include_bitmap_images: bool = Field(
        False,
        description=(
            "Whether docling-parse should decode the bytes of the bitmap images "
            "embedded in the page, in addition to their bounding boxes. Needed to "
            "extract native picture images (e.g. by the native PDF pipeline); "
            "decoding costs time and memory, so it is off by default."
        ),
    )
    max_image_pixels: PositiveInt = Field(
        DEFAULT_MAX_IMAGE_PIXELS,
        description=(
            "The maximum number of pixels (width x height) of one page of an "
            "image input, such as one frame of a multi-page TIFF, or of one "
            "METS-GBS page. Used by the image and METS-GBS backends; a larger "
            "page is rejected."
        ),
    )


class ThreadedDoclingParseBackendOptions(PdfBackendOptions):
    """Options specific to the threaded docling-parse backend."""

    kind: Literal["threaded-docling-parse"] = Field(
        "threaded-docling-parse", exclude=True, repr=False
    )
    parser_threads: Optional[PositiveInt] = Field(
        None,
        description=(
            "Number of parser threads to use for the threaded docling-parse backend. "
            "If unset, the backend falls back to global accelerator thread settings."
        ),
    )
    max_concurrent_results: Optional[PositiveInt] = Field(
        None,
        description=(
            "Maximum number of decoded pages the threaded docling-parse backend buffers "
            "ahead of the pipeline before its workers pause. Each buffered page holds its "
            "decoded content and rendered image in memory, so lowering this bounds peak "
            "memory on large or image-heavy PDFs. If unset, the docling-parse default is used."
        ),
    )
    render_pages: bool = Field(
        True,
        description=(
            "Whether the parser should also render a page image while decoding a page. "
            "Rendering is what makes page images available; turn it off to parse the "
            "text and image content only, at which point requesting a page image fails."
        ),
    )
    render_scale: PositiveFloat = Field(
        1.0,
        description=(
            "Raster scale in pixels per point of the page image rendered while decoding "
            "(1.0 renders at 72 DPI, 2.0 at 144 DPI). Set it to the scale the page images "
            "are consumed at, so pages are not rendered a second time on request."
        ),
    )
    release_native_memory_every_n_pages: conint(ge=0) = Field(
        128,
        description=(
            "Release native parser memory after every N decoded pages in the "
            "threaded docling-parse backend. Set to 0 to disable native-memory "
            "release."
        ),
    )


class MetsGbsBackendOptions(PdfBackendOptions):
    """Options specific to the METS-GBS document backend."""

    kind: Annotated[Literal["mets-gbs"], Field(exclude=True, repr=False)] = "mets-gbs"  # type: ignore[assignment]
    max_total_bytes: Annotated[
        PositiveInt,
        Field(
            description="Maximum cumulative size in bytes of all data extracted from the archive during processing"
        ),
    ] = 300 * 1024 * 1024
    max_file_bytes: Annotated[
        PositiveInt,
        Field(
            description="Maximum size in bytes for any single file extracted from the archive"
        ),
    ] = 10 * 1024 * 1024
    max_member_count: Annotated[
        PositiveInt, Field(description="Maximum number of archive members to process")
    ] = 1000


class IWorkBackendOptions(BaseBackendOptions):
    """Options specific to the Apple iWork document backends."""

    kind: Annotated[Literal["iwork"], Field(exclude=True, repr=False)] = "iwork"
    max_total_bytes: Annotated[
        PositiveInt,
        Field(
            description="Maximum cumulative size in bytes of all data read from the iWork archive during processing"
        ),
    ] = 300 * 1024 * 1024
    max_file_bytes: Annotated[
        PositiveInt,
        Field(
            description="Maximum size in bytes for any single member read from the iWork archive"
        ),
    ] = 100 * 1024 * 1024
    max_member_count: Annotated[
        PositiveInt, Field(description="Maximum number of archive members to inspect")
    ] = 5000
    sheet_names: Annotated[
        Optional[list[str]],
        Field(
            description=(
                "An optional list of sheet names to include when converting a "
                "Numbers spreadsheet. When set, only sheets whose names appear "
                "in this list will be processed. Sheet names are matched "
                "case-sensitively. Set to None (default) to include all sheets. "
                "Ignored by the Pages backend, which has no sheets."
            )
        ),
    ] = None
    render_chart_images: Annotated[
        bool,
        Field(
            description=(
                "Whether to render an image for each chart in a Keynote "
                "presentation or a Numbers spreadsheet and attach it to the "
                "chart PictureItem. Neither app stores a picture of a chart, so "
                "the chart is rebuilt from the data read out of the document as "
                "a single-chart Office document and "
                "rasterized with LibreOffice, the route the Office backends "
                "render their charts by. The image has the chart's kind, data "
                "and title but not its colours or fonts, and a chart with no "
                "Office equivalent (mixed, two-axis, bubble or interactive) "
                "gets none. Opt-in (default False) because it requires "
                "LibreOffice and inflates the output size. Charts always keep "
                "their classification and data regardless of this option."
            )
        ),
    ] = False


class MsExcelBackendOptions(BaseBackendOptions):
    """Options specific to the MS Excel backend."""

    kind: Literal["xlsx"] = Field("xlsx", exclude=True, repr=False)
    treat_singleton_as_text: bool = Field(
        False,
        description=(
            "Whether to treat singleton cells (1x1 tables with empty neighboring "
            "cells) as TextItem instead of TableItem."
        ),
    )

    parse_charts: bool = Field(
        True,
        description=(
            "Whether to parse native charts embedded in worksheets and chart "
            "sheets. Each chart becomes a PictureItem classified by chart type "
            "(bar, line, pie, scatter) and carrying the chart's underlying data "
            "reconstructed as a table. Set to False to skip chart parsing."
        ),
    )

    render_chart_images: bool = Field(
        False,
        description=(
            "Whether to render an image for each native chart and attach it to "
            "the chart PictureItem. The chart is isolated into a temporary "
            "workbook and rasterized with LibreOffice, the same external tool "
            "used for EMF/WMF images. Opt-in (default False) because it "
            "requires a LibreOffice installation and inflates the output size. "
            "Only takes effect when parse_charts is True."
        ),
    )

    gap_tolerance: int = Field(
        0,
        description=(
            "The tolerance (in number of empty rows/columns) for merging nearby "
            "data clusters into a single table. Default is 0 (strict)."
        ),
    )
    sheet_names: Optional[list[str]] = Field(
        None,
        description=(
            "An optional list of sheet names to include in conversion. "
            "When set, only sheets whose names appear in this list will be processed. "
            "Sheet names are matched case-sensitively. "
            "Set to None (default) to include all sheets."
        ),
    )
    max_total_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "Maximum cumulative decompressed size in bytes of all members of "
                "the XLSX archive. The archive is checked before it is parsed."
            )
        ),
    ] = 512 * 1024 * 1024
    max_file_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "Maximum decompressed size in bytes of any single member of the "
                "XLSX archive."
            )
        ),
    ] = 128 * 1024 * 1024
    max_member_count: Annotated[
        PositiveInt,
        Field(description="Maximum number of members in the XLSX archive"),
    ] = 10_000


class MsPowerpointBackendOptions(BaseBackendOptions):
    """Options specific to the MS PowerPoint backend."""

    kind: Literal["pptx"] = Field("pptx", exclude=True, repr=False)

    render_chart_images: bool = Field(
        False,
        description=(
            "Whether to render an image for each native chart and attach it to "
            "the chart PictureItem. The chart's slide is isolated into a "
            "temporary presentation and rasterized with LibreOffice, the same "
            "external tool used for EMF/WMF images. Opt-in (default False) "
            "because it requires a LibreOffice installation and inflates the "
            "output size. Charts always keep their classification and "
            "reconstructed tabular data regardless of this option."
        ),
    )

    max_total_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "Maximum cumulative decompressed size in bytes of all members of "
                "the PPTX archive. The archive is checked before it is parsed."
            )
        ),
    ] = 512 * 1024 * 1024
    max_file_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "Maximum decompressed size in bytes of any single member of the "
                "PPTX archive."
            )
        ),
    ] = 128 * 1024 * 1024
    max_member_count: Annotated[
        PositiveInt,
        Field(description="Maximum number of members in the PPTX archive"),
    ] = 10_000


class MsWordBackendOptions(BaseBackendOptions):
    """Options specific to the MS Word backend."""

    kind: Literal["docx"] = Field("docx", exclude=True, repr=False)

    render_chart_images: bool = Field(
        False,
        description=(
            "Whether to render an image for each native chart and attach it to "
            "the chart PictureItem. The chart drawing is isolated into a "
            "temporary document and rasterized with LibreOffice, the same "
            "external tool used for EMF/WMF images. Opt-in (default False) "
            "because it requires a LibreOffice installation and inflates the "
            "output size. Charts always keep their classification and "
            "reconstructed tabular data regardless of this option."
        ),
    )

    use_outline_level_for_headings: Annotated[
        bool,
        Field(
            description=(
                "Use `w:outlineLvl` as a heading signal when no name-based signal "
                "exists (e.g. localized styles such as `Nadpis1`). Known limitation: "
                "styles that carry an outline level only for TOC participation are "
                "also promoted to headings. Set to `False` to disable. Note: for "
                "styles already identified as headings by name, the level is still "
                "read from `w:outlineLvl` regardless of this option."
            )
        ),
    ] = True
    max_total_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "Maximum cumulative decompressed size in bytes of all members of "
                "the DOCX archive. The archive is checked before it is parsed."
            )
        ),
    ] = 512 * 1024 * 1024
    max_file_bytes: Annotated[
        PositiveInt,
        Field(
            description=(
                "Maximum decompressed size in bytes of any single member of the "
                "DOCX archive."
            )
        ),
    ] = 128 * 1024 * 1024
    max_member_count: Annotated[
        PositiveInt,
        Field(description="Maximum number of members in the DOCX archive"),
    ] = 10_000


class OdsBackendOptions(BaseBackendOptions):
    """Options specific to the ODS (OpenDocument Spreadsheet) backend."""

    kind: Annotated[Literal["ods"], Field(exclude=True, repr=False)] = "ods"
    treat_singleton_as_text: Annotated[
        bool,
        Field(
            description=(
                "Whether to treat singleton cells (1x1 tables with empty neighboring "
                "cells) as TextItem instead of TableItem."
            )
        ),
    ] = False
    gap_tolerance: Annotated[
        int,
        Field(
            description=(
                "The tolerance (in number of empty rows/columns) for merging nearby "
                "data clusters into a single table. Default is 0 (strict)."
            )
        ),
    ] = 0
    sheet_names: Annotated[
        Optional[list[str]],
        Field(
            description=(
                "An optional list of sheet names to include in conversion. "
                "When set, only sheets whose names appear in this list will be processed. "
                "Sheet names are matched case-sensitively. "
                "Set to None (default) to include all sheets."
            )
        ),
    ] = None
    max_repeated_cells: Annotated[
        NonNegativeInt,
        Field(
            description=(
                "Maximum number of cells that repeated rows and cells "
                "(table:number-rows-repeated and table:number-columns-repeated) "
                "can add to the workbook, in addition to the cells written in "
                "the file. A repetition that goes over the limit keeps only the "
                "copies that fit, and one copy when the limit is spent. Trailing "
                "empty rows and cells do not count."
            )
        ),
    ] = 100_000


class LatexBackendOptions(BaseBackendOptions):
    """Options specific to the LaTeX backend."""

    kind: Literal["latex"] = Field("latex", exclude=True, repr=False)
    source_uri: Optional[PurePath] = Field(
        None,
        description=(
            "The local path of the LaTeX document. If provided and the document "
            "is read from a stream, the backend resolves relative \\input, "
            "\\include and \\includegraphics paths against its directory."
        ),
    )
    parse_timeout: Optional[float] = Field(
        30.0,
        description=(
            "Maximum time allowed for parsing a LaTeX document. "
            "Set to None to disable the timeout. Defaults to 30 s."
        ),
    )
    max_macro_expansions: PositiveInt = Field(
        50_000,
        description=(
            "Maximum number of expansions of user-defined macros (\\def, "
            "\\newcommand) in one document. When the limit is reached, the "
            "remaining macros are kept unexpanded and the conversion continues."
        ),
    )
    max_macro_expansion_chars: PositiveInt = Field(
        2_000_000,
        description=(
            "Maximum total number of characters that the expansions of "
            "user-defined macros (\\def, \\newcommand) can produce in one "
            "document. When the limit is reached, the remaining macros are "
            "kept unexpanded and the conversion continues."
        ),
    )
    tikz_engine: Optional[Literal["tectonic"]] = Field(
        None,
        description=(
            "The engine to use for rendering Tikz diagrams into images. "
            "Set to 'tectonic' to enable asynchronous image generation. "
            "Tectonic can read and write files outside the working directory, "
            "so it runs only when tikz_engine_trusted_input is True. Otherwise "
            "diagrams are kept as TikZ code."
        ),
    )
    tikz_engine_trusted_input: bool = Field(
        False,
        description=(
            "Confirm that the LaTeX input is trusted, which is required to "
            "render TikZ diagrams with Tectonic. Tectonic can read and write "
            "files that the process can access, and the source pre-check is "
            "not a security boundary. Enable only for trusted input, or run the "
            "conversion in an isolated environment."
        ),
    )
    tikz_engine_timeout: float = Field(
        60.0,
        description="The timeout in seconds for rendering a single TikZ diagram.",
    )
    tikz_engine_allow_shell_escape: bool = Field(
        False,
        description=(
            "Allow Tectonic TikZ rendering to enable shell escape during "
            "compilation. Has no effect unless tikz_engine_trusted_input is "
            "True; enable only for trusted input."
        ),
    )


class EmailBackendOptions(BaseBackendOptions):
    """Options specific to the email backend (``.eml`` and ``.msg``)."""

    kind: Literal["email"] = Field("email", exclude=True, repr=False)
    list_attachments: bool = Field(
        False,
        description=(
            "Whether to append a list of the email's attachment filenames to "
            "the converted document. Only the attachment names (and content "
            "types when available) are listed; the attachments' binary content "
            "is never embedded. Opt-in (default False)."
        ),
    )
    parse_calendar_invitations: bool = Field(
        True,
        description=(
            "Whether to convert the calendar parts of the email, such as meeting "
            "invitations, cancellations and attached .ics files, into their "
            "events with time, location, organizer and attendees. They are "
            "added under a 'Calendar' heading after the body. An event that "
            "the email carries twice, as an inline part and as an attachment, "
            "is added once. An event description that the body already holds "
            "is left out."
        ),
    )


class XBRLBackendOptions(BaseBackendOptions):
    """Options specific to the XBRL backend.

    Both `enable_local_fetch` and `enable_remote_fetch` default to `False` and
    must be set explicitly if the XBRL instance document needs to fetch
    taxonomy elements from a local folder (`taxonomy` field) or remotely.
    """

    kind: Annotated[Literal["xbrl"], Field("xbrl", exclude=True, repr=False)] = "xbrl"
    source_uri: Annotated[
        AnyHttpUrl | None,
        Field(
            description=(
                "The http(s) URL that originates the XBRL or iXBRL document. If"
                " provided and `enable_remote_fetch` is True, the backend uses it to"
                " resolve the relative references to schemas and linkbases (for"
                " instance, the company-specific extension taxonomy of SEC filings)"
                " that are not found in the `taxonomy` folder. It is set"
                " automatically when the document is converted from a URL. It must"
                " not include credentials. Like any remote reference, it only"
                " allows connections to public addresses. Set it only to a location"
                " you trust, since the taxonomy files that it provides determine the"
                " meaning of the facts."
            )
        ),
    ] = None

    @field_validator("source_uri")
    @classmethod
    def _source_uri_without_credentials(
        cls, value: AnyHttpUrl | None
    ) -> AnyHttpUrl | None:
        if value is not None and (value.username or value.password):
            raise ValueError("source_uri must not include credentials")
        return value

    taxonomy: Annotated[
        Path | None,
        Field(
            description=(
                "Path to a folder with the taxonomy required by the XBRL instance"
                " reports. It should include schemas (`.xsd`) and linkbases (`.xml`)"
                " referenced by the XBRL reports in their relative locations."
                " Optionally, it can also include taxonomy packages (`.zip`)"
                " referenced by the reports with absolute URLs and mapped to files"
                " with a taxonomy catalog (`catalog.xml`) for offline parsing."
                " Files in this folder take precedence over remote ones. A taxonomy"
                " package whose catalog maps every `https://` URL to its own files"
                " must also contain the company-specific extension taxonomy of the"
                " report, or the extension files must be in this folder. Otherwise,"
                " the extension taxonomy is not fetched remotely and the facts of the"
                " report cannot be converted."
            )
        ),
    ] = None


class EbcdicFieldType(str, Enum):
    """Storage type of a field inside an EBCDIC record.

    The names map to the COBOL usages found in a copybook: `string` is
    `USAGE DISPLAY` character data, `integer`/`unsigned_integer` are
    `COMP`/`BINARY`, `packed_decimal` is `COMP-3`, and `zoned_decimal` is
    signed `USAGE DISPLAY` numeric data. `skip` covers fillers whose bytes
    are consumed but never decoded.
    """

    STRING = "string"
    INTEGER = "integer"
    UNSIGNED_INTEGER = "unsigned_integer"
    PACKED_DECIMAL = "packed_decimal"
    ZONED_DECIMAL = "zoned_decimal"
    SKIP = "skip"


class EbcdicField(BaseModel):
    """A single fixed-width field of an EBCDIC record."""

    name: Annotated[str, Field(description="Column name of the decoded field.")]
    size: Annotated[PositiveInt, Field(description="Field width in bytes.")]
    type: Annotated[
        EbcdicFieldType, Field(description="How the bytes are decoded.")
    ] = EbcdicFieldType.STRING
    scale: Annotated[
        NonNegativeInt,
        Field(
            description=(
                "Number of implied decimal digits of a numeric field, i.e. the "
                "digits after `V` in the COBOL picture clause."
            )
        ),
    ] = 0


class EbcdicRecordLayout(BaseModel):
    """Field layout of one record schema, i.e. a single COBOL copybook."""

    fields: Annotated[
        list[EbcdicField],
        Field(min_length=1, description="Fields in physical record order."),
    ]
    name: Annotated[
        str, Field(description="Name of the schema, used as the table heading.")
    ] = "record"
    selector: Annotated[
        Optional[str],
        Field(
            description=(
                "Value of the record-type prefix that selects this schema. "
                "Required as soon as a layout defines more than one schema."
            )
        ),
    ] = None

    @property
    def size(self) -> int:
        """Length in bytes of a record following this layout."""
        return sum(item.size for item in self.fields)


class EbcdicLayout(BaseModel):
    """Parsing rules for an EBCDIC data file.

    A layout describes the bytes to ignore at the file boundaries, the optional
    prefix carried by every record, and the record schemas themselves. Records
    are fixed-length unless `record_length_field` declares a length prefix.
    """

    records: Annotated[
        list[EbcdicRecordLayout],
        Field(min_length=1, description="Record schemas present in the file."),
    ]
    description: Annotated[
        str, Field(description="Free-text description of the layout.")
    ] = ""
    header_size: Annotated[
        NonNegativeInt, Field(description="Bytes to skip at the start of the file.")
    ] = 0
    footer_size: Annotated[
        NonNegativeInt, Field(description="Bytes to skip at the end of the file.")
    ] = 0
    record_length_field: Annotated[
        Optional[EbcdicField],
        Field(
            description=(
                "Prefix field holding the total record length, prefix included. "
                "Set it for variable-length records; leave it unset when every "
                "record has the fixed size of its schema."
            )
        ),
    ] = None
    record_type_field: Annotated[
        Optional[EbcdicField],
        Field(
            description=(
                "Prefix field whose value selects the record schema. Required "
                "for multi-schema files."
            )
        ),
    ] = None

    @property
    def prefix_fields(self) -> list[EbcdicField]:
        """Prefix fields read ahead of every record, in physical order."""
        return [
            item
            for item in (self.record_length_field, self.record_type_field)
            if item is not None
        ]

    @property
    def prefix_size(self) -> int:
        """Length in bytes of the prefix read ahead of every record."""
        return sum(item.size for item in self.prefix_fields)

    def select(self, record_type: Optional[str]) -> Optional[EbcdicRecordLayout]:
        """Return the schema matching a record-type value, if any."""
        if self.record_type_field is None:
            return self.records[0]
        return next(
            (item for item in self.records if item.selector == record_type), None
        )

    @model_validator(mode="after")
    def _validate_records(self) -> "EbcdicLayout":
        if len(self.records) > 1 and self.record_type_field is None:
            raise ValueError(
                "record_type_field is required for a layout with several records"
            )
        if len(self.records) > 1:
            names = [item.name for item in self.records]
            if len(set(names)) != len(names):
                # The parser buckets decoded rows by name and the name becomes
                # the table heading, so duplicates silently merge two schemas'
                # rows.
                raise ValueError("record names must be unique")
        if self.record_type_field is not None:
            selectors = [item.selector for item in self.records]
            if None in selectors:
                raise ValueError(
                    "every record needs a selector when record_type_field is set"
                )
            if len(set(selectors)) != len(selectors):
                raise ValueError("record selectors must be unique")
        return self


class EbcdicBackendOptions(BaseBackendOptions):
    """Options specific to the EBCDIC backend."""

    kind: Annotated[Literal["ebcdic"], Field(exclude=True, repr=False)] = "ebcdic"
    encoding: Annotated[
        str,
        Field(
            description=(
                "Python codec used to decode character data, e.g. `cp037` "
                "(US/Canada), `cp500` (international) or `cp1140` (euro)."
            )
        ),
    ] = "cp037"
    layout: Annotated[
        Optional[EbcdicLayout], Field(description="Parsing rules for the file.")
    ] = None
    layout_file: Annotated[
        Optional[Path],
        Field(description="Path to a JSON file holding the parsing rules."),
    ] = None
    max_records: Annotated[
        Optional[PositiveInt],
        Field(description="Stop after this many records. Unset reads the whole file."),
    ] = None
    strip_control_characters: Annotated[
        bool,
        Field(description="Drop control characters from decoded character data."),
    ] = True

    @model_validator(mode="after")
    def _validate_layout_source(self) -> "EbcdicBackendOptions":
        if self.layout is not None and self.layout_file is not None:
            raise ValueError("set either layout or layout_file, not both")
        return self


BackendOptions = Annotated[
    Union[
        DeclarativeBackendOptions,
        AsciiDocBackendOptions,
        CalendarBackendOptions,
        CsvBackendOptions,
        EbcdicBackendOptions,
        EpubBackendOptions,
        HTMLBackendOptions,
        JatsBackendOptions,
        JupyterNotebookBackendOptions,
        MarkdownBackendOptions,
        MediaWikiBackendOptions,
        PdfBackendOptions,
        ThreadedDoclingParseBackendOptions,
        MetsGbsBackendOptions,
        IWorkBackendOptions,
        MsExcelBackendOptions,
        MsPowerpointBackendOptions,
        MsWordBackendOptions,
        OdsBackendOptions,
        LatexBackendOptions,
        EmailBackendOptions,
        XBRLBackendOptions,
    ],
    Field(discriminator="kind"),
]
