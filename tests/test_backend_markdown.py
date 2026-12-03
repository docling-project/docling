# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import base64
from io import BytesIO
from pathlib import Path
from threading import Thread

import pytest
from docling_core.types.doc import (
    CodeItem,
    CodeLanguageLabel,
    DocItemLabel,
    FormulaItem,
    GroupLabel,
    InlineGroup,
    ListItem,
    PictureItem,
    RichTableCell,
)
from PIL import Image

from docling.backend.md_backend import MarkdownDocumentBackend
from docling.datamodel.backend_options import MarkdownBackendOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.document import (
    ConversionResult,
    DoclingDocument,
    InputDocument,
)
from docling.document_converter import DocumentConverter, MarkdownFormatOption
from tests.verify_utils import CONFID_PREC, COORD_PREC

from .test_data_gen_flag import GEN_TEST_DATA
from .verify_utils import verify_docitems, verify_document

pytestmark = pytest.mark.cross_platform


def test_convert_valid():
    fmt = InputFormat.MD
    cls = MarkdownDocumentBackend

    md_path = Path("tests") / "data" / "md"
    relevant_paths = sorted((md_path / "sources").rglob("*.md"))
    assert len(relevant_paths) > 0

    yaml_filter = ["inline_and_formatting", "mixed_without_h1"]
    json_filter = ["escaped_characters", "line_breaks", "signature_stamp_01"]

    for in_path in relevant_paths:
        md_gt_path = md_path / "groundtruth" / f"{in_path.name}.md"
        yaml_gt_path = md_path / "groundtruth" / f"{in_path.name}.yaml"
        json_gt_path = md_path / "groundtruth" / f"{in_path.name}.json"

        in_doc = InputDocument(
            path_or_stream=in_path,
            format=fmt,
            backend=cls,
        )
        backend = cls(
            in_doc=in_doc,
            path_or_stream=in_path,
        )
        assert backend.is_valid()

        act_doc = backend.convert()
        act_data = act_doc.export_to_markdown(compact_tables=True)

        if in_path.stem in json_filter:
            assert verify_document(act_doc, json_gt_path, GEN_TEST_DATA), (
                "export to json"
            )

        if GEN_TEST_DATA:
            with open(md_gt_path, mode="w", encoding="utf-8") as f:
                f.write(f"{act_data}\n")

            if in_path.stem in yaml_filter:
                act_doc.save_as_yaml(
                    yaml_gt_path,
                    coord_precision=COORD_PREC,
                    confid_precision=CONFID_PREC,
                )
        else:
            with open(md_gt_path, encoding="utf-8") as f:
                exp_data = f.read().rstrip()
            assert act_data == exp_data

            if in_path.stem in yaml_filter:
                exp_doc = DoclingDocument.load_from_yaml(yaml_gt_path)
                verify_docitems(doc_true=act_doc, doc_pred=exp_doc, fuzzy=False)


def get_converter():
    converter = DocumentConverter(allowed_formats=[InputFormat.MD])

    return converter


def test_convert_leading_dash_sequences():
    converter = get_converter()
    markdown = """## Research Article

Here is some content...

- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -This is an open access article under the terms of the Creative Commons Attribution License, which permits use, distribution and reproduction in any medium, provided the original work is properly cited.

<!-- image -->
"""

    with pytest.warns(UserWarning, match="Detected potentially incorrect Markdown"):
        conv_result: ConversionResult = converter.convert_string(
            markdown, format=InputFormat.MD
        )

    pred_md = conv_result.document.export_to_markdown()

    assert conv_result.status == ConversionStatus.SUCCESS
    assert (
        "- This is an open access article under the terms of the Creative Commons Attribution License"
        in pred_md
    )


def test_convert_list_item_codespan_only():
    """
    Regression test:
    A list item that only contains an inline CodeSpan (no RawText) must not leave
    a pending ListItem payload behind, otherwise later RawText will attach it to a
    wrong parent and create a very deep tree (RecursionError in iterate/export).
    """
    converter = get_converter()
    markdown = """# Title

*   `raw_ops.Abort`
*   `raw_ops.Abs`
"""

    conv_result: ConversionResult = converter.convert_string(
        markdown, format=InputFormat.MD
    )
    assert conv_result.status == ConversionStatus.SUCCESS

    pred_md = conv_result.document.export_to_markdown()
    assert "- raw\\_ops.Abort" in pred_md
    assert "- raw\\_ops.Abs" in pred_md


def test_list_item_with_only_an_image_keeps_its_place():
    """An image without alt text emits no text run. Its list item is still
    created, with the picture under it, so the next item does not take its place.
    """
    doc = (
        get_converter()
        .convert_string(
            "1. ![](a.png)\n2. Second step\n3. Third step\n", format=InputFormat.MD
        )
        .document
    )

    items = [item for item in doc.texts if isinstance(item, ListItem)]
    assert [(item.marker, item.text) for item in items] == [
        ("1.", ""),
        ("2.", "Second step"),
        ("3.", "Third step"),
    ]
    assert len({item.parent.cref for item in items}) == 1
    assert doc.pictures[0].parent == items[0].get_ref()


def test_sub_list_of_an_image_only_item_is_not_duplicated():
    doc = (
        get_converter()
        .convert_string("- ![](a.png)\n  - nested\n- next\n", format=InputFormat.MD)
        .document
    )

    items = {item.text: item for item in doc.texts if isinstance(item, ListItem)}
    assert [item.text for item in doc.texts] == ["", "nested", "next"]
    assert items["nested"].parent.resolve(doc).parent == items[""].get_ref()


@pytest.mark.parametrize(
    "heading",
    ["# ![](logo.png)", '# <img src="logo.png" width="80">', "![](logo.png)\n==="],
    ids=["image", "inline-html", "setext-image"],
)
def test_heading_without_text_does_not_take_the_next_paragraph(heading: str):
    doc = (
        get_converter()
        .convert_string(f"{heading}\n\nIntro paragraph.\n", format=InputFormat.MD)
        .document
    )

    assert [(item.label, item.text) for item in doc.texts] == [
        (DocItemLabel.TITLE, ""),
        (DocItemLabel.TEXT, "Intro paragraph."),
    ]


def _convert_markdown(
    markdown: str, options: MarkdownBackendOptions
) -> DoclingDocument:
    stream = BytesIO(markdown.encode("utf-8"))
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.MD,
        backend=MarkdownDocumentBackend,
        filename="test.md",
        backend_options=options,
    )
    backend = MarkdownDocumentBackend(
        in_doc=in_doc,
        path_or_stream=stream,
        options=options,
    )
    assert backend.is_valid()
    return backend.convert()


def _png_data_uri(width: int, height: int) -> str:
    buffer = BytesIO()
    Image.new("RGB", (width, height), color=(255, 0, 0)).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"


@pytest.mark.parametrize(
    "source, latex, display",
    [
        (r"$x_i^2$", r"x_i^2", False),
        (r"\(x_i^2\)", r"x_i^2", False),
        (r"$\|x_i\|$", r"\|x_i\|", False),
        (r"$$x_i^2$$", r"x_i^2", True),
        (r"\[x_i^2\]", r"x_i^2", True),
        (
            "$$\n\\begin{aligned}\na &= b \\\\\nc &= d\n\\end{aligned}\n$$",
            "\\begin{aligned}\na &= b \\\\\nc &= d\n\\end{aligned}",
            True,
        ),
    ],
)
def test_math_option_preserves_formula_body_and_scope(
    source: str, latex: str, display: bool
):
    markdown = f"Before\n{source}\nafter." if display else f"Before {source} after."
    doc = _convert_markdown(markdown, MarkdownBackendOptions(enable_latex_math=True))
    formulas = [item for item in doc.texts if isinstance(item, FormulaItem)]
    assert [item.text for item in formulas] == [latex]
    assert formulas[0].orig == source
    parent = formulas[0].parent.resolve(doc)
    assert isinstance(parent, InlineGroup) is not display
    expected = (
        f"Before\n\n$${latex}$$\n\nafter." if display else f"Before ${latex}$ after."
    )
    assert doc.export_to_markdown() == expected


@pytest.mark.parametrize(
    "source, expected", [("$x$", "$x$"), ("Before\n$x$\nafter.", "Before $x$ after.")]
)
def test_inline_math_keeps_scope_and_adjacent_line_breaks(source: str, expected: str):
    doc = _convert_markdown(source, MarkdownBackendOptions(enable_latex_math=True))
    formulas = [item for item in doc.texts if isinstance(item, FormulaItem)]
    assert [item.text for item in formulas] == ["x"]
    assert isinstance(formulas[0].parent.resolve(doc), InlineGroup)
    assert doc.export_to_markdown() == expected


@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_math_keeps_heading_list_and_rich_cell_ownership(html_suffix: str):
    source = (
        "## Before $h_1$ after\n\n## $h_2$\n\n"
        "- Before $l_1$ after\n- $l_2$\n\nFollowing paragraph.\n\n"
        "| Value |\n| --- |\n| $t_1$ |\n| Before $t_2$ after |"
    )
    doc = _convert_markdown(
        source + html_suffix, MarkdownBackendOptions(enable_latex_math=True)
    )
    formulas = [
        item for item, _ in doc.iterate_items() if isinstance(item, FormulaItem)
    ]
    assert [item.text for item in formulas] == [
        "h_1",
        "h_2",
        "l_1",
        "l_2",
        "t_1",
        "t_2",
    ]
    for formula, label in zip(
        formulas[:4], [DocItemLabel.SECTION_HEADER] * 2 + [DocItemLabel.LIST_ITEM] * 2
    ):
        group = formula.parent.resolve(doc)
        assert isinstance(group, InlineGroup)
        assert group.parent.resolve(doc).label == label
    table = doc.tables[0]
    assert (table.data.num_rows, table.data.num_cols) == (3, 1)
    for cell, formula in zip(table.data.table_cells[1:], formulas[4:]):
        assert isinstance(cell, RichTableCell)
        assert any(
            item is formula
            for item, _ in doc.iterate_items(
                root=cell.ref.resolve(doc), with_groups=True
            )
        )
    following = next(item for item in doc.texts if item.text == "Following paragraph.")
    assert following.label == DocItemLabel.TEXT
    assert not isinstance(following.parent.resolve(doc), ListItem | InlineGroup)
    exported = doc.export_to_markdown()
    assert "## Before $h_1$ after\n\n## $h_2$" in exported
    assert "- Before $l_1$ after\n- $l_2$" in exported
    assert "$t_1$" in exported and "Before $t_2$ after" in exported
    assert "docling-md-formula" not in exported


def test_math_survives_internal_html_roundtrip():
    latex = r"\frac{x_1}{y_2} < 3"
    source = (
        f"Before ${latex}$ after.\n\n${latex}$\n\n$$\n{latex}\n$$\n\n"
        f"![plot]({_png_data_uri(7, 5)})\n\n"
        "<table><tr><td>HTML</td></tr></table>\n\n"
        "<p><code>urn:docling:md-formula:other:#/texts/0</code></p>"
    )
    doc = _convert_markdown(
        source, MarkdownBackendOptions(enable_latex_math=True, fetch_images=True)
    )
    formulas = [item for item in doc.texts if isinstance(item, FormulaItem)]
    assert [item.text for item in formulas] == [latex] * 3
    assert [isinstance(item.parent.resolve(doc), InlineGroup) for item in formulas] == [
        True,
        True,
        False,
    ]
    assert len(doc.pictures) == 1
    assert doc.pictures[0].get_image(doc).size == (7, 5)
    exported = doc.export_to_markdown()
    assert f"Before ${latex}$ after.\n\n${latex}$\n\n$${latex}$$" in exported
    assert "urn:docling:md-formula:other:#/texts/0" in exported
    assert [item.text for item in doc.texts if isinstance(item, CodeItem)] == [
        "urn:docling:md-formula:other:#/texts/0"
    ]


def test_math_option_keeps_code_currency_and_default_markdown_behavior():
    source = (
        r"Price $5-$10; literal `$x_i$`; cost \$5; ~~old~~ and $x_i$."
        + "\n\n```tex\n$x_i$\n```"
    )
    doc = _convert_markdown(source, MarkdownBackendOptions(enable_latex_math=True))
    assert [item.text for item in doc.texts if isinstance(item, FormulaItem)] == ["x_i"]
    assert [item.text for item in doc.texts if isinstance(item, CodeItem)] == [
        "$x_i$",
        "$x_i$",
    ]
    assert any(
        item.text == "old" and item.formatting.strikethrough for item in doc.texts
    )
    assert (
        "Price $5-$10; literal `$x_i$`; cost $5; ~~old~~ and $x_i$."
        in doc.export_to_markdown()
    )
    ordinary = (
        get_converter()
        .convert_string(r"Before \(x_i\) after.", format=InputFormat.MD)
        .document
    )
    assert not any(isinstance(item, FormulaItem) for item in ordinary.texts)
    assert ordinary.export_to_markdown() == r"Before (x\_i) after."


@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_math_keeps_literal_html_code_and_adjacent_formulas(html_suffix: str):
    source = r"Before <code>$x_i$ &amp; raw</code> and \(a_i\)\(b_j\)`literal`."
    doc = _convert_markdown(
        source + html_suffix, MarkdownBackendOptions(enable_latex_math=True)
    )
    assert [
        item.text for item, _ in doc.iterate_items() if isinstance(item, FormulaItem)
    ] == ["a_i", "b_j"]
    assert [item.text for item in doc.texts if isinstance(item, CodeItem)] == [
        "$x_i$ & raw",
        "literal",
    ]
    assert "Before `$x_i$ & raw` and $a_i$$b_j$`literal`." in doc.export_to_markdown()


@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_display_math_keeps_rich_cell_order(html_suffix: str):
    source = "| Value |\n| --- |\n| Before $$x_i$$ after |"
    doc = _convert_markdown(
        source + html_suffix, MarkdownBackendOptions(enable_latex_math=True)
    )
    cell = doc.tables[0].data.table_cells[1]
    assert isinstance(cell, RichTableCell)
    items = [item for item, _ in doc.iterate_items(root=cell.ref.resolve(doc))]
    assert [item.text.strip() for item in items] == ["Before", "x_i", "after"]
    formula = items[1]
    assert isinstance(formula, FormulaItem)
    assert not isinstance(formula.parent.resolve(doc), InlineGroup)


@pytest.mark.parametrize("enable_math", [False, True])
def test_math_free_setext_heading_keeps_existing_ownership(enable_math: bool):
    doc = _convert_markdown(
        "A **bold** title\n=============\n\nafter",
        MarkdownBackendOptions(enable_latex_math=enable_math),
    )
    heading, first, bold, last, after = doc.texts
    assert [first.text, bold.text, last.text] == ["A ", "bold", " title"]
    assert heading.children == [item.get_ref() for item in (first, bold, last)]
    assert after.parent == doc.body.get_ref()


def test_empty_html_code_cell_does_not_leave_groups_before_formula_cell():
    doc = _convert_markdown(
        "| Empty | Value |\n| --- | --- |\n| <code></code> | <code></code>$$x_i$$ |",
        MarkdownBackendOptions(enable_latex_math=True),
    )
    table = doc.tables[0]
    empty, rich = table.data.table_cells[2:]
    assert empty.text == "" and not isinstance(empty, RichTableCell)
    assert isinstance(rich, RichTableCell)
    assert table.children == [rich.ref]
    formula = rich.ref.resolve(doc).children[0].resolve(doc)
    assert isinstance(formula, FormulaItem) and formula.text == "x_i"
    assert formula.parent == rich.ref
    assert doc.validate_tree(doc.body)


def test_consecutive_display_formulas_do_not_create_an_empty_paragraph():
    doc = _convert_markdown(
        "$$x$$\n$$y$$", MarkdownBackendOptions(enable_latex_math=True)
    )
    assert [ref.resolve(doc).text for ref in doc.body.children] == ["x", "y"]
    assert all(isinstance(ref.resolve(doc), FormulaItem) for ref in doc.body.children)
    assert doc.export_to_markdown() == "$$x$$\n\n$$y$$"


def test_html_list_keeps_adjacent_formatted_runs_after_display_math():
    doc = _convert_markdown(
        "- Before $$x$$ after **bold**.\n\n<div>End</div>",
        MarkdownBackendOptions(enable_latex_math=True),
    )
    formula = next(item for item in doc.texts if isinstance(item, FormulaItem))
    owner = formula.parent.resolve(doc)
    assert isinstance(owner, ListItem)
    after = owner.children[-1].resolve(doc)
    assert isinstance(after, InlineGroup)
    runs = [ref.resolve(doc) for ref in after.children]
    assert [run.text.strip() for run in runs] == ["after", "bold", "."]
    assert runs[1].formatting.bold
    assert "$$x$$" in doc.export_to_markdown()


def test_math_html_references_do_not_replace_other_formula_indices():
    source = (
        "Before $a$ after.\n\n"
        + "\n\n".join(["Paragraph."] * 7)
        + "\n\n| Value |\n| --- |\n| $b$ urn:docling:md-formula:other:#/texts/1: |\n\n"
        + "<table><tr><td>HTML</td></tr></table>"
    )
    doc = _convert_markdown(source, MarkdownBackendOptions(enable_latex_math=True))
    cell = doc.tables[0].data.table_cells[1]
    assert isinstance(cell, RichTableCell)
    assert cell.text == "$b$ urn:docling:md-formula:other:#/texts/1:"


@pytest.mark.parametrize("wrapper", ["**{}**", "[{}](https://example.org/)"])
@pytest.mark.parametrize("prefix", ["", "## "])
@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_nested_display_math_keeps_scope(wrapper: str, prefix: str, html_suffix: str):
    doc = _convert_markdown(
        prefix
        + "Before "
        + wrapper.format("left $$x_i$$ right")
        + " after."
        + html_suffix,
        MarkdownBackendOptions(enable_latex_math=True),
    )
    formula = next(item for item in doc.texts if isinstance(item, FormulaItem))
    assert formula.text == "x_i"
    assert not isinstance(formula.parent.resolve(doc), InlineGroup)
    if prefix:
        assert formula.parent.resolve(doc).label == DocItemLabel.SECTION_HEADER
    if wrapper.startswith("**"):
        assert formula.formatting is not None and formula.formatting.bold
    else:
        assert str(formula.hyperlink) == "https://example.org/"
    assert "$$x_i$$" in doc.export_to_markdown()


@pytest.mark.parametrize("wrapper", ["**{}**", "[{}](https://example.org/)"])
@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_nested_cell_display_math_keeps_order(wrapper: str, html_suffix: str):
    doc = _convert_markdown(
        "| Value |\n| --- |\n| "
        + wrapper.format("left $$x_i$$ right")
        + " |"
        + html_suffix,
        MarkdownBackendOptions(enable_latex_math=True),
    )
    cell = doc.tables[0].data.table_cells[1]
    assert isinstance(cell, RichTableCell)
    items = [item for item, _ in doc.iterate_items(root=cell.ref.resolve(doc))]
    assert [item.text.strip() for item in items] == ["left", "x_i", "right"]
    assert isinstance(items[1], FormulaItem)
    assert not isinstance(items[1].parent.resolve(doc), InlineGroup)


@pytest.mark.parametrize("body", ["$$x_i$$", "Before $$x_i$$ after."])
@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_list_display_math_keeps_scope(body: str, html_suffix: str):
    doc = _convert_markdown(
        "- " + body + "\n\nAfter." + html_suffix,
        MarkdownBackendOptions(enable_latex_math=True),
    )
    formula = next(item for item in doc.texts if isinstance(item, FormulaItem))
    assert isinstance(formula.parent.resolve(doc), ListItem)
    assert "$$x_i$$" in doc.export_to_markdown()
    after = next(item for item in doc.texts if item.text == "After.")
    assert not isinstance(after.parent.resolve(doc), ListItem | InlineGroup)


@pytest.mark.parametrize(
    "source", ["$x_i$  \n$y_i$", "Before  \n$x_i$", "$x_i$  \nafter."]
)
@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_math_html_transport_keeps_hard_break(source: str, html_suffix: str):
    doc = _convert_markdown(
        source + html_suffix, MarkdownBackendOptions(enable_latex_math=True)
    )
    assert source in doc.export_to_markdown()


@pytest.mark.parametrize("enable_math", [False, True])
@pytest.mark.parametrize(
    "source,texts,export",
    [
        ("Intro  \nmore", ["Intro\nmore"], "Intro  \nmore"),
        ("`left`  \n`right`", ["left", " ", "right"], "`left` `right`"),
        ("**left**  \n**right**", ["left\nright"], "**left  \nright**"),
    ],
)
def test_math_free_html_transport_keeps_existing_break_handling(
    source: str, texts: list[str], export: str, enable_math: bool
):
    doc = _convert_markdown(
        source + "\n\n<table><tr><td>HTML</td></tr></table>",
        MarkdownBackendOptions(enable_latex_math=enable_math),
    )
    assert [item.text for item in doc.texts] == texts
    assert [item.orig for item in doc.texts] == texts
    assert doc.export_to_markdown() == export + "\n\n| HTML   |\n|--------|"


@pytest.mark.parametrize("tag", ["strong", 'a href="https://example.org/"'])
def test_math_inherits_raw_html_container_metadata(tag: str):
    closing = tag.split()[0]
    doc = _convert_markdown(
        f"<{tag}>\n\nBefore $x_i$ after\n\n</{closing}>",
        MarkdownBackendOptions(enable_latex_math=True),
    )
    formula = next(item for item in doc.texts if isinstance(item, FormulaItem))
    if closing == "strong":
        assert formula.formatting is not None and formula.formatting.bold
        assert "**$x_i$**" in doc.export_to_markdown()
    else:
        assert str(formula.hyperlink) == "https://example.org/"
        assert "[$x_i$](https://example.org/)" in doc.export_to_markdown()


@pytest.mark.parametrize(
    "code",
    ['<code title="a > b">x_i</code>', '<code><span class="n">x_i</span></code>'],
)
@pytest.mark.parametrize("table", [False, True])
@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_literal_html_code_keeps_text_content(code: str, table: bool, html_suffix: str):
    source = f"Before {code} $y$."
    if table:
        source = f"| Value |\n| --- |\n| {source} |"
    doc = _convert_markdown(
        source + html_suffix, MarkdownBackendOptions(enable_latex_math=True)
    )
    assert [item.text for item in doc.texts if isinstance(item, CodeItem)] == ["x_i"]
    assert "`x_i`" in doc.export_to_markdown()


@pytest.mark.parametrize("delimiter", ["$", "$$"])
@pytest.mark.parametrize(
    "html_suffix", ["", "\n\n<table><tr><td>HTML</td></tr></table>"]
)
def test_math_table_applies_gfm_pipe_escaping(delimiter: str, html_suffix: str):
    doc = _convert_markdown(
        "| Value |\n| --- |\n| "
        + delimiter
        + r"\\|x_i\\|"
        + delimiter
        + " |\n"
        + r"| prose a\|b and `a\|b` |"
        + html_suffix,
        MarkdownBackendOptions(enable_latex_math=True),
    )
    formula = next(item for item in doc.texts if isinstance(item, FormulaItem))
    assert formula.text == r"\|x_i\|"
    assert formula.orig == delimiter + r"\|x_i\|" + delimiter
    assert isinstance(formula.parent.resolve(doc), InlineGroup) == (delimiter == "$")
    assert doc.tables[0].data.num_cols == 1
    assert [item.text for item in doc.texts if isinstance(item, CodeItem)] == ["a|b"]
    markdown = doc.export_to_markdown()
    assert delimiter + r"\&#124;x_i\&#124;" + delimiter in markdown
    assert "prose a&#124;b" in markdown


def test_convert_embedded_base64_image():
    """Embedded base64 image data must be decoded when fetch_images is enabled."""
    markdown = f"# Title\n\n![alt]({_png_data_uri(7, 5)})\n"

    doc = _convert_markdown(markdown, MarkdownBackendOptions(fetch_images=True))

    pictures = [
        item for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    ]
    assert len(pictures) == 1
    picture = pictures[0]
    assert picture.image is not None
    image = picture.get_image(doc)
    assert image is not None
    assert image.size == (7, 5)


def test_convert_embedded_base64_image_disabled_by_default():
    """Without fetch_images the picture stays a placeholder (default behavior)."""
    markdown = f"# Title\n\n![alt]({_png_data_uri(7, 5)})\n"

    doc = _convert_markdown(markdown, MarkdownBackendOptions())

    pictures = [
        item for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    ]
    assert len(pictures) == 1
    assert pictures[0].image is None
    assert pictures[0].get_image(doc) is None


def test_convert_embedded_base64_image_enforces_size_limit():
    """Decoded base64 images larger than the configured cap are rejected."""
    markdown = f"# Title\n\n![alt]({_png_data_uri(7, 5)})\n"

    with pytest.warns(UserWarning, match="exceeds size limit"):
        doc = _convert_markdown(
            markdown,
            MarkdownBackendOptions(fetch_images=True, max_image_data_base64_bytes=8),
        )

    pictures = [
        item for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    ]
    assert len(pictures) == 1
    assert pictures[0].image is None


@pytest.mark.parametrize("as_path", [False, True], ids=["str", "Path"])
def test_local_relative_image_resolves_from_document_dir(tmp_path: Path, as_path: bool):
    """A local Markdown source resolves relative images from its own directory."""
    image_path = tmp_path / "figure.png"
    Image.new("RGB", (7, 5), color=(0, 255, 0)).save(image_path)
    md_path = tmp_path / "doc.md"
    md_path.write_text("# Title\n\n![alt](figure.png)\n", encoding="utf-8")

    converter = DocumentConverter(
        allowed_formats=[InputFormat.MD],
        format_options={
            InputFormat.MD: MarkdownFormatOption(
                backend_options=MarkdownBackendOptions(
                    fetch_images=True, enable_local_fetch=True
                )
            )
        },
    )

    doc = converter.convert(md_path if as_path else str(md_path)).document

    pictures = [
        item for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    ]
    assert len(pictures) == 1
    image = pictures[0].get_image(doc)
    assert image is not None
    assert image.size == (7, 5)
    assert image.getpixel((0, 0)) == (0, 255, 0)


def test_local_relative_image_accepts_file_uri_source(tmp_path: Path):
    """A file URI source must resolve relative images like a local path."""
    source_dir = tmp_path / "with space"
    source_dir.mkdir()
    image_path = source_dir / "figure.png"
    Image.new("RGB", (7, 5), color=(0, 255, 0)).save(image_path)
    md_path = source_dir / "doc.md"
    md_path.write_text("# Title\n\n![alt](figure.png)\n", encoding="utf-8")

    converter = DocumentConverter(
        allowed_formats=[InputFormat.MD],
        format_options={
            InputFormat.MD: MarkdownFormatOption(
                backend_options=MarkdownBackendOptions(
                    fetch_images=True,
                    enable_local_fetch=True,
                    source_uri=md_path.as_uri(),
                )
            )
        },
    )

    doc = converter.convert(md_path).document

    pictures = [
        item for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    ]
    assert len(pictures) == 1
    image = pictures[0].get_image(doc)
    assert image is not None
    assert image.size == (7, 5)
    assert image.getpixel((0, 0)) == (0, 255, 0)


def test_local_file_uri_source_respects_local_fetch(tmp_path: Path):
    """A file URI base does not enable local image fetching by itself."""
    image_path = tmp_path / "figure.png"
    Image.new("RGB", (7, 5), color=(0, 255, 0)).save(image_path)
    md_path = tmp_path / "doc.md"
    md_path.write_text("# Title\n\n![alt](figure.png)\n", encoding="utf-8")

    converter = DocumentConverter(
        allowed_formats=[InputFormat.MD],
        format_options={
            InputFormat.MD: MarkdownFormatOption(
                backend_options=MarkdownBackendOptions(
                    fetch_images=True,
                    enable_local_fetch=False,
                    source_uri=md_path.as_uri(),
                )
            )
        },
    )

    with pytest.warns(UserWarning, match="Fetching local resources"):
        doc = converter.convert(md_path).document

    pictures = [
        item for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    ]
    assert len(pictures) == 1
    assert pictures[0].get_image(doc) is None


def test_local_file_uri_source_keeps_document_on_path_traversal(
    tmp_path: Path,
):
    """A path-traversal image must not abort Markdown conversion."""
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    outside_image = tmp_path / "outside.png"
    Image.new("RGB", (7, 5), color=(0, 255, 0)).save(outside_image)
    md_path = source_dir / "doc.md"
    md_path.write_text("# Title\n\n![alt](../outside.png)\n", encoding="utf-8")

    converter = DocumentConverter(
        allowed_formats=[InputFormat.MD],
        format_options={
            InputFormat.MD: MarkdownFormatOption(
                backend_options=MarkdownBackendOptions(
                    fetch_images=True,
                    enable_local_fetch=True,
                    source_uri=md_path.as_uri(),
                )
            )
        },
    )

    with pytest.warns(UserWarning, match="Path traversal blocked"):
        doc = converter.convert(md_path).document

    pictures = [
        item for item, _ in doc.iterate_items() if isinstance(item, PictureItem)
    ]
    assert len(pictures) == 1
    assert pictures[0].get_image(doc) is None


def test_code_block_language_detection():
    markdown = (
        "```python\n"
        "import sys\n"
        "print(sys.argv)\n"
        "```\n\n"
        "```\n"
        "SELECT id FROM users;\n"
        "```\n\n"
        "```\n"
        "ambiguous snippet here\n"
        "```\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    code_items = [
        item for item in conv_result.document.texts if isinstance(item, CodeItem)
    ]
    languages = [item.code_language for item in code_items]
    assert languages == [
        CodeLanguageLabel.PYTHON,
        CodeLanguageLabel.SQL,
        CodeLanguageLabel.UNKNOWN,
    ]


def test_code_block_keeps_first_line_indentation():
    """Indentation on a code block's first line is content, not padding.

    Stripping the whole snippet removed it from the first line only, so the
    lines no longer lined up: YAML changed structure and Python stopped parsing.
    """
    markdown = (
        "```yaml\n"
        "  key: 1\n"
        "  sub:\n"
        "    x: 2\n"
        "```\n\n"
        "Indented block:\n\n"
        "      deeper\n"
        "    base\n\n"
        "```\n"
        "\n"
        "    after blank line\n"
        "```\n"
        "\n"
        "```\n"
        "   \n"
        "    after spaces-only line\n"
        "```\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    code_texts = [
        item.text for item in conv_result.document.texts if isinstance(item, CodeItem)
    ]
    assert code_texts == [
        "  key: 1\n  sub:\n    x: 2",
        "  deeper\nbase",
        "    after blank line",
        "    after spaces-only line",
    ]


def test_convert_table_keeps_inline_code_spans():
    """Code spans inside GFM table cells are parsed and their text is literal.

    Per the GFM specification, table cells are split on ``|`` before inline
    elements are processed, so a bare ``|`` inside a code span is treated as a
    column separator.  A backslash-escaped pipe (``\\|``) inside a code span is
    resolved to a literal ``|`` by the inline parser and is not a separator.

    What this test verifies:
    - A code span embedded in running text is preserved as a CodeItem.
    - A ``\\|`` inside a code span becomes a literal pipe in the cell text.
    - The text of a code span is literal: HTML entities are not decoded.
    """
    markdown = """| Command | Description |
| --- | --- |
| run `build` now | builds it |
| `a \\| b` | keeps the pipe |
| `&amp;` | stays literal |
| clean | removes it |
"""
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    assert len(conv_result.document.tables) == 1
    table_data = conv_result.document.tables[0].data
    assert table_data.num_rows == 5
    assert table_data.num_cols == 2
    assert [cell.text for cell in table_data.table_cells] == [
        "Command",
        "Description",
        "run build now",
        "builds it",
        "a | b",
        "keeps the pipe",
        "&amp;",
        "stays literal",
        "clean",
        "removes it",
    ]


def test_convert_table_has_no_duplicate_cells():
    """
    Regression test:
    A parsed Markdown table must expose each cell exactly once. The backend used
    to append every cell a second time after passing it to the TableData
    constructor, so table.data.table_cells contained twice the real cell count
    (each grid position appeared twice) in export_to_dict/JSON and anything
    iterating the cells directly.
    """
    markdown = """| Region | Q1 | Q2 |
| --- | --- | --- |
| North | 10 | 20 |
| South | 30 | 40 |
"""
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    table = conv_result.document.tables[0]
    table_data = table.data
    assert len(table_data.table_cells) == table_data.num_rows * table_data.num_cols

    positions = [
        (cell.start_row_offset_idx, cell.start_col_offset_idx)
        for cell in table_data.table_cells
    ]
    assert len(positions) == len(set(positions))


def test_convert_table_without_trailing_pipes():
    """
    Regression test:
    The leading and trailing pipes of a GFM table row are both optional, and the
    backend's own row detector only requires a leading one. Splitting a row with
    [1:-1] assumed both were present, so a row written without the trailing pipe
    lost its last cell and the table came out one column short.
    """
    with_trailing = """| Region | Q1 |
| --- | --- |
| North | 10 |
"""
    without_trailing = """| Region | Q1
| --- | ---
| North | 10
"""
    expected = ["Region", "Q1", "North", "10"]

    for markdown in (with_trailing, without_trailing):
        conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
        assert conv_result.status == ConversionStatus.SUCCESS

        table_data = conv_result.document.tables[0].data
        assert table_data.num_cols == 2
        assert [cell.text for cell in table_data.table_cells] == expected


def test_convert_table_without_leading_pipes():
    """
    Regression test:
    The leading pipe is optional in GFM too, but the row detector only entered
    table mode on a leading pipe, so a table whose header starts with a bare
    cell was never recognized: every row was emitted as plain text, delimiter
    row included.
    """
    no_leading = """Region | Q1 |
--- | --- |
North | 10 |
"""
    no_edges = """Region | Q1
--- | ---
North | 10
"""
    aligned = """Region | Q1
:--- | ---:
North | 10
"""
    expected = ["Region", "Q1", "North", "10"]

    for markdown in (no_leading, no_edges, aligned):
        conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
        assert conv_result.status == ConversionStatus.SUCCESS

        assert len(conv_result.document.tables) == 1
        table_data = conv_result.document.tables[0].data
        assert table_data.num_cols == 2
        assert [cell.text for cell in table_data.table_cells] == expected


def test_convert_table_without_leading_pipes_formatted_header():
    """
    Regression test:
    A header cell in bold or a link is an inline node of its own, so reading the
    paragraph's RawText nodes alone splits one line into several and moves the
    delimiter row out of second place. The header then measured one cell, and
    since rows are trimmed to the header's cell count the data cells went with
    it -- a 2x2 table silently arrived as 1x2, first column dropped to prose.

    With RichTableCell support, formatted header cells produce TextItem objects
    parented under the table (not the document body), so we verify that no text
    items are rooted directly in the body rather than checking doc.texts == [].
    """
    bold_first = """**Region** | Q1
--- | ---
North | 10
"""
    bold_last = """Region | **Q1**
--- | ---
North | 10
"""
    linked = """[Region](https://example.com) | Q1
--- | ---
North | 10
"""
    expected = ["Region", "Q1", "North", "10"]

    for markdown in (bold_first, bold_last, linked):
        conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
        assert conv_result.status == ConversionStatus.SUCCESS

        assert len(conv_result.document.tables) == 1
        table_data = conv_result.document.tables[0].data
        assert table_data.num_cols == 2
        assert [cell.text for cell in table_data.table_cells] == expected
        # No stray items should be emitted directly under the document body;
        # formatted header cells now live inside the table as RichTableCell
        # children, not as top-level prose.
        body_child_crefs = {ref.cref for ref in conv_result.document.body.children}
        assert body_child_crefs == {"#/tables/0"}


def test_convert_pipes_in_prose_stay_text():
    """
    A header without a leading pipe is indistinguishable from prose, so the
    delimiter row on the second line is what makes a paragraph a table. Text
    that merely contains pipes must not be turned into one.
    """
    cases = [
        "Some sentence with a | pipe in it.\n",
        "Some sentence with a | pipe in it.\nAnother | line here.\n",
        # GFM: the delimiter row must match the header row in cell count.
        "Region | Q1\n--- | --- | ---\nNorth | 10\n",
    ]

    for markdown in cases:
        conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
        assert conv_result.status == ConversionStatus.SUCCESS
        assert conv_result.document.tables == []


def test_convert_pipeless_table_does_not_leak_into_later_text():
    """
    Regression guard:
    Detecting a header without a leading pipe needs lookahead, which is only
    available one paragraph at a time, so the decision is taken before
    descending into the rows. If that state outlived the table, a later
    paragraph that merely contains a pipe would be absorbed into it.
    """
    markdown = """Region | Q1
--- | ---
North | 10

Some sentence with a | pipe in it.

Region | Q2
--- | ---
South | 20
"""
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    tables = conv_result.document.tables
    assert len(tables) == 2
    assert [cell.text for cell in tables[0].data.table_cells] == [
        "Region",
        "Q1",
        "North",
        "10",
    ]
    assert [cell.text for cell in tables[1].data.table_cells] == [
        "Region",
        "Q2",
        "South",
        "20",
    ]
    assert "Some sentence with a | pipe in it." in [
        item.text for item in conv_result.document.texts
    ]


def test_convert_table_rows_match_header_cell_count():
    """
    GFM 4.10: "If a row has fewer cells than the header row, empty cells are
    inserted. If it has greater, the excess is ignored." Without that,
    table_cells disagreed with num_rows * num_cols and rows came out ragged.
    """
    short_row = """| a | b | c |
| --- | --- | --- |
| 1 | 2 |
"""
    long_row = """| a | b |
| --- | --- |
| 1 | 2 | 3 |
"""
    for markdown, expected in (
        (short_row, ["a", "b", "c", "1", "2", ""]),
        (long_row, ["a", "b", "1", "2"]),
    ):
        conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
        assert conv_result.status == ConversionStatus.SUCCESS

        table_data = conv_result.document.tables[0].data
        assert [cell.text for cell in table_data.table_cells] == expected
        assert len(table_data.table_cells) == table_data.num_rows * table_data.num_cols


def test_convert_table_cell_with_escaped_pipe():
    """
    Regression test:
    GFM 4.10 example 200: "Include a pipe in a cell's content by escaping it".
    Marko resolves ``\\|`` to a Literal node holding a bare ``|``, which the
    table buffer then took for a cell delimiter: the cell was split in two and
    the row gained a column the header never had.
    """
    leading_pipes = """| a\\|b | c |
| --- | --- |
| d\\|e | f |
"""
    no_leading_pipes = """a\\|b | c
--- | ---
d\\|e | f
"""
    inside_strong = """| **a\\|b** | c |
| --- | --- |
| d\\|e | f |
"""
    expected = ["a|b", "c", "d|e", "f"]

    for markdown in (leading_pipes, no_leading_pipes, inside_strong):
        conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
        assert conv_result.status == ConversionStatus.SUCCESS

        assert len(conv_result.document.tables) == 1
        table_data = conv_result.document.tables[0].data
        assert table_data.num_cols == 2
        assert [cell.text for cell in table_data.table_cells] == expected


def test_convert_escaped_pipe_in_prose_stays_text():
    """
    Regression test:
    An escaped pipe reaches the backend as a Literal node holding a bare ``|``,
    which the row detector read as the leading pipe of a table row. A sentence
    that merely contained ``\\|`` was split into a text item and a spurious
    one-cell table, and the pipe itself never reached the document.

    The expectation is pinned to ``\\*``, an escape the backend already handles,
    so that the assertion covers the pipe's own handling without also freezing
    how inline runs are split into text items.
    """
    for template in ("Some sentence with a \\{c} pipe in it.\n", "a \\{c} b\n"):
        pipe_result = get_converter().convert_string(
            template.format(c="|"), format=InputFormat.MD
        )
        star_result = get_converter().convert_string(
            template.format(c="*"), format=InputFormat.MD
        )
        assert pipe_result.status == ConversionStatus.SUCCESS
        assert star_result.status == ConversionStatus.SUCCESS

        assert pipe_result.document.tables == []
        assert [item.text for item in pipe_result.document.texts] == [
            item.text.replace("*", "|") for item in star_result.document.texts
        ]


def test_convert_table_escaped_pipe_does_not_add_a_column():
    """
    The same defect with whitespace around the escaped pipe. Only the cell
    count is asserted here: the spaces that surround an inline fragment are
    dropped by a separate defect (#3991), so the cell text is not yet stable.
    """
    markdown = """| a \\| b | c |
| --- | --- |
| d | f |
"""
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    table_data = conv_result.document.tables[0].data
    assert table_data.num_cols == 2
    assert table_data.num_rows == 2
    assert len(table_data.table_cells) == 4


def test_convert_table_cell_with_pipe_character_reference():
    """
    Regression test:
    A pipe written as a character reference is cell content, in any of its
    spellings. Only ``&#124;``, ``&#x7C;`` and ``&vert;`` were kept encoded until
    the row was split; ``&#x7c;``, ``&verbar;`` and the rest were decoded first,
    so the cell was cut at the pipe, the remainder shifted into the next column,
    and the last cell of the row was dropped.
    """
    spellings = [
        "&#124;",
        "&#x7C;",
        "&vert;",
        "&#x7c;",
        "&#x07C;",
        "&#0124;",
        "&verbar;",
        "&VerticalLine;",
    ]
    expected = ["Metric", "Formula", "Notes", "MAE", "|y - x|", "same units"]

    for pipe in spellings:
        leading_pipes = f"""| Metric | Formula | Notes |
| --- | --- | --- |
| MAE | {pipe}y - x{pipe} | same units |
"""
        no_leading_pipes = f"""Metric | Formula | Notes
--- | --- | ---
MAE | {pipe}y - x{pipe} | same units
"""
        for markdown in (leading_pipes, no_leading_pipes):
            conv_result = get_converter().convert_string(
                markdown, format=InputFormat.MD
            )
            assert conv_result.status == ConversionStatus.SUCCESS

            assert len(conv_result.document.tables) == 1, pipe
            table_data = conv_result.document.tables[0].data
            assert table_data.num_cols == 3, pipe
            assert [cell.text for cell in table_data.table_cells] == expected, pipe


def test_utf8_bom_does_not_hide_the_first_heading(tmp_path):
    """A leading UTF-8 BOM must not survive into the first line.

    Decoding with plain utf-8 kept it, so "# Title" started with U+FEFF, marko
    parsed the line as a paragraph instead of a heading, and the BOM reached the
    exported text. Both the stream and the file path are covered, since each
    decodes separately.
    """
    md_bytes = "\ufeff# Title\n\nSome body text.\n".encode()
    converter = get_converter()

    stream_doc = converter.convert(
        DocumentStream(name="bom.md", stream=BytesIO(md_bytes)),
        raises_on_error=True,
    ).document

    md_file = tmp_path / "bom.md"
    md_file.write_bytes(md_bytes)
    file_doc = converter.convert(md_file, raises_on_error=True).document

    for doc in (stream_doc, file_doc):
        assert doc.texts[0].label == "title"
        assert doc.texts[0].text == "Title"
        assert doc.texts[1].text == "Some body text."


def test_convert_line_breaks():
    """GFM line-break semantics are correctly mapped to DoclingDocument text fields.

    - Soft break (bare newline): two runs joined with a space.
    - Hard break (two trailing spaces or backslash before newline): two runs joined with '\\n'.
    - Paragraph break (blank line): two separate TextItems.
    - Hard break across a formatting boundary: runs that differ in formatting are
      kept as separate TextItems; the break does not merge them.
    - Hard and soft breaks inside list items are handled the same as in paragraphs,
      and do not bleed across sibling items.
    - Multiple hard breaks and mixed hard+soft breaks in one paragraph are all preserved.
    """
    opt = MarkdownBackendOptions()

    # Soft break: joined with a space (GFM §6.7)
    doc = _convert_markdown("Author 1\nAffiliation 1", opt)
    assert len(doc.texts) == 1
    assert doc.texts[0].text == "Author 1 Affiliation 1"

    # Hard break (trailing spaces): joined with '\n'
    doc = _convert_markdown("Author 1  \nAffiliation 1", opt)
    assert len(doc.texts) == 1
    assert doc.texts[0].text == "Author 1\nAffiliation 1"

    # Paragraph break: two separate items
    doc = _convert_markdown("Author 1\n\nAffiliation 1", opt)
    assert len(doc.texts) == 2
    assert doc.texts[0].text == "Author 1"
    assert doc.texts[1].text == "Affiliation 1"

    # Hard break across a formatting boundary: the break is preserved as a
    # leading '\n' on the run that follows, since the runs cannot be merged.
    doc = _convert_markdown("Author **John**  \nUniversity XYZ", opt)
    assert len(doc.texts) == 3
    assert doc.texts[0].text == "Author "
    assert doc.texts[0].formatting is None
    assert doc.texts[1].text == "John"
    assert doc.texts[1].formatting is not None
    assert doc.texts[1].formatting.bold is True
    assert doc.texts[2].text == "\nUniversity XYZ"
    assert doc.texts[2].formatting is None

    # Multiple hard breaks in one paragraph
    doc = _convert_markdown("Line1  \nLine2  \nLine3", opt)
    assert len(doc.texts) == 1
    assert doc.texts[0].text == "Line1\nLine2\nLine3"

    # Mixed hard + soft in one paragraph
    doc = _convert_markdown("Line1  \nLine2\nLine3", opt)
    assert len(doc.texts) == 1
    assert doc.texts[0].text == "Line1\nLine2 Line3"

    # Hard break in a list item
    doc = _convert_markdown("- Item 1  \n  continued", opt)
    list_items = [t for t in doc.texts if t.label == "list_item"]
    assert len(list_items) == 1
    assert list_items[0].text == "Item 1\ncontinued"

    # Multiple hard breaks in one list item
    doc = _convert_markdown("- first  \nsecond  \nthird", opt)
    list_items = [t for t in doc.texts if t.label == "list_item"]
    assert len(list_items) == 1
    assert list_items[0].text == "first\nsecond\nthird"

    # Hard break does not bleed into the next sibling list item
    doc = _convert_markdown("- Item 1  \n  continued\n- Item 2", opt)
    list_items = [t for t in doc.texts if t.label == "list_item"]
    assert len(list_items) == 2
    assert list_items[0].text == "Item 1\ncontinued"
    assert list_items[1].text == "Item 2"

    # Soft break in a list item: joined with a space
    doc = _convert_markdown("- First\n  Second\n- Item 2", opt)
    list_items = [t for t in doc.texts if t.label == "list_item"]
    assert len(list_items) == 2
    assert list_items[0].text == "First Second"
    assert list_items[1].text == "Item 2"


def test_convert_line_break_next_to_code_span():
    """Text after a line break is not merged into a preceding code span.

    A code span is its own item, so the prose that follows it stays a separate
    TextItem whether the break comes before or after the span (soft or hard),
    also inside a list item.
    """
    opt = MarkdownBackendOptions()

    def items(markdown: str):
        doc = _convert_markdown(markdown, opt)
        return [(str(t.label), t.text) for t in doc.texts]

    # Runs keep their boundary whitespace; a soft break before the code span
    # becomes a plain " " run, never a space inside the code run.

    # No break: the reference behaviour
    assert items("Already in `Reference/`. Done.") == [
        ("text", "Already in "),
        ("code", "Reference/"),
        ("text", ". Done."),
    ]

    # Soft break before the code span
    assert items("Already in\n`Reference/`. Done.") == [
        ("text", "Already in"),
        ("text", " "),
        ("code", "Reference/"),
        ("text", ". Done."),
    ]

    # Hard break before the code span
    assert items("Already in  \n`Reference/`. Done.") == [
        ("text", "Already in"),
        ("text", "\n"),
        ("code", "Reference/"),
        ("text", ". Done."),
    ]

    # Soft break after the code span
    assert items("Already in `Reference/`\n. Done.") == [
        ("text", "Already in "),
        ("code", "Reference/"),
        ("text", " . Done."),
    ]

    # Hard break after the code span: the break is kept as a leading '\\n' on
    # the run that follows, as across a formatting boundary.
    assert items("Already in `Reference/`  \n. Done.") == [
        ("text", "Already in "),
        ("code", "Reference/"),
        ("text", "\n. Done."),
    ]

    # Two code spans after a soft break
    assert items("Already in\n`Reference/` and `Other/`. Done.") == [
        ("text", "Already in"),
        ("text", " "),
        ("code", "Reference/"),
        ("text", " and "),
        ("code", "Other/"),
        ("text", ". Done."),
    ]

    # Inside a list item (its mixed content lives in an inline group)
    assert items("- Already in\n  `Reference/`. Done.") == [
        ("list_item", ""),
        ("text", "Already in"),
        ("text", " "),
        ("code", "Reference/"),
        ("text", ". Done."),
    ]


def test_ordered_list_preserves_start_number():
    """Ordered lists that start at a number other than 1 must preserve that number.

    A list written as `5. foo\\n6. bar` must export as `5. foo\\n6. bar`,
    not `1. foo\\n2. bar`.
    """
    markdown = "5. foo\n6. bar\n7. baz\n"
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    items = list(conv_result.document.texts)
    assert len(items) == 3
    assert [item.marker for item in items] == ["5.", "6.", "7."]

    exported = conv_result.document.export_to_markdown()
    assert exported == "5. foo\n6. bar\n7. baz"


def test_ordered_list_split_by_prose_preserves_numbers():
    """A procedure interrupted by prose must keep sequence numbers across the break.

    Steps 1-2, a prose paragraph, then steps 3-4 in the source must come back
    with exactly those numbers: the second list must NOT restart at 1.
    """
    markdown = (
        "1. Install the package.\n"
        "2. Set the API key.\n"
        "\n"
        "Restart the shell before continuing.\n"
        "\n"
        "3. Run the import.\n"
        "4. Check the output.\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    exported = conv_result.document.export_to_markdown()
    assert "1. Install the package." in exported
    assert "2. Set the API key." in exported
    assert "3. Run the import." in exported
    assert "4. Check the output." in exported
    # Guard against the "two step 1s" regression explicitly.
    lines = [
        ln for ln in exported.splitlines() if ln.startswith(("1.", "2.", "3.", "4."))
    ]
    assert lines == [
        "1. Install the package.",
        "2. Set the API key.",
        "3. Run the import.",
        "4. Check the output.",
    ]


def test_ordered_list_numbers_survive_html_block():
    """A Markdown file with an HTML block is converted again through HTML.

    The list numbers must survive that round trip, like in a file without HTML.
    """
    markdown = "5. foo\n6. bar\n\nRestart the shell.\n\n7. baz\n\n<div>note</div>\n"
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    items = [item for item in conv_result.document.texts if item.label == "list_item"]
    assert [item.marker for item in items] == ["5.", "6.", "7."]
    assert conv_result.document.export_to_markdown() == (
        "5. foo\n6. bar\n\nRestart the shell.\n\n7. baz\n\nnote"
    )


def test_standard_ordered_list_still_starts_at_one():
    """Ordinary 1-based ordered lists must continue to export as 1-based."""
    markdown = "1. alpha\n2. beta\n3. gamma\n"
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    exported = conv_result.document.export_to_markdown()
    assert exported == "1. alpha\n2. beta\n3. gamma"


def test_convert_table_cell_whitespace_around_inline_emphasis():
    """Verify that whitespace around inline emphasis inside table cells is preserved.

    Leading space after emphasis, trailing space before emphasis, and space
    between adjacent inline formatting runs must all be preserved.
    """
    markdown = (
        "| Letter | Word |\n"
        "|---|---|\n"
        "| **C** Cadre | x |\n"
        "| foo **bar** | y |\n"
        "| **A** **B** | z |\n"
        "| *italic* and **bold** | w |\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    table = conv_result.document.tables[0].data
    cell_texts = [cell.text for cell in table.table_cells]
    assert cell_texts == [
        "Letter",
        "Word",
        "C Cadre",
        "x",
        "foo bar",
        "y",
        "A B",
        "z",
        "italic and bold",
        "w",
    ]


def test_rich_table_cell_runs_keep_boundary_whitespace():
    """Rich-cell runs carry their own boundary whitespace; only the cell edges are trimmed."""
    from docling_core.types.doc import RichTableCell

    markdown = (
        "| Cell | Note |\n"
        "|---|---|\n"
        "| **C** Cadre | x |\n"
        "| **A** **B** | y |\n"
        "|  Install with `pip install x` first.  | z |\n"
    )
    doc = get_converter().convert_string(markdown, format=InputFormat.MD).document

    runs = [
        [
            ref.resolve(doc).text
            for ref in cell.ref.resolve(doc).children[0].resolve(doc).children
        ]
        for cell in doc.tables[0].data.table_cells
        if isinstance(cell, RichTableCell)
    ]
    assert runs == [
        ["C", " Cadre"],
        ["A", " ", "B"],
        ["Install with ", "pip install x", " first."],
    ]
    rows = [
        line.split("|")[1].strip() for line in doc.export_to_markdown().splitlines()
    ]
    assert rows[2:] == [
        "**C** Cadre",
        "**A** **B**",
        "Install with `pip install x` first.",
    ]


def test_line_break_does_not_cross_block_boundary():
    """A line break only joins runs of its own paragraph.

    When no text run follows a break inside its paragraph (the paragraph ends in
    inline HTML such as ``<br>``, a code span or an image without alt text, or
    the next lines are table rows), the next block starts with no break pending:
    its text is not joined onto the paragraph, a code block or the marker item
    of an HTML block.
    """
    opt = MarkdownBackendOptions()

    def items(markdown: str):
        doc = _convert_markdown(markdown, opt)
        return [(str(t.label), t.text) for t in doc.texts]

    # Paragraph ending in inline HTML, then another paragraph
    assert items("Intro\n<br>\n\nAfter") == [("text", "Intro"), ("text", "After")]

    # Same with a hard break
    assert items("Intro  \n<br>\n\nAfter") == [("text", "Intro"), ("text", "After")]

    # Followed by a block quote
    assert items("Intro\n<br>\n\n> quoted") == [("text", "Intro"), ("text", "quoted")]

    # The lines after the break are table rows
    assert items("Intro\n| A | B |\n|---|---|\n| 1 | 2 |\n\nAfter") == [
        ("text", "Intro"),
        ("text", "After"),
    ]

    # The paragraph ends in an image without alt text
    assert items("Intro\n![](x.png)\n\nAfter") == [("text", "Intro"), ("text", "After")]

    # A fenced code block does not take in the paragraph after it
    assert items("Intro\n<br>\n\n```\ncode\n```\n\nAfter") == [
        ("text", "Intro"),
        ("code", "code"),
        ("text", "After"),
    ]

    # A code span at the end of a paragraph does not take in the next paragraph
    assert items("Intro\n`code`\n\nAfter") == [
        ("text", "Intro"),
        ("text", " "),
        ("code", "code"),
        ("text", "After"),
    ]

    # An HTML block: the next paragraph used to be joined onto the block's
    # marker item, so the HTML round trip in convert() raised a RuntimeError.
    assert items("Intro\n<br>\n\n<div>block</div>\n\nAfter") == [
        ("text", "Intro"),
        ("text", "block"),
        ("text", "After"),
    ]


def test_rich_table_cell_bold_and_italic():
    """Cells with bold or italic content are emitted as RichTableCell.

    The ``cell.text`` property returns the plain-text summary; the rich
    content (formatting and inline children) is accessible through
    ``RichTableCell.ref``.
    """
    from docling_core.types.doc import Formatting, RichTableCell, TableCell, TextItem

    markdown = (
        "| **Header** | Plain |\n"
        "| --- | --- |\n"
        "| *italic* value | plain value |\n"
        "| **bold** and normal | data |\n"
        "| plain only | also plain |\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    assert len(conv_result.document.tables) == 1
    table = conv_result.document.tables[0]
    cells = table.data.table_cells

    # Header row: first cell is rich (bold), second is plain
    assert isinstance(cells[0], RichTableCell)
    assert cells[0].text == "Header"
    assert cells[0].column_header is True
    assert isinstance(cells[1], TableCell)
    assert not isinstance(cells[1], RichTableCell)
    assert cells[1].text == "Plain"

    # Data row 1: first cell has italic
    italic_cell = cells[2]
    assert isinstance(italic_cell, RichTableCell)
    assert italic_cell.text == "italic value"
    doc = conv_result.document
    group = italic_cell.ref.resolve(doc)
    inline = group.children[0].resolve(doc)
    items = [ref.resolve(doc) for ref in inline.children]
    fmt_items = [
        i
        for i in items
        if isinstance(i, TextItem) and i.formatting is not None and i.formatting.italic
    ]
    assert fmt_items, "Expected at least one italic TextItem inside the cell"

    # Data row 2: mixed bold + plain
    mixed_cell = cells[4]
    assert isinstance(mixed_cell, RichTableCell)
    assert mixed_cell.text == "bold and normal"

    # Data row 3: fully plain — plain TableCell
    plain_cell = cells[6]
    assert not isinstance(plain_cell, RichTableCell)
    assert plain_cell.text == "plain only"


def test_rich_table_cell_inline_code():
    """Code spans in table cells are preserved as CodeItem objects.

    The CodeItem text is literal — HTML entities inside a code span are not
    decoded.  ``cell.text`` provides the plain-text summary of the whole cell.
    """
    from docling_core.types.doc import CodeItem, RichTableCell

    markdown = (
        "| Command | Result |\n"
        "| --- | --- |\n"
        "| run `build` now | ok |\n"
        "| check `&amp;` entity | literal |\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    doc = conv_result.document
    assert len(doc.tables) == 1
    cells = doc.tables[0].data.table_cells

    # "run `build` now" → RichTableCell; cell.text is the plain-text summary
    run_cell = cells[2]
    assert isinstance(run_cell, RichTableCell)
    assert run_cell.text == "run build now"

    # Verify a CodeItem exists inside the cell with text "build"
    group = run_cell.ref.resolve(doc)
    inline = group.children[0].resolve(doc)
    code_items = [
        ref.resolve(doc)
        for ref in inline.children
        if isinstance(ref.resolve(doc), CodeItem)
    ]
    assert len(code_items) == 1
    assert code_items[0].text == "build"

    # "check `&amp;` entity" — cell.text uses literal code text (not decoded)
    entity_cell = cells[4]
    assert isinstance(entity_cell, RichTableCell)
    assert entity_cell.text == "check &amp; entity"

    # The CodeItem inside the entity cell must hold the un-decoded entity
    group2 = entity_cell.ref.resolve(doc)
    inline2 = group2.children[0].resolve(doc)
    code_items2 = [
        ref.resolve(doc)
        for ref in inline2.children
        if isinstance(ref.resolve(doc), CodeItem)
    ]
    assert len(code_items2) == 1
    assert code_items2[0].text == "&amp;"


def test_rich_table_cell_hyperlink():
    """Links inside table cells are stored as RichTableCell with hyperlink."""
    from docling_core.types.doc import RichTableCell

    markdown = (
        "| Source | Notes |\n"
        "| --- | --- |\n"
        "| [Docling](https://github.com/docling-project/docling) | repo |\n"
        "| plain | text |\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    doc = conv_result.document
    cells = doc.tables[0].data.table_cells

    # Link cell must be rich
    link_cell = cells[2]
    assert isinstance(link_cell, RichTableCell)
    assert link_cell.text == "Docling"

    # The TextItem inside should carry the hyperlink
    group = link_cell.ref.resolve(doc)
    inline = group.children[0].resolve(doc)
    linked = [ref.resolve(doc) for ref in inline.children if ref.resolve(doc).hyperlink]
    assert linked, "Expected a TextItem with a hyperlink inside the link cell"
    assert "docling-project" in str(linked[0].hyperlink)


def test_rich_table_cell_autolinks():
    """Angle-bracket autolinks and bare GFM URLs in cells become RichTableCell.

    All three link syntaxes supported in GFM table cells must produce a
    ``RichTableCell`` whose inline ``TextItem`` carries the hyperlink:

    - ``<https://url>`` — CommonMark angle-bracket autolink
      (``marko.inline.AutoLink``)
    - ``https://url`` — GFM bare-URL extension (``gfm_el.Url``, a subclass
      of ``AutoLink``)
    - ``[label](url)`` — explicit inline link (``marko.inline.Link``)
    """
    from docling_core.types.doc import RichTableCell

    markdown = (
        "| Type | URL |\n"
        "| --- | --- |\n"
        "| angle bracket | <https://example.com/ab> |\n"
        "| gfm bare | https://example.com/gfm |\n"
        "| explicit | [label](https://example.com/ex) |\n"
        "| plain | no link |\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    doc = conv_result.document
    cells = doc.tables[0].data.table_cells

    def _hyperlinks(cell):
        group = cell.ref.resolve(doc)
        inline = group.children[0].resolve(doc)
        return [
            str(ref.resolve(doc).hyperlink)
            for ref in inline.children
            if ref.resolve(doc).hyperlink
        ]

    # Angle-bracket autolink (row 1, col 1 → cells[3])
    ab_cell = cells[3]
    assert isinstance(ab_cell, RichTableCell)
    assert ab_cell.text == "https://example.com/ab"
    assert any("example.com/ab" in h for h in _hyperlinks(ab_cell))

    # GFM bare URL (row 2, col 1 → cells[5])
    gfm_cell = cells[5]
    assert isinstance(gfm_cell, RichTableCell)
    assert gfm_cell.text == "https://example.com/gfm"
    assert any("example.com/gfm" in h for h in _hyperlinks(gfm_cell))

    # Explicit link — label text, not the URL itself (row 3, col 1 → cells[7])
    ex_cell = cells[7]
    assert isinstance(ex_cell, RichTableCell)
    assert ex_cell.text == "label"
    assert any("example.com/ex" in h for h in _hyperlinks(ex_cell))

    # Plain cell — no RichTableCell (row 4, col 1 → cells[9])
    plain_cell = cells[9]
    assert not isinstance(plain_cell, RichTableCell)


def test_autolinks_outside_table_cells():
    """Autolinks in paragraphs, list items and headings keep their hyperlink.

    ``marko.inline.AutoLink`` (``<https://url>``, and the GFM bare URL
    ``gfm_el.Url``, a subclass of ``AutoLink``) is not a subclass of
    ``marko.inline.Link``, so it needs its own check, as in table cells.
    """
    markdown = (
        "# Heading <https://example.com/h>\n\n"
        "See <https://example.com/ab> and https://example.com/gfm.\n\n"
        "- item <https://example.com/li>\n"
    )
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    hyperlinks = {
        item.text: str(item.hyperlink)
        for item, _ in conv_result.document.iterate_items()
        if getattr(item, "hyperlink", None)
    }
    assert hyperlinks == {
        "https://example.com/h": "https://example.com/h",
        "https://example.com/ab": "https://example.com/ab",
        "https://example.com/gfm": "https://example.com/gfm",
        "https://example.com/li": "https://example.com/li",
    }


def test_rich_table_cell_no_stray_body_items():
    """Items created for rich table cells must not appear at the body level."""
    markdown = "| **Bold** | *Italic* | plain |\n| --- | --- | --- |\n| a | b | c |\n"
    conv_result = get_converter().convert_string(markdown, format=InputFormat.MD)
    assert conv_result.status == ConversionStatus.SUCCESS

    doc = conv_result.document
    # The only direct body child must be the table itself.
    body_crefs = {ref.cref for ref in doc.body.children}
    assert body_crefs == {"#/tables/0"}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # A soft-wrapped paragraph renders as one line with a space at the wrap point.
        (
            "After the swim,\nit is time to eat\nsomething nice\n",
            "After the swim, it is time to eat something nice",
        ),
        # Emphasis boundaries keep the source spacing, and none is invented.
        ("Foo *emph* bar\n", "Foo *emph* bar"),
        (
            "The pipe (| or `|`) only in tables.\n",
            "The pipe (| or `|`) only in tables.",
        ),
        # No space at the boundary in the source, so none in the output.
        ("a*b*c\n", "a*b*c"),
    ],
)
def test_inline_whitespace_round_trips_through_markdown(source, expected):
    """Marko run boundaries survive: the export reproduces the source line."""
    stream = BytesIO(source.encode())
    in_doc = InputDocument(
        path_or_stream=stream,
        format=InputFormat.MD,
        backend=MarkdownDocumentBackend,
        filename="test.md",
    )
    doc = MarkdownDocumentBackend(in_doc=in_doc, path_or_stream=stream).convert()
    assert doc.export_to_markdown() == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        pytest.param(
            "---\ntitle: T\n---\n\n# H\n\nbody\n",
            "# H\n\nbody",
            id="basic",
        ),
        pytest.param(
            "---\r\ntitle: T\r\n---\r\n\r\n# H\r\n\r\nbody\r\n",
            "# H\n\nbody",
            id="crlf",
        ),
        pytest.param(
            "---\ntitle: T\n\ntags: [a, b]\n---\n\n# H\n\nbody\n",
            "# H\n\nbody",
            id="blank-line-inside-frontmatter",
        ),
        pytest.param(
            "---\ntitle: T\n...\n\n# H\n\nbody\n",
            "# H\n\nbody",
            id="dots-terminator",
        ),
        pytest.param(
            "---\n\n# H\n\nbody\n",
            "# H\n\nbody",
            id="thematic-break-opening",
        ),
        pytest.param(
            "---\n\nNote: this is important.\n\n---\n\nbody\n",
            "Note: this is important.\n\nbody",
            id="thematic-break-then-yaml-like-paragraph",
        ),
        pytest.param(
            "---\nJust a sentence\n---\n\nbody\n",
            "## Just a sentence\n\nbody",
            id="setext-block-is-not-frontmatter",
        ),
        pytest.param(
            "---\n---\n\n# H\n\nbody\n",
            "# H\n\nbody",
            id="empty-frontmatter-not-a-mapping",
        ),
        pytest.param(
            "---\ntitle: T\n---",
            "",
            id="closing-delimiter-at-eof",
        ),
        pytest.param(
            "---   \ntitle: T\n---  \n\n# H\n\nbody\n",
            "# H\n\nbody",
            id="trailing-spaces-on-delimiters",
        ),
    ],
)
def test_convert_strips_leading_frontmatter(markdown: str, expected: str) -> None:
    converter = get_converter()
    conv_result = converter.convert_string(markdown, format=InputFormat.MD)

    assert conv_result.status == ConversionStatus.SUCCESS
    assert conv_result.document.export_to_markdown() == expected


def test_convert_frontmatter_followed_by_content_keeps_the_content():
    """Frontmatter directly followed by content must not swallow the content,
    even when a later thematic break is present in the document."""
    converter = get_converter()
    markdown = "---\ntitle: T\n---\nIntro\nSection\n---\n\nbody\n"

    conv_result = converter.convert_string(markdown, format=InputFormat.MD)

    assert conv_result.status == ConversionStatus.SUCCESS
    pred_md = conv_result.document.export_to_markdown()
    assert "title: T" not in pred_md
    assert "Intro" in pred_md
    assert "Section" in pred_md
    assert "body" in pred_md


def test_pipe_in_lazy_continuation_line_does_not_hang():
    """The hang is an infinite loop, so a daemon thread turns it into a failure."""
    convert = get_converter().convert_string
    md = "- a\n  - b\n  |x| y\n"
    result: list[ConversionResult] = []
    thread = Thread(
        target=lambda: result.append(convert(md, format=InputFormat.MD)), daemon=True
    )
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert "|x| y" in result[0].document.export_to_markdown().replace("\\", "")


@pytest.mark.parametrize(
    ("markdown", "expected_items"),
    [
        pytest.param(
            r"snake\_case here", [("text", "snake_case here")], id="underscore"
        ),
        pytest.param(
            r"Price is \$5 and 50\% off",
            [("text", "Price is $5 and 50% off")],
            id="dollar-and-percent",
        ),
        pytest.param(r"\*not emphasis\*", [("text", "*not emphasis*")], id="stars"),
        pytest.param(r"1\. not a list", [("text", "1. not a list")], id="list-marker"),
        pytest.param(
            r"- item with \* star", [("list_item", "item with * star")], id="list-item"
        ),
        pytest.param(r"# Head \# x", [("title", "Head # x")], id="heading"),
        pytest.param(r"> quote \* star", [("text", "quote * star")], id="quote"),
        pytest.param(
            r"Use `x` and snake\_case",
            [("text", "Use "), ("code", "x"), ("text", " and snake_case")],
            id="inline-code-stays-separate",
        ),
        pytest.param(
            r"**bold \* star** plain",
            [("text", "bold * star"), ("text", " plain")],
            id="emphasis-stays-separate",
        ),
        # An escape protects the entity around it: the text stays as written.
        pytest.param(r"a \&amp; b", [("text", "a &amp; b")], id="escaped-ampersand"),
        pytest.param(r"&\#35;x", [("text", "&#35;x")], id="entity-split-by-hash"),
        pytest.param(
            r"&amp\; e", [("text", "&amp; e")], id="entity-split-by-semicolon"
        ),
        pytest.param(
            r"&\#169; vs &#169;",
            [("text", "&#169; vs ©")],
            id="escaped-and-real-entity",
        ),
        pytest.param(
            r"R&D &amp; \_x &#169;",
            [("text", "R&D & _x ©")],
            id="entities-around-escape",
        ),
    ],
)
def test_backslash_escape_stays_in_its_text_run(
    markdown: str, expected_items: list[tuple[str, str]]
):
    """A backslash escape is part of the text run around it, not a separate item."""
    doc = _convert_markdown(markdown, MarkdownBackendOptions())

    assert [(str(item.label), item.text) for item in doc.texts] == expected_items
    # One run of text is one item, so no inline group wraps it.
    if len(expected_items) == 1:
        assert not [g for g in doc.groups if g.label == GroupLabel.INLINE]


def test_backslash_escape_in_link_text_keeps_the_hyperlink():
    """An escape inside link text stays in the one text item that has the link."""
    doc = _convert_markdown(r"[a\_b](http://x.y)", MarkdownBackendOptions())

    assert [item.text for item in doc.texts] == ["a_b"]
    assert str(doc.texts[0].hyperlink) == "http://x.y/"


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("[API](https://api.example.com:{port}/v1)", id="bad_port"),
        pytest.param("[API](http://1.2.3.256/x)", id="bad_ip"),
        pytest.param("[API]()", id="empty"),
    ],
)
def test_malformed_link_destination_keeps_text_without_hyperlink(markdown: str):
    """A URL that is not valid is dropped, not read as a path that loses its //."""
    doc = _convert_markdown(markdown, MarkdownBackendOptions())

    assert [(item.text, item.hyperlink) for item in doc.texts] == [("API", None)]
    assert doc.export_to_markdown() == "API"


def test_backslash_escape_in_rich_table_cell_stays_in_its_text_run():
    """The runs inside a rich cell are `z` and `* w`, not `z`, `*` and `w`."""
    doc = _convert_markdown("| h |\n|---|\n| **z**\\* w |", MarkdownBackendOptions())

    assert [item.text for item in doc.texts] == ["z", "* w"]


@pytest.mark.parametrize(
    ("markdown", "expected_items"),
    [
        pytest.param(
            "&copy; &notin; &#169; &#xA9; &#XA9; &lt;b&gt; &amp; c",
            [("text", "© ∉ © © © <b> & c")],
            id="terminated",
        ),
        # CommonMark maps a number to its code point, without the HTML5 remapping.
        pytest.param(
            "&#128; &#x80; &#1; &#0; &#xD800; &#x110000; &#1114111;",
            [("text", "\x80 \x80 \x01 \ufffd \ufffd \ufffd \U0010ffff")],
            id="numeric-code-point",
        ),
        # CommonMark decodes only a reference that ends with a semicolon.
        pytest.param("&copy a &amp b", [("text", "&copy a &amp b")], id="no-semicolon"),
        pytest.param("&notit; a", [("text", "&notit; a")], id="legacy-prefix"),
        pytest.param("&nosuch; a", [("text", "&nosuch; a")], id="unknown-name"),
        pytest.param(
            "&#xyz; &#; &#12345678;",
            [("text", "&#xyz; &#; &#12345678;")],
            id="invalid-number",
        ),
        pytest.param(
            r"&copy a\_b &copy;", [("text", "&copy a_b ©")], id="in-merged-run"
        ),
        pytest.param("# &copy x &copy;", [("title", "&copy x ©")], id="heading"),
        pytest.param("- &copy x &copy;", [("list_item", "&copy x ©")], id="list-item"),
        pytest.param(
            "[&copy a &copy;](http://x.y)", [("text", "&copy a ©")], id="link-text"
        ),
        pytest.param(
            '![alt](http://x.y/a.png "&copy a &copy;")',
            [("caption", "&copy a ©"), ("text", "alt")],
            id="image-title",
        ),
        pytest.param(
            "| h |\n|---|\n| &copy a &copy; |",
            [("cell", "h"), ("cell", "&copy a ©")],
            id="table-cell",
        ),
        pytest.param(
            "| h |\n|---|\n| **b** &copy a &copy; |",
            [
                ("text", "b"),
                ("text", " &copy a ©"),
                ("cell", "h"),
                ("cell", "b &copy a ©"),
            ],
            id="rich-table-cell",
        ),
        pytest.param(
            '| h |\n|---|\n| ![alt](http://x.y/a.png "&copy a &copy;") |',
            [("caption", "&copy a ©"), ("cell", "h"), ("cell", "alt")],
            id="table-cell-image-title",
        ),
    ],
)
def test_character_reference_is_decoded_only_when_terminated(
    markdown: str, expected_items: list[tuple[str, str]]
):
    """A character reference is decoded as in CommonMark, only if it ends with `;`."""
    doc = _convert_markdown(markdown, MarkdownBackendOptions())

    items = [(str(item.label), item.text) for item in doc.texts]
    items += [
        ("cell", cell.text) for table in doc.tables for cell in table.data.table_cells
    ]
    assert items == expected_items


def test_image_caption_is_parented_under_its_picture():
    """An image caption must be a child of its picture, not at the body top level."""
    markdown = (
        '- Item with image ![alt](http://x.y/a.png "List caption")\n'
        "\n"
        "| Cell |\n"
        "| --- |\n"
        '| ![alt](http://x.y/b.png "Table caption") |\n'
    )
    doc = _convert_markdown(markdown, MarkdownBackendOptions())

    captions = [t for t in doc.texts if t.label == DocItemLabel.CAPTION]
    assert len(captions) == 2

    list_caption = next(c for c in captions if c.text == "List caption")
    table_caption = next(c for c in captions if c.text == "Table caption")

    list_picture = list_caption.parent.resolve(doc)
    table_picture = table_caption.parent.resolve(doc)

    assert isinstance(list_picture, PictureItem)
    assert list_caption.get_ref() in list_picture.captions

    assert isinstance(table_picture, PictureItem)
    assert table_caption.get_ref() in table_picture.captions

    assert list_picture.parent.cref != "#/body"
    assert table_picture.parent.cref != "#/body"
