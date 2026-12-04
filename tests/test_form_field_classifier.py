# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The classifier keying of form fields, on small synthetic pages.

The trees here are written by hand: one tree that prefers the nearest text
before a value, outside it, and rejects text after it. They stand in for a
fitted model, so the checks exercise the candidates, the choice and the way
the stage uses the result, not the quality of a model.
"""

import logging
from pathlib import Path, PurePath
from unittest.mock import MagicMock

import numpy as np
import pytest
from docling_core.types.doc import BoundingBox, DocItemLabel, Size
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfCellRenderingMode,
    PdfTextCell,
    PdfWidget,
    TextCell,
)

from docling.datamodel.base_models import (
    Cluster,
    InputFormat,
    LayoutPrediction,
    Page,
)
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.form_field_model_specs import (
    FORM_FIELD_CLASSIFIER_FILE,
    FORM_FIELD_CLASSIFIER_FOLDER,
)
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.models.stages.form_field import form_field_model
from docling.models.stages.form_field.form_field_model import PdfFormFieldModel
from docling.models.stages.form_field.keying import classifier, trees
from docling.models.stages.form_field.keying.classifier import (
    FEATURE_NAMES,
    STATUS,
    classify,
)
from docling.models.stages.form_field.keying.solver import assign
from docling.models.stages.form_field.keying.trees import TreeEnsemble
from docling.models.stages.form_field.keying.words import page_text, trim

HEIGHT = 100.0


def nearest_before() -> TreeEnsemble:
    """Text after the value or over it: no; else the nearer and shorter, the better."""
    f = FEATURE_NAMES.index
    return TreeEnsemble(
        names=tuple(FEATURE_NAMES),
        baseline=0.0,
        feature=np.array(
            [[f("b_right"), f("b_value_in"), 0, f("b_gap"), 0, f("t_words"), 0, 0, 0]]
        ),
        threshold=np.array([[0.0, 0.01, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0]]),
        left=np.array([[1, 3, 0, 5, 0, 7, 0, 0, 0]]),
        right=np.array([[2, 4, 0, 6, 0, 8, 0, 0, 0]]),
        missing_left=np.zeros((1, 9), dtype=bool),
        leaf=np.array([[False, False, True, False, True, False, True, True, True]]),
        value=np.array([[0.0, 0.0, -3.0, 0.0, -3.0, 0.0, 0.0, 2.0, 1.0]]),
    )


def box(left: float, top: float, right: float, bottom: float) -> BoundingBox:
    return BoundingBox(l=left, t=top, r=right, b=bottom)


def text_widget(index: int, bbox: BoundingBox) -> PdfWidget:
    return PdfWidget(
        index=index,
        rect=BoundingRectangle.from_bounding_box(
            bbox.to_bottom_left_origin(page_height=HEIGHT)
        ),
        widget_text="",
        widget_field_type="/Tx",
        widget_field_flags=0,
    )


def word(index: int, text: str, bbox: BoundingBox) -> PdfTextCell:
    return PdfTextCell(
        index=index,
        rect=BoundingRectangle.from_bounding_box(bbox),
        text=text,
        orig=text,
        rendering_mode=PdfCellRenderingMode.FILL_TEXT,
        widget=False,
        font_key="F1",
        font_name="Helvetica",
    )


def line_page(
    words: list[tuple[str, BoundingBox]], widgets: list[BoundingBox]
) -> tuple[Page, Cluster]:
    """One printed line, one text block holding it, and widgets over its blanks."""
    line = BoundingBox.enclosing_bbox([b for _, b in words])
    text = " ".join(t for t, _ in words)
    cell = TextCell(
        index=0,
        rect=BoundingRectangle.from_bounding_box(line),
        text=text,
        orig=text,
        from_ocr=False,
    )
    block = Cluster(id=1, label=DocItemLabel.TEXT, bbox=line, cells=[cell])
    page = Page(page_no=1, size=Size(width=200, height=HEIGHT))
    page.parsed_page = MagicMock(
        widgets=[text_widget(i, b) for i, b in enumerate(widgets)],
        word_cells=[word(i, t, b) for i, (t, b) in enumerate(words)],
        textline_cells=[cell],
    )
    page.predictions.layout = LayoutPrediction(clusters=[block])
    return page, block


def run_stage(page: Page, tmp_path: Path) -> None:
    path = tmp_path / "trees.npz"
    nearest_before().save(path)
    stage = PdfFormFieldModel(enabled=True, keying="classifier", classifier_path=path)
    input_doc = InputDocument.model_construct(
        file=PurePath("input.pdf"),
        document_hash="0" * 64,
        valid=True,
        format=InputFormat.PDF,
    )
    list(stage(ConversionResult(input=input_doc, pages=[page]), [page]))


def keys(page: Page) -> list[str]:
    fields = page.predictions.form_fields
    assert fields is not None
    items = [
        *fields.inline_items.values(),
        *(i for items in fields.form_items.values() for i in items),
        *fields.loose_items,
    ]
    return [item.key_text for item in items]


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Address:______", "Address:"),
        ("______", None),
        ("Total........", "Total"),
        ("e.g.", "e.g."),  # Single dots are punctuation, not a fill run.
    ],
)
def test_fill_runs_leave_the_key_text(text: str, kept: str | None) -> None:
    trimmed = trim(text, (0.0, 0.0, 70.0, 10.0))
    assert (None if trimmed is None else trimmed[0]) == kept
    if trimmed is not None and kept != text:
        # The box shrinks to the kept characters.
        assert trimmed[1][2] < 70.0


def test_two_keys_of_one_line_key_their_own_values(tmp_path: Path) -> None:
    # The layout keeps the line whole; only the words split it in two keys.
    page, block = line_page(
        [
            ("Name", box(10, 10, 30, 20)),
            ("____", box(32, 10, 70, 20)),
            ("Date", box(72, 10, 90, 20)),
            ("of", box(92, 10, 100, 20)),
            ("birth", box(102, 10, 122, 20)),
            ("____", box(124, 10, 170, 20)),
        ],
        [box(33, 10, 69, 20), box(125, 10, 169, 20)],
    )
    run_stage(page, tmp_path)
    assert sorted(keys(page)) == ["Date of birth", "Name"]
    # Every word of the line is in a key: the line leaves the body once.
    assert page.predictions.layout is not None
    assert block not in page.predictions.layout.clusters


def test_a_line_partly_used_as_a_key_stays_in_the_body(tmp_path: Path) -> None:
    page, block = line_page(
        [
            ("Name", box(10, 10, 30, 20)),
            ("____", box(32, 10, 70, 20)),
            ("(see", box(72, 10, 90, 20)),
            ("instructions)", box(92, 10, 140, 20)),
        ],
        [box(33, 10, 69, 20)],
    )
    run_stage(page, tmp_path)
    assert keys(page) == ["Name"]
    # The rest of the line is not key text, so no part of it is removed.
    assert page.predictions.layout is not None
    assert block in page.predictions.layout.clusters
    assert [c.text for c in block.cells] == ["Name ____ (see instructions)"]


def test_an_ocr_line_stays_in_the_body(tmp_path: Path) -> None:
    # OCR merged printed text that has no native word into the line: the keys
    # use all the native words, but not all the text.
    page, block = two_key_line()
    cell = block.cells[0]
    cell.text = cell.orig = "Name ____ Date ____ (see instructions)"
    cell.from_ocr = True
    run_stage(page, tmp_path)
    assert page.predictions.layout is not None
    assert block in page.predictions.layout.clusters
    assert [c.text for c in block.cells] == ["Name ____ Date ____ (see instructions)"]


def test_values_of_overlapping_groups_are_keyed_once() -> None:
    # The cheapest geometric candidate of "Caption" groups values 1 and 2 for
    # value 1, but values 1, 2 and 3 for value 3. All take "Caption".
    page, _ = line_page([("Caption", box(25, 4, 53, 37))], [])
    args = page_inputs(page)
    args["widgets"] = [
        text_widget(i, box(*b))
        for i, b in enumerate(
            [(58, 36, 77, 46), (14, 63, 31, 78), (72, 62, 98, 72), (100, 62, 114, 77)]
        )
    ]
    prepared = classifier.prepare(**args)
    assert prepared.page is not None
    chosen = {
        p: (next(k for k, o in enumerate(options) if o.text == "Caption"), 1.0)
        for p, options in prepared.page.options.items()
    }
    assignment = classifier.assemble(prepared, chosen)
    members = [m for i in assignment.selected for m in assignment.candidates[i].members]
    assert sorted(members) == [0, 1, 2, 3]


def two_key_line() -> tuple[Page, Cluster]:
    return line_page(
        [
            ("Name", box(10, 10, 30, 20)),
            ("____", box(32, 10, 70, 20)),
            ("Date", box(72, 10, 90, 20)),
            ("____", box(92, 10, 130, 20)),
        ],
        [box(33, 10, 69, 20), box(93, 10, 129, 20)],
    )


def page_inputs(page: Page) -> dict:
    """The arguments of ``classify`` for a page of line_page, without the trees."""
    assert page.parsed_page is not None and page.predictions.layout is not None
    return {
        "widgets": list(page.parsed_page.widgets),
        "clusters": page.predictions.layout.clusters,
        "table_cells": {},
        "page_size": (200.0, HEIGHT),
        "rules": [],
        "words": [
            (c.text, c.rect.to_bounding_box().as_tuple(), False)
            for c in page.parsed_page.word_cells
        ],
        "lines": [
            c.rect.to_bounding_box().as_tuple() for c in page.parsed_page.textline_cells
        ],
    }


def chosen_keys(assignment) -> list[tuple[tuple[int, ...], str]]:
    return sorted(
        (
            assignment.candidates[i].members,
            assignment.key_texts[assignment.candidates[i].key].text,
        )
        for i in assignment.selected
    )


def assert_keyed_geometrically(args: dict, caplog, reason: str) -> None:
    """classify gives exactly the geometric keying, and logs why."""
    with caplog.at_level(logging.WARNING):
        assignment = classify(**args, model=nearest_before())
    geometric = assign(
        args["widgets"],
        args["clusters"],
        args["table_cells"],
        args["page_size"][1],
        args["rules"],
    )
    assert assignment.solver_status == geometric.solver_status != STATUS
    assert chosen_keys(assignment) == chosen_keys(geometric)
    assert reason in caplog.text and "keyed geometrically" in caplog.text


def test_a_small_page_is_classified() -> None:
    page, _ = two_key_line()
    assignment = classify(**page_inputs(page), model=nearest_before())
    assert assignment.solver_status == STATUS


# Hostile pages, one per page limit: each passes every other limit.


def test_a_page_with_too_many_text_cells_is_keyed_geometrically(caplog) -> None:
    args = page_inputs(two_key_line()[0])
    cells = len(args["words"]) + len(args["lines"])
    args["lines"] += [
        (0.0, 30.0 + i * 0.01, 1.0, 30.005 + i * 0.01)
        for i in range(classifier.MAX_TEXT_CELLS + 1 - cells)
    ]
    assert_keyed_geometrically(args, caplog, "page limits")


def test_a_page_with_too_many_widget_word_pairs_is_keyed_geometrically(
    caplog,
) -> None:
    args = page_inputs(two_key_line()[0])
    args["words"] += [
        (
            "x",
            (
                float(i % 190),
                60.0 + i // 190 * 0.5,
                i % 190 + 0.4,
                60.3 + i // 190 * 0.5,
            ),
            False,
        )
        for i in range(
            classifier.MAX_TEXT_CELLS - len(args["lines"]) - len(args["words"])
        )
    ]
    widgets = classifier.MAX_VALUE_WORD_PAIRS // len(args["words"]) + 1
    args["widgets"] += [
        text_widget(
            i, box(i % 40 * 5, 30 + i // 40 * 2, i % 40 * 5 + 4, 31 + i // 40 * 2)
        )
        for i in range(len(args["widgets"]), widgets)
    ]
    assert len(args["words"]) + len(args["lines"]) <= classifier.MAX_TEXT_CELLS
    assert_keyed_geometrically(args, caplog, "page limits")


def test_a_page_with_too_many_candidate_rows_is_keyed_geometrically(
    monkeypatch, caplog
) -> None:
    # The two-key line has more than 2 candidate rows.
    monkeypatch.setattr(classifier, "MAX_ROWS", 2)
    assert_keyed_geometrically(
        page_inputs(two_key_line()[0]), caplog, "candidate keys exceed"
    )


def dense_column(per_line: int) -> list[tuple[str, tuple[float, ...], bool]]:
    """Three lines of overlapping words split by fill runs: every word of a line
    stacks on every word of the next one."""
    words = []
    for row in range(3):
        y = row * 12.0
        for i in range(per_line):
            x = 10 + i * 0.01
            words.append(("Label", (x, y, x + 20, y + 10), False))
            words.append(("____", (x + 0.004, y, x + 0.008, y + 10), False))
    return words


def test_a_page_with_too_many_stacks_is_keyed_geometrically() -> None:
    # 30 words per line give 27,000 stacks of three lines: the count stops
    # before they are all built.
    words = dense_column(30)
    lines = [(10.0, row * 12.0, 31.0, row * 12.0 + 10) for row in range(3)]
    widgets = [text_widget(0, box(10, 50, 30, 60))]
    prepared = classifier.prepare(widgets, [], {}, (200.0, HEIGHT), [], words, lines)
    assert (
        prepared.too_large == "the text candidates exceed the classifier's page limits"
    )


def test_a_page_with_too_many_value_piece_pairs_is_keyed_geometrically() -> None:
    # Under the stack limit, but every value looks at every stack.
    words = dense_column(20)
    lines = [(10.0, row * 12.0, 31.0, row * 12.0 + 10) for row in range(3)]
    widgets = [
        text_widget(
            i, box(40 + i % 50 * 3, 40 + i // 50, 41 + i % 50 * 3, 41 + i // 50)
        )
        for i in range(1000)
    ]
    assert len(widgets) * len(words) <= classifier.MAX_VALUE_WORD_PAIRS
    prepared = classifier.prepare(widgets, [], {}, (200.0, HEIGHT), [], words, lines)
    assert (
        prepared.too_large == "the text candidates exceed the classifier's page limits"
    )


def reference_predict(model: TreeEnsemble, x: np.ndarray) -> np.ndarray:
    """One row and one tree at a time, as the module docstring describes."""
    out = []
    for row in x.astype(np.float32).astype(np.float64):
        raw = model.baseline
        for t in range(model.leaf.shape[0]):
            n = 0
            while not model.leaf[t, n]:
                v = row[model.feature[t, n]]
                left = (
                    model.missing_left[t, n]
                    if np.isnan(v)
                    else v <= model.threshold[t, n]
                )
                n = model.left[t, n] if left else model.right[t, n]
            raw += model.value[t, n]
        out.append(1.0 / (1.0 + np.exp(-raw)))
    return np.array(out)


def random_trees(
    rng: np.random.Generator, trees: int, nodes: int, features: int
) -> TreeEnsemble:
    """Random valid trees: node n splits into 2n+1 and 2n+2 while they exist."""
    shape = (trees, nodes)
    left = np.broadcast_to(2 * np.arange(nodes) + 1, shape).copy()
    leaf = left + 1 >= nodes
    leaf |= rng.random(shape) < 0.2
    leaf[:, 0] = False
    left[leaf] = 0
    return TreeEnsemble(
        names=tuple(f"f{i}" for i in range(features)),
        baseline=0.3,
        feature=np.where(leaf, 0, rng.integers(0, features, shape)),
        threshold=rng.normal(size=shape),
        left=left,
        right=np.where(leaf, 0, left + 1),
        missing_left=rng.random(shape) < 0.5,
        leaf=leaf,
        value=rng.normal(size=shape),
    )


def test_predict_follows_the_trees_in_chunks() -> None:
    rng = np.random.default_rng(0)
    model = random_trees(rng, trees=7, nodes=31, features=4)
    x = rng.normal(size=(trees.CHUNK_ROWS + 50, 4))
    x[rng.random(x.shape) < 0.3] = np.nan
    np.testing.assert_allclose(model.predict(x), reference_predict(model, x))
    assert model.predict(np.zeros((0, 4))).shape == (0,)


def broken(name: str) -> dict:
    """Arguments of nearest_before() with one defect."""
    good = nearest_before()
    args = {
        k: getattr(good, k)
        for k in (
            "names",
            "baseline",
            "feature",
            "threshold",
            "left",
            "right",
            "missing_left",
            "leaf",
            "value",
        )
    }
    args = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in args.items()}
    if name == "shape":
        args["value"] = args["value"][:, :-1]
    elif name == "feature":
        args["feature"][0, 0] = len(FEATURE_NAMES)
    elif name == "child_out_of_range":
        args["right"][0, 0] = 99
    elif name == "child_before_parent":
        args["left"][0, 1] = 0  # A cycle back to the root.
    elif name == "names":
        args["names"] = ("a", "a")
    return args


@pytest.mark.parametrize(
    "defect", ["shape", "feature", "child_out_of_range", "child_before_parent", "names"]
)
def test_invalid_trees_are_rejected(defect: str) -> None:
    with pytest.raises(ValueError):
        TreeEnsemble(**broken(defect))


def test_the_stage_rejects_a_model_with_other_features(tmp_path: Path) -> None:
    good = nearest_before()
    other = TreeEnsemble(**{**broken("none"), "names": tuple(reversed(good.names))})
    path = tmp_path / "trees.npz"
    other.save(path)
    with pytest.raises(ValueError, match="other features"):
        PdfFormFieldModel(enabled=True, keying="classifier", classifier_path=path)


def test_a_classifier_path_without_classifier_keying_warns(
    tmp_path: Path, caplog
) -> None:
    path = tmp_path / "trees.npz"
    nearest_before().save(path)
    with caplog.at_level(logging.WARNING):
        stage = PdfFormFieldModel(
            enabled=True, keying="geometric", classifier_path=path
        )
    assert stage._trees is None
    assert "is ignored" in caplog.text


def test_a_classifier_failure_on_a_page_falls_back_to_geometric(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("broken page")

    monkeypatch.setattr(form_field_model, "classify", fail)
    page, _ = two_key_line()
    with caplog.at_level(logging.WARNING):
        run_stage(page, tmp_path)
    assert "keyed geometrically" in caplog.text
    # The geometric keying keyed the values: they did not fall to the keyless plan.
    assert any(keys(page))


def test_the_published_model_is_read_from_artifacts_path(tmp_path: Path) -> None:
    folder = tmp_path / FORM_FIELD_CLASSIFIER_FOLDER
    folder.mkdir()
    nearest_before().save(folder / FORM_FIELD_CLASSIFIER_FILE)
    stage = PdfFormFieldModel(
        enabled=True, keying="classifier", artifacts_path=tmp_path
    )
    assert stage._trees is not None


def test_a_missing_model_under_artifacts_path_names_the_download(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        FileNotFoundError, match="models download form_field_classifier"
    ):
        PdfFormFieldModel(enabled=True, keying="classifier", artifacts_path=tmp_path)


def test_the_geometric_keying_needs_no_model(tmp_path: Path) -> None:
    # The empty artifacts_path has no classifier model: opting out must not need it.
    stage = PdfFormFieldModel(enabled=True, keying="geometric", artifacts_path=tmp_path)
    assert stage._trees is None


def test_overlapping_text_lines_hold_each_word_once() -> None:
    # A line printed three times at one place: the classifier's work grows with
    # the words of each line, so a word must not count in every copy.
    words = [
        ("Name", (10.0, 10.0, 30.0, 20.0), False),
        ("Date", (40.0, 10.0, 60.0, 20.0), False),
    ] * 3
    text = page_text(words, [(10.0, 10.0, 60.0, 20.0)] * 3)
    assert text.lines == [[0, 1, 2, 3, 4, 5]]


def test_the_published_model_keys_a_real_form(monkeypatch, caplog) -> None:
    # Downloads the published trees (pinned revision) from Hugging Face. Both
    # keyings give these keys, so the test also checks the classifier ran.
    statuses = []
    original = form_field_model.classify

    def recorded(*args, **kwargs):
        assignment = original(*args, **kwargs)
        statuses.append(assignment.solver_status)
        return assignment

    monkeypatch.setattr(form_field_model, "classify", recorded)
    caplog.set_level(logging.WARNING)
    options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=False,
        extract_form_fields=True,
        form_field_keying="classifier",
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    document = converter.convert(
        Path("tests/data/pdf/sources/acroform_sample.pdf")
    ).document
    keys = [
        item.text
        for item, _ in document.iterate_items()
        if item.label == DocItemLabel.FIELD_KEY
    ]
    assert keys == [
        "Full name:",
        "I agree to the terms",
        "Subscribe to newsletter",
        "Monthly mail digest",
    ]
    assert statuses == [STATUS]
    assert "keyed geometrically" not in caplog.text
