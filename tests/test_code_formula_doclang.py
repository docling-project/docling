"""Granite Docling v2 replies to a formula crop with a DocLang document."""

import pytest

from docling.datamodel.pipeline_options import CodeFormulaVlmOptions
from docling.datamodel.pipeline_options_vlm_model import ResponseFormat
from docling.models.stages.code_formula.code_formula_vlm_model import (
    CodeFormulaVlmModel,
)

LOCATIONS = (
    '<location value="0"/>' * 2 + '<location value="511"/><location value="506"/>'
)


def test_granite_docling_v2_preset_is_registered():
    options = CodeFormulaVlmOptions.from_preset("granite_docling_v2_500m")
    assert options.model_spec.default_repo_id == "ibm-granite/granite-docling-v2-500m"
    assert options.model_spec.response_format == ResponseFormat.DOCLANG


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            f"<doclang><formula>{LOCATIONS}\\frac{{a}}{{b}}\\tag{{1}}</formula></doclang>",
            "\\frac{a}{b}\\tag{1}",
        ),
        (f"<doclang><formula>{LOCATIONS}a&lt;b</formula></doclang>", "a<b"),
        (
            f"<doclang><formula>{LOCATIONS}<![CDATA[x&y\\\\z]]></formula></doclang>",
            "x&y\\\\z",
        ),
        # cut off by max_new_tokens or a stop string
        (f"<doclang><formula>{LOCATIONS}x+y", "x+y"),
    ],
)
def test_formula_content(reply, expected):
    assert CodeFormulaVlmModel._parse_doclang(reply, "formula") == expected


@pytest.mark.parametrize(
    ("reply", "label"),
    [
        ("<doclang><text>[Figure 2 around here.]</text></doclang>", "formula"),
        ("<doclang><table><fcel/>add(3, 5)<nl/></table></doclang>", "code"),
        (f"<doclang><formula>{LOCATIONS}</formula></doclang>", "formula"),
    ],
)
def test_no_element_of_the_expected_kind_keeps_the_text(reply, label):
    assert CodeFormulaVlmModel._parse_doclang(reply, label) is None
