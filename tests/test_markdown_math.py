# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from docling.utils.markdown_math import (
    _MATH,
    _iter_math_matches,
    create_markdown_parser,
)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "Price $5-$10 and $x$; the answer is $5$ or $2+2$.",
            "Price $5-$10 and <math>x</math>; the answer is <math>5</math> or <math>2+2</math>.",
        ),
        (
            "about ~5 m and ~10 m, where $x$ is the length",
            "about ~5 m and ~10 m, where <math>x</math> is the length",
        ),
        (
            "| A | B |\n| --- | --- |\n| $x$ | y |",
            "| A | B |\n| --- | --- |\n| <math>x</math> | y |",
        ),
        ("> [!NOTE]\n> Value $x$.", "&gt; [!NOTE]\n&gt; Value <math>x</math>."),
        (
            "See www.example.com and $x$.",
            "See www.example.com and <math>x</math>.",
        ),
        (
            r"Cite \[9\] and \[Smith et al., 2020\]; \[x_1\].",
            'Cite [9] and [Smith et al., 2020]; <math display="block">x_1</math>.',
        ),
        (
            r"Cite \[12-14\]; \[n - 1\] and \[a-b\].",
            "Cite [12-14]; "
            '<math display="block">n - 1</math> and '
            '<math display="block">a-b</math>.',
        ),
        (
            r"Cite \[Smith-Jones et al., 2020\] and \[RFC-2119\]; \[2n-12\].",
            "Cite [Smith-Jones et al., 2020] and [RFC-2119]; "
            '<math display="block">2n-12</math>.',
        ),
        (
            "Use \\[\u03b1\u03b2\\], \\[r\u00b2\\], and \\[\nE\n\\].",
            'Use <math display="block">\u03b1\u03b2</math>, '
            '<math display="block">r\u00b2</math>, and '
            '<math display="block">E</math>.',
        ),
        (
            r"\\$x+1$ and \\$$a=1$$ and \\\(y\) and \\\[z_1\]",
            r'\<math>x+1</math> and \<math display="block">a=1</math> '
            r'and \<math>y</math> and \<math display="block">z_1</math>',
        ),
        (
            r"\$x+1$ and \\\$y+1$",
            r"$x+1$ and \$y+1$",
        ),
        (
            r"\$a$b$ and \\\$c$d$",
            r"$a<math>b</math> and \$c<math>d</math>",
        ),
        (
            r"$$a=1\\$$ and $$b=2\\\$$ and $c\\$",
            r'<math display="block">a=1\\</math> and $$b=2\$$ and <math>c\\</math>',
        ),
        (
            r"\(\) and $$$$",
            r'<math></math> and <math display="block"></math>',
        ),
    ],
)
def test_inline_math_preserves_native_text_syntax(source: str, expected: str) -> None:
    assert create_markdown_parser(inline_only=True).convert(source) == (
        f"<p>{expected}</p>\n"
    )


def test_full_markdown_still_parses_tables_with_math() -> None:
    rendered = create_markdown_parser().convert("| A | B |\n| --- | --- |\n| $x$ | y |")
    assert "<table>" in rendered
    assert "<td><math>x</math></td>" in rendered


def test_reused_parsers_do_not_leak_document_state() -> None:
    full = create_markdown_parser()
    inline = create_markdown_parser(inline_only=True)
    assert '<a href="https://example.com">name</a>' in full.convert(
        "[name][ref] and $x$\n\n[ref]: https://example.com"
    )
    assert inline.convert("# Next $y$") == "<p># Next <math>y</math></p>\n"
    assert full.convert("[name][ref] and $z$") == (
        "<p>[name][ref] and <math>z</math></p>\n"
    )


def test_concurrent_conversions_keep_references_and_math_in_their_document() -> None:
    def convert(index: int) -> str:
        parser = create_markdown_parser()
        return parser.convert(
            f"[name][ref] and $x_{index}$\n\n[ref]: https://example.com/{index}"
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        rendered = list(executor.map(convert, range(32)))
    assert rendered == [
        f'<p><a href="https://example.com/{index}">name</a> and <math>x_{index}</math></p>\n'
        for index in range(32)
    ]


@pytest.mark.parametrize(
    "source",
    [
        r"\$a$b$ and \\\$c$d$ and \\$e$ and $$a=1\\$$ and $$b=2\\\$$$",
        r"Price $5-$10, $1$2$a$, and $x$² vs $a\n$b$ and $a\\\nb$",
        r"Cite \[9\], \[Smith-Jones\], \[12-14\], and \[n-1\] and \(a\\\)b\) and \(\)",
        r"$$$x$ and $a\$b$ and $a\\$ and $a\ b$ and \(a\\\\)",
    ],
)
def test_linear_math_scanner_matches_reference_regex(source: str) -> None:
    expected = [(match.span(), match.groups()) for match in _MATH.finditer(source)]
    actual = [(match.span(), match.groups()) for match in _iter_math_matches(source)]
    assert actual == expected


@pytest.mark.parametrize(
    ("source", "expected_fragment"),
    [
        (r"\(" * 10000, "("),
        (r"\[" * 10000, "["),
        ("<code>" * 8000, "<code>"),
    ],
)
def test_unclosed_delimiters_parse_in_linear_time(
    source: str, expected_fragment: str
) -> None:
    parser = create_markdown_parser(inline_only=True)
    start = time.perf_counter()
    rendered = parser.convert(source)
    elapsed = time.perf_counter() - start
    assert expected_fragment in rendered
    assert elapsed < 2.0
