# %% [markdown]
# # Cite a web page and a PDF after hybrid chunking
# <!--
# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT
# -->
#
# When did the authors submit the paper, and which dataset appears in
# Figure 2? We can cite the submission record by URL and the figure by
# PDF page. Keep each source with its chunks before retrieval. Never infer
# a page number from a chunk's position.
#
# Run from the repository root with Docling and Transformers installed.
# The byte tokenizer runs locally without a model download.
#
# ```sh
# python docs/examples/mixed_source_citations.py
# ```
#
# The default input is a short excerpt from the public arXiv record.
# To try a full page instead, use the [Context.dev CLI](https://docs.context.dev/introduction)
# with your own API key and jq. Only the public URL goes to the service.
# The script labels the input with the fixed record URL. Verify the URL
# before passing Markdown to the script, as the jq filter does below.
#
# ```sh
# context-dev scrape https://arxiv.org/abs/2305.03393 --agent --max-credits 2 > record.json
# jq -er 'select(.data.url == "https://arxiv.org/abs/2305.03393") | .data.markdown // empty' record.json |
#   python docs/examples/mixed_source_citations.py --stdin
# ```

# %%
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import ByT5Tokenizer

from docling.chunking import DocMeta, HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, NativePdfFormatOption

RECORD = "https://arxiv.org/abs/2305.03393"
PAPER = Path("tests/data/pdf/sources/2305.03393v1.pdf")
EXCERPT = "**arXiv:2305.03393** (cs)\n\n[Submitted on 5 May 2023]"


# %% [markdown]
# Use the embedded text in the PDF. Disable peer merging to keep short
# captions separate. A chunk can still contain items from several pages.
# Keep all known pages and omit the page label if no item has provenance.


# %%
@dataclass(frozen=True)
class Passage:
    text: str
    source: str
    pages: tuple[int, ...] = ()


def citations(markdown: str) -> list[Passage]:
    converter = DocumentConverter(
        allowed_formats=[InputFormat.MD, InputFormat.PDF],
        format_options={InputFormat.PDF: NativePdfFormatOption()},
    )
    tokenizer = HuggingFaceTokenizer(tokenizer=ByT5Tokenizer(), max_tokens=512)
    chunker = HybridChunker(tokenizer=tokenizer, merge_peers=False)
    record = converter.convert_string(markdown, format=InputFormat.MD).document
    rows = [Passage(chunk.text, RECORD) for chunk in chunker.chunk(dl_doc=record)]

    paper = converter.convert(PAPER).document
    for chunk in chunker.chunk(dl_doc=paper):
        pages: set[int] = set()
        if isinstance(chunk.meta, DocMeta):
            pages.update(p.page_no for item in chunk.meta.doc_items for p in item.prov)
        rows.append(Passage(chunk.text, PAPER.name, tuple(sorted(pages))))
    return rows


# %% [markdown]
# A literal phrase lookup keeps this example deterministic. Report uncertainty
# if a phrase is missing or matches several chunks. The record should give
# 5 May 2023. The caption should name PubTabNet on page 5.


# %%
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stdin",
        action="store_true",
        help=f"Read Markdown from stdin. Verify that it comes from {RECORD} first.",
    )
    markdown = EXCERPT
    if parser.parse_args().stdin:
        data = sys.stdin.buffer.read(100_001)
        if not data.strip() or len(data) > 100_000:
            parser.error("Expected 1 to 100000 bytes of Markdown")
        try:
            markdown = data.decode("utf-8")
        except UnicodeDecodeError:
            parser.error("Expected UTF-8 Markdown")
        if "arXiv:2305.03393" not in markdown:
            parser.error("Missing arXiv record identifier 2305.03393")

    rows = citations(markdown)
    status = 0
    for source, phrase in (
        (RECORD, "Submitted on"),
        (PAPER.name, "Fig. 2. Frequency of tokens"),
    ):
        matches = [row for row in rows if row.source == source and phrase in row.text]
        if len(matches) == 1:
            row = matches[0]
            pages = ", ".join(map(str, row.pages))
            location = f", p. {pages}" if pages else ""
            print(f"{row.text!r} [{source}{location}]")
        else:
            print(f"No unique match for {phrase!r}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
