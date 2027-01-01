# %% [markdown]
# Keep the source URL with every RAG chunk
#
# When a RAG collection is built from public documentation, each chunk should
# carry the URL of the page it came from, so an answer can cite it. This
# example converts one documentation page, records its URL on the document
# origin, chunks the document, and exports the chunks with that URL.
#
# What this example does
# - Fetches a fixed, vetted page from `docs.python.org` (no arbitrary URL input).
# - Converts it through the HTML `DocumentConverter` path.
# - Sets `document.origin.uri` to the page URL.
# - Chunks the document with `HierarchicalChunker`.
# - Writes the document JSON and a JSON list of chunks, each with
#   `meta.origin.uri`, and prints one chunk with its citation.
#
# Prerequisites
# - Install Docling, with network access to `docs.python.org`.
#
# How to run
# - From the repo root: `python docs/examples/source_urls_rag.py`.

# %%

import json
from pathlib import Path
from urllib.parse import urlsplit

from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from docling_core.types.doc import DoclingDocument
from pydantic import AnyUrl

from docling.document_converter import DocumentConverter

SOURCE_URL = "https://docs.python.org/3/library/json.html"
ALLOWED_HOST = "docs.python.org"
OUTPUT_DIR = Path("scratch")

# %%


def check_source_url(url: str) -> None:
    """Refuse any URL outside the vetted documentation host."""
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname != ALLOWED_HOST:
        raise ValueError(f"Only https URLs on {ALLOWED_HOST} are allowed: {url}")


def main() -> None:
    check_source_url(SOURCE_URL)

    conv_result = DocumentConverter().convert(SOURCE_URL)
    doc: DoclingDocument = conv_result.document

    # The page URL is the citation of every chunk of this document. The
    # chunkers copy the origin into each chunk's metadata.
    if doc.origin is None:
        raise RuntimeError("The converted document has no origin")
    doc.origin.uri = AnyUrl(SOURCE_URL)

    chunks = list(HierarchicalChunker().chunk(dl_doc=doc))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save_as_json(OUTPUT_DIR / "document.json")
    chunk_records = [
        {
            "text": chunk.text,
            "url": str(chunk.meta.origin.uri) if chunk.meta.origin else None,
        }
        for chunk in chunks
    ]
    (OUTPUT_DIR / "chunks.json").write_text(
        json.dumps(chunk_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cited = max(
        (chunk for chunk in chunks if chunk.meta.origin and chunk.meta.origin.uri),
        key=lambda chunk: len(chunk.text),
    )
    print(f"{len(chunks)} chunks from {SOURCE_URL}")
    print(f"citation: {cited.meta.origin.uri}")
    print(f"chunk: {cited.text[:300]}")


# %%

if __name__ == "__main__":
    main()
