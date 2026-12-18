Docling can be used with [PageCleave](https://github.com/arbazsiddiqui/pagecleave), a small model that splits a scanned stack of pages into separate documents.

A scanner often returns one long PDF for a whole pile of letters, forms and contracts. PageCleave predicts the page where each document starts, so Docling can convert every document on its own. The model is 1.3 MB, runs on a CPU, and scores an average F1 of 0.929 on document starts over 15 languages in its [published results][results].

## Installation

```bash
pip install docling pagecleave
```

PageCleave reads the PDF text layer. Pages without one need [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) and its language pack.

## Usage

Split the pile, then convert each document with its page range:

```python
from pathlib import Path

import pagecleave

from docling.document_converter import DocumentConverter

source = Path("scanned_pile.pdf")
out_dir = Path("documents")
out_dir.mkdir(exist_ok=True)

converter = DocumentConverter()
for part in pagecleave.split(source, lang="eng"):
    first, last = part.first_page, part.last_page
    result = converter.convert(source, page_range=(first, last))
    markdown = result.document.export_to_markdown()
    (out_dir / f"{source.stem}_p{first}-{last}.md").write_text(markdown)
    print(f"pages {first}-{last}: start probability {part.start_probability:.2f}")
```

Set `lang` to the Tesseract language of the scans, for example `deu` or `jpn`.

The same flow works from the command line. PageCleave writes one PDF per document, and Docling converts the folder:

```bash
pagecleave split scanned_pile.pdf --out documents/ --lang eng
docling documents/ --output markdown/
```

- 💻 [GitHub][github]
- 🤗 [Hugging Face][hf]
- 📦 [PyPI][pypi]

[results]: https://github.com/arbazsiddiqui/pagecleave#results
[github]: https://github.com/arbazsiddiqui/pagecleave
[hf]: https://huggingface.co/arbazsiddiqui/pagecleave
[pypi]: https://pypi.org/project/pagecleave/
