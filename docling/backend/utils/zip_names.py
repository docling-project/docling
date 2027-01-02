# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Member names of ZIP archives that store UTF-8 names without the UTF-8 flag."""

from io import BytesIO
from pathlib import Path
from typing import Final
from zipfile import ZipFile

# General purpose bit 11 of a ZIP entry: its name is encoded as UTF-8.
_ZIP_UTF8_NAME_FLAG: Final[int] = 0x800


def open_zip(source: Path | BytesIO) -> ZipFile:
    """Open a ZIP archive for reading, with its member names decoded as UTF-8.

    Tools such as Info-ZIP ``zip`` and the macOS Archive Utility store UTF-8
    file names without the ZIP flag that marks a name as UTF-8, so ``zipfile``
    decodes the name as CP437. Those names are decoded again as UTF-8. A name
    that is not valid UTF-8 keeps its CP437 decoding.

    Only ``filename`` changes: ``zipfile`` compares ``orig_filename`` with the
    local file header when a member is opened. A name that ``zipfile`` has
    already changed is kept, such as one that Python 3.12+ takes from an
    Info-ZIP Unicode Path extra field.
    """
    archive = ZipFile(source)
    for info in archive.infolist():
        if info.flag_bits & _ZIP_UTF8_NAME_FLAG or info.filename != info.orig_filename:
            continue
        try:
            info.filename = info.filename.encode("cp437").decode("utf-8")
        except UnicodeDecodeError:
            continue
    archive.NameToInfo = {info.filename: info for info in archive.infolist()}
    return archive
