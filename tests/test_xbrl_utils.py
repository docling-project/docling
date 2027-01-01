# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from docling.utils.xbrl_utils import is_xbrl


def test_xbrl_root_with_arbitrary_namespace_prefix_is_detected() -> None:
    content = """<?xml version="1.0"?>
<instance:xbrl xmlns:instance="http://www.xbrl.org/2003/instance">
</instance:xbrl>
"""

    assert is_xbrl(content)
