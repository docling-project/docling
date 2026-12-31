# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Regression tests for dependencies used by the release tooling."""

import pytest
import semver
from semantic_release.history import get_new_version


def test_semver_rejects_oversized_version_strings():
    with pytest.raises(ValueError, match="maximum length"):
        semver.VersionInfo.parse("1.0.0+" + "a" * 256)


@pytest.mark.parametrize(
    ("current_version", "release_version", "level_bump", "prerelease", "expected"),
    [
        ("1.2.3", "1.2.3", "patch", False, "1.2.4"),
        ("1.2.3", "1.2.3", "minor", False, "1.3.0"),
        ("1.2.3", "1.2.3", "major", False, "2.0.0"),
        ("1.2.4-rc.1", "1.2.3", "patch", True, "1.2.4-rc.2"),
    ],
)
def test_semantic_release_version_bumps_are_compatible(
    current_version: str,
    release_version: str,
    level_bump: str,
    prerelease: bool,
    expected: str,
):
    assert (
        get_new_version(
            current_version,
            release_version,
            level_bump,
            prerelease=prerelease,
        )
        == expected
    )
