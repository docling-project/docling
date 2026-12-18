# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tessdata names and orientation, shared by both Tesseract models.

`tesseract_ocr_model.py` (the tesserocr bindings) and `tesseract_ocr_cli_model.py`
drive the same engine through different front-ends, so everything that is about
Tesseract itself rather than about either front-end lives here.
"""

from collections.abc import Iterable, Sequence

import langcodes
from docling_core.types.doc import (
    BoundingBox,
    OcrOrientationDecision,
    OcrOrientationOutcome,
    OcrOrientationScore,
    Orientation,
)

from docling.utils.ocr_language import (
    OcrLanguage,
    OcrLanguageResolver,
    OcrLanguageSupport,
)
from docling.utils.orientation import CLIPPED_ORIENTATIONS

# Tessdata files that are not recognizers: `osd` is the orientation-and-script
# detector, `equ` the equation model. Neither is a language anyone can ask for.
_TESSERACT_NON_LANGUAGE_TRAINEDDATA = frozenset({"osd", "equ"})


# Canonical tag -> tessdata file, where Tesseract deviates from ISO 639-2/T
# Everything else is handled by `.to_alpha3(variant="T")`.
_TESSERACT_CANONICAL_TO_CODE_DEVIATIONS: dict[str, str] = {
    "zh-Hans": "chi_sim",
    "zh-Hant": "chi_tra",
    "sr-Cyrl": "srp",
    "sr-Latn": "srp_latn",
    "az-Cyrl": "aze_cyrl",
    "az-Latn": "aze",
    "uz-Cyrl": "uzb_cyrl",
    "uz-Latn": "uzb",
    "ku-Latn": "kmr",
    "nb-Latn": "nor",
    "nn-Latn": "nor",
    "no-Latn": "nor",
    # Fraktur has its own traineddata; `to_alpha3()` would flatten it to `deu`.
    "de-Latf": "deu_latf",
}

_TESSERACT_CODE_TO_CANONICAL_DEVIATIONS: dict[str, str] = {
    name: tag for tag, name in _TESSERACT_CANONICAL_TO_CODE_DEVIATIONS.items()
}


# Prefix of the tessdata script-family files, e.g. `script/Cyrillic`. The bare
# script name is deliberately *not* accepted as a language: `Lao` is a tessdata
# script file and also a valid BCP-47 primary subtag.
_TESSERACT_SCRIPT_FILE_PREFIX = "script/"


def tesseract_vocabulary(codes: Sequence[str]) -> list[str]:
    r"""The traineddata names an install reports, normalized.

    Tesseract spells script packs with the OS path separator, so on Windows it
    reports `script\Latin`. Both front-ends see it: `tesseract --list-langs`
    prints `GetAvailableLanguagesAsVector()` and `tesserocr.get_languages()`
    calls the same API. The forward-slash form is what `tesseract -l` expects on
    every platform, and the only one `_sanitize_lang` accepts.
    """
    return [str(code).replace("\\", "/") for code in codes]


def osd_script_to_tesseract_code(script: str) -> str:
    """The tessdata file an OSD-detected script selects: `Katakana` -> `script/Japanese`.

    OSD reports a script, never a language, out of the fixed set its traineddata
    was built on, and every one of those names has a `script/` file once the few
    that are not spelled like their file are folded onto it.
    """
    if script == "Katakana" or script == "Hiragana":
        script = "Japanese"
    elif script == "Han":
        script = "HanS"
    elif script == "Korean":
        script = "Hangul"
    return f"{_TESSERACT_SCRIPT_FILE_PREFIX}{script}"


def language_to_tesseract_code(language: OcrLanguage) -> str:
    """Map an OcrLanguage object to a tesseract code"""
    if language.native is not None:
        return language.native
    if language.bcp47() in _TESSERACT_CANONICAL_TO_CODE_DEVIATIONS:
        return _TESSERACT_CANONICAL_TO_CODE_DEVIATIONS[language.bcp47()]
    # Tesseract's vocabulary *is* ISO 639-2/T: deu, fra, ell, ces, kat.
    assert language.bcp47_language is not None
    return langcodes.Language.get(language.bcp47_language).to_alpha3(variant="T")


def installed_tesseract_languages(codes: Sequence[str]) -> OcrLanguageSupport:
    """What this install can serve, split into canonical tags and native codes."""
    tags: set[str] = set()
    native: set[str] = set()
    for code in codes:
        if code in _TESSERACT_NON_LANGUAGE_TRAINEDDATA:
            continue
        # First resolve against the deviational codes
        tag = _TESSERACT_CODE_TO_CANONICAL_DEVIATIONS.get(code, code)

        # Try to read the code as a tag, or receive a None language
        language = OcrLanguageResolver.canonicalize_bcp47(tag, raise_exception=False)
        # A customly produced traineddata
        if language is None or language_to_tesseract_code(language) != code:
            native.add(code)
        else:
            tags.add(language.short_tag())
    return OcrLanguageSupport(bcp47=sorted(tags), native=sorted(native))


def parse_tesseract_orientation(orientation: str) -> int:
    # Tesseract orientation is [0, 90, 180, 270] clockwise, bounding rectangle angles
    # are [0, 360[ counterclockwise
    parsed = int(orientation)
    if parsed not in CLIPPED_ORIENTATIONS:
        msg = (
            f"invalid tesseract document orientation {orientation}, "
            f"expected orientation: {sorted(CLIPPED_ORIENTATIONS)}"
        )
        raise ValueError(msg)
    parsed = -parsed
    parsed %= 360
    return parsed


def reading_score(cells: Iterable[tuple[str, float]]) -> float:
    """Characters read, each weighted by its word's or line's confidence (0-1).

    Used to compare readings of one region at two orientations: text read the
    wrong way up comes out as fewer characters at lower confidence. On upright
    journal scans that OSD called turned, the turned reading scored half the
    upright one or less.

    Blank text and Tesseract's negative confidence (rows that are not words)
    count for nothing.
    """
    return sum(len(text.strip()) * max(confidence, 0.0) for text, confidence in cells)


def choose_orientation(reported: int, upright_score: float, turned_score: float) -> int:
    """The orientation to keep for a region OSD reported as turned by `reported`.

    OSD's confidence is not calibrated across text density, so instead of
    trusting it, the region is read both as it is and turned, and the reading
    that scores higher (see `reading_score`) wins. A tie keeps the region as it
    is: rotating on a coin flip would only transform it.
    """
    if reported == 0:
        return 0
    return reported if turned_score > upright_score else 0


def parse_tesseract_version(text: str) -> str | None:
    """The version number in Tesseract's version text, or None if it has none.

    Both front-ends report a first line such as ``tesseract 5.5.4``; tesserocr
    adds its libraries' versions on the lines after it.
    """
    first_line = text.splitlines()[0].split() if text.strip() else []
    if len(first_line) < 2 or not first_line[1][:1].isdigit():
        return None
    return first_line[1]


def _orientation(angle: int) -> Orientation:
    return Orientation(f"rot_{angle % 360}")


def orientation_decision(
    *,
    engine: str,
    engine_version: str | None,
    region: BoundingBox,
    reported_angle: int | None,
    reported_confidence: float | None,
    upright_score: float | None,
    turned_score: float | None,
    applied_angle: int,
) -> OcrOrientationDecision:
    """The record of the orientation chosen for one OCR region.

    Angles are counterclockwise degrees, as `parse_tesseract_orientation`
    returns them. The scores are None when the region was read once; otherwise
    `turned_score` is the reading at `reported_angle`, and the outcome follows
    from which reading `choose_orientation` kept.
    """
    if (
        upright_score is None
        or turned_score is None
        or reported_angle is None
        or reported_angle == 0
    ):
        scores: list[OcrOrientationScore] = []
        outcome = OcrOrientationOutcome.READ_ONCE
    else:
        scores = [
            OcrOrientationScore(angle=Orientation.ROT_0, score=upright_score),
            OcrOrientationScore(angle=_orientation(reported_angle), score=turned_score),
        ]
        if applied_angle != 0:
            outcome = OcrOrientationOutcome.TURNED_WON
        elif upright_score > turned_score:
            outcome = OcrOrientationOutcome.UPRIGHT_WON
        else:
            outcome = OcrOrientationOutcome.TIE
    return OcrOrientationDecision(
        engine=engine,
        engine_version=engine_version,
        region=region.model_copy(),
        reported_angle=None if reported_angle is None else _orientation(reported_angle),
        reported_confidence=reported_confidence,
        scores=scores,
        applied_angle=_orientation(applied_angle),
        outcome=outcome,
    )
