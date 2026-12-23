# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Plain text for the units of the siunitx package."""

import re

# Quantity macros and how many braced arguments they take.
SIUNITX_MACROS = {
    "si": 1,
    "unit": 1,
    "SI": 2,
    "qty": 2,
    "SIlist": 2,
    "qtylist": 2,
    "SIrange": 3,
    "qtyrange": 3,
}

_PREFIXES = {
    "femto": "f",
    "pico": "p",
    "nano": "n",
    "micro": "µ",
    "milli": "m",
    "centi": "c",
    "deci": "d",
    "deca": "da",
    "hecto": "h",
    "kilo": "k",
    "mega": "M",
    "giga": "G",
    "tera": "T",
    "peta": "P",
}

_UNITS = {
    "ampere": "A",
    "angstrom": "Å",
    "arcminute": "\N{PRIME}",
    "arcsecond": "\N{DOUBLE PRIME}",
    "becquerel": "Bq",
    "bit": "bit",
    "byte": "B",
    "candela": "cd",
    "celsius": "°C",
    "coulomb": "C",
    "dalton": "Da",
    "day": "d",
    "decibel": "dB",
    "degree": "°",
    "degreeCelsius": "°C",
    "electronvolt": "eV",
    "farad": "F",
    "gram": "g",
    "gray": "Gy",
    "hectare": "ha",
    "henry": "H",
    "hertz": "Hz",
    "hour": "h",
    "joule": "J",
    "kelvin": "K",
    "kilogram": "kg",
    "liter": "L",
    "litre": "L",
    "lumen": "lm",
    "lux": "lx",
    "meter": "m",
    "metre": "m",
    "minute": "min",
    "mole": "mol",
    "newton": "N",
    "ohm": "Ω",
    "pascal": "Pa",
    "percent": "%",
    "radian": "rad",
    "second": "s",
    "siemens": "S",
    "sievert": "Sv",
    "steradian": "sr",
    "tesla": "T",
    "tonne": "t",
    "volt": "V",
    "watt": "W",
    "weber": "Wb",
}

_POWERS_BEFORE_UNIT = {"square": "^2", "cubic": "^3"}
_POWERS_AFTER_UNIT = {"squared": "^2", "cubed": "^3"}

# These only change the look of a literal unit, as in \mathrm{kg}.
_FORMATTING = frozenset(("text", "textrm", "mathrm", "rm"))

# A macro such as \metre, a slash, a power such as ^2, or literal text such as "kg".
_UNIT_TOKEN = re.compile(r"\\[A-Za-z]+|/|\^?[^\\\s~,{}^/]+")


def unit_to_text(source: str) -> str:
    r"""Return the text of a siunitx unit.

    ``\kilo\metre\per\second\squared`` gives ``km/s^2``. A unit that is not in
    the tables, such as one from ``\DeclareSIUnit``, is kept by its macro name.
    """
    text = ""
    next_separator = ""
    next_power = ""
    for token in _UNIT_TOKEN.findall(source.replace("^{", "^")):
        name = token.removeprefix("\\")
        is_macro = name != token
        if is_macro and name in _FORMATTING:
            continue
        elif token.startswith("^"):
            text += token
        elif token in ("/", r"\per"):
            next_separator = "/"
        elif token == r"\tothe":
            text += "^"
            next_separator = ""
        elif is_macro and name in _POWERS_BEFORE_UNIT:
            next_power = _POWERS_BEFORE_UNIT[name]
        elif is_macro and name in _POWERS_AFTER_UNIT:
            text += _POWERS_AFTER_UNIT[name]
        elif is_macro and name in _PREFIXES:
            text += next_separator + _PREFIXES[name]
            next_separator = ""
        else:
            symbol = _UNITS.get(name, name) if is_macro else name
            text += next_separator + symbol + next_power
            next_separator = " "
            next_power = ""
    return text
