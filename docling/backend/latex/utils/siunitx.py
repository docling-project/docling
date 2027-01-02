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

SIUNITX_LIST_MACROS = frozenset(("SIlist", "qtylist"))

_PREFIXES = {
    "atto": "a",
    "femto": "f",
    "pico": "p",
    "nano": "n",
    "micro": "µ",
    "milli": "m",
    "centi": "c",
    "deci": "d",
    "deca": "da",
    "deka": "da",
    "hecto": "h",
    "kilo": "k",
    "mega": "M",
    "giga": "G",
    "tera": "T",
    "peta": "P",
    "exa": "E",
    "kibi": "Ki",
    "mebi": "Mi",
    "gibi": "Gi",
    "tebi": "Ti",
}

_UNITS = {
    "ampere": "A",
    "angstrom": "Å",
    "arcminute": "\N{PRIME}",
    "arcsecond": "\N{DOUBLE PRIME}",
    "astronomicalunit": "au",
    "atomicmassunit": "u",
    "barn": "b",
    "becquerel": "Bq",
    "bel": "B",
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
    "katal": "kat",
    "kelvin": "K",
    "kilogram": "kg",
    "knot": "kn",
    "liter": "L",
    "litre": "L",
    "lumen": "lm",
    "lux": "lx",
    "meter": "m",
    "metre": "m",
    "minute": "min",
    "mole": "mol",
    "nauticalmile": "M",
    "neper": "Np",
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
    # Short names, where the symbol is not the name itself.
    "degC": "°C",
    "uA": "µA",
    "uF": "µF",
    "ug": "µg",
    "uJ": "µJ",
    "ul": "µL",
    "uL": "µL",
    "um": "µm",
    "umol": "µmol",
    "us": "µs",
    "uV": "µV",
    "uW": "µW",
}

_POWERS_BEFORE_UNIT = {"square": "^2", "cubic": "^3"}
_POWERS_AFTER_UNIT = {"squared": "^2", "cubed": "^3"}

# These only change the look of a literal unit, as in \mathrm{kg}.
_FORMATTING = frozenset(("text", "textrm", "mathrm", "rm"))

# Keep the exponent of \raiseto with its macro so it applies to the next unit.
_UNIT_TOKEN = re.compile(
    r"\\raiseto\s*\{\s*(?P<power>[+-]?\d+(?:\.\d+)?)\s*\}"
    r"|\\[A-Za-z]+|/|\^?[^\\\s~,{}^/]+"
)

# \DeclareSIUnit\molar{M} or \DeclareSIUnit[options]{\molar}{M}, where the
# definition can have one level of nested braces.
_UNIT_DECLARATION = re.compile(
    r"\\DeclareSIUnit(?:\s*\[[^\[\]]*\])?\s*(?:\{\s*)?\\([A-Za-z]+)\s*(?:\}\s*)?"
    r"\{((?:[^{}]|\{[^{}]*\})*)\}"
)


def declared_units(source: str) -> dict[str, str]:
    r"""Return the definitions of the units a document adds with ``\DeclareSIUnit``."""
    return dict(_UNIT_DECLARATION.findall(source))


def _replace_declared_units(source: str, units: dict[str, str]) -> str:
    def definition(match: re.Match[str]) -> str:
        if match.group(1) not in units:
            return match.group()
        # The braces keep "\milli\molar" from becoming "\milliM".
        return "{" + units[match.group(1)] + "}"

    return re.sub(r"\\([A-Za-z]+)", definition, source)


def unit_to_text(source: str, units: dict[str, str]) -> str:
    r"""Return the text of a siunitx unit.

    ``\kilo\metre\per\second\squared`` gives ``km/s^2``. ``units`` are the
    definitions from ``declared_units``. A unit that is in neither these nor the
    tables is kept by its macro name.
    """
    # Twice, because a declared unit can use another declared unit.
    source = _replace_declared_units(source, units)
    source = _replace_declared_units(source, units)
    text = ""
    next_separator = ""
    next_power = ""
    for match in _UNIT_TOKEN.finditer(source.replace("^{", "^").replace("_{", "_")):
        if (power := match.group("power")) is not None:
            next_power = "^" + power
            continue
        token = match.group()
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
