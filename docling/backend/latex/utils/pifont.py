# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Unicode characters for the ``\\ding`` symbols of the pifont package."""

# The codes are those of the Zapf Dingbats font. Most of them follow the order of
# Unicode blocks. The others are symbols that Unicode already had in other blocks.
DINGBATS: dict[str, str] = {
    str(code): chr(first_char + code - first_code)
    for first_code, last_code, first_char in (
        (33, 126, 0x2701),
        (161, 167, 0x2761),
        (172, 181, 0x2460),
        (182, 239, 0x2776),
        (241, 254, 0x27B1),
    )
    for code in range(first_code, last_code + 1)
} | {
    "37": "\N{BLACK TELEPHONE}",
    "42": "\N{BLACK RIGHT POINTING INDEX}",
    "43": "\N{WHITE RIGHT POINTING INDEX}",
    "72": "\N{BLACK STAR}",
    "108": "\N{BLACK CIRCLE}",
    "110": "\N{BLACK SQUARE}",
    "115": "\N{BLACK UP-POINTING TRIANGLE}",
    "116": "\N{BLACK DOWN-POINTING TRIANGLE}",
    "117": "\N{BLACK DIAMOND}",
    "119": "\N{RIGHT HALF BLACK CIRCLE}",
    "168": "\N{BLACK CLUB SUIT}",
    "169": "\N{BLACK DIAMOND SUIT}",
    "170": "\N{BLACK HEART SUIT}",
    "171": "\N{BLACK SPADE SUIT}",
    "213": "\N{RIGHTWARDS ARROW}",
    "214": "\N{LEFT RIGHT ARROW}",
    "215": "\N{UP DOWN ARROW}",
}
