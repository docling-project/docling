# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
from decimal import Decimal

PAYMENT_WORDS = (
    r"付款|支付|转账|收款|汇款|打款|转了|转给(?:你|我|他|对方)?|出资|投资款|"
    r"借款|还款|本金|金额"
)
PAYMENT = re.compile(PAYMENT_WORDS)
ARABIC = r"\d+(?:,\d{3})*(?:\.\d+)?"
ARABIC_AMOUNT = re.compile(rf"({ARABIC})([万亿])?")
CHINESE = "零〇一二两兩三四五六七八九十百千万亿萬億壹贰貳叁參肆伍陆陸柒捌玖拾佰仟"
AMOUNT = rf"(?:{ARABIC}[万萬亿億]?|[{CHINESE}]{{1,24}})"
CURRENCY = r"(?:元|圆|圓|块钱)(?:整|正)?"
MONEY = re.compile(
    rf"(?:人民币|¥)(?P<prefixed>{AMOUNT})(?:{CURRENCY})?"
    rf"|(?<![\d,.{CHINESE}+\-负])(?P<suffixed>{AMOUNT}){CURRENCY}"
)
CONTEXTUAL_MONEY = re.compile(
    rf"(?:{PAYMENT_WORDS})(?:金额)?(?:约为|为|是|合计|共计)?[:=]?"
    rf"({AMOUNT})(?=$|[,.](?!\d)|[;!?。]|给(?:他|你|我|对方)|到账)"
)
BARE_AMOUNT = re.compile(AMOUNT)
STANDARD_DIGITS = "零一二三四五六七八九"
NONZERO = STANDARD_DIGITS[1:]
STANDARD_FORM = str.maketrans(
    "〇两兩壹贰貳叁參肆伍陆陸柒捌玖拾佰仟萬億",
    "零二二一二二三三四五六六七八九十百千万亿",
)
SECTION = re.compile(
    rf"(?:零?(?P<thousands>[{NONZERO}])千)?"
    rf"(?:零?(?P<hundreds>[{NONZERO}])百)?"
    rf"(?:零?(?P<tens>[{NONZERO}]?)十)?"
    rf"(?:(?P<zero>零)?(?P<ones>[{NONZERO}]))?"
)


def _section_value(text: str) -> int | None:
    if text == "零":
        return 0
    match = SECTION.fullmatch(text)
    if match is None:
        return None
    thousands, hundreds, tens, zero, ones = match.groups()
    if ones and (thousands or hundreds) and tens is None and zero is None:
        return None  # A final lone digit after hundreds or thousands is ambiguous.
    tens_value = STANDARD_DIGITS.index(tens or "一") if tens is not None else 0
    return (
        1_000 * STANDARD_DIGITS.index(thousands or "零")
        + 100 * STANDARD_DIGITS.index(hundreds or "零")
        + 10 * tens_value
        + STANDARD_DIGITS.index(ones or "零")
    )


def _amount_value(text: str) -> Decimal | None:
    text = text.translate(STANDARD_FORM)
    arabic = ARABIC_AMOUNT.fullmatch(text)
    if arabic is not None:
        number, unit = arabic.groups()
        exponent = {"万": "e4", "亿": "e8"}.get(unit, "")
        return Decimal(number.replace(",", "") + exponent)
    total = 0
    for unit, scale in (("亿", 100_000_000), ("万", 10_000)):
        section, separator, remainder = text.partition(unit)
        if separator:
            value = _section_value(section)
            # 五万五 is ambiguous because the last digit has no place marker.
            if not value or (len(remainder) == 1 and remainder in NONZERO):
                return None
            total += value * scale
            text = remainder
    rest = _section_value(text)
    return None if rest is None else Decimal(total + rest)


def evidence_amounts(text: str) -> tuple[frozenset[Decimal], bool]:
    text = text.strip(",;。.!?")
    tokens = [match["prefixed"] or match["suffixed"] for match in MONEY.finditer(text)]
    tokens.extend(CONTEXTUAL_MONEY.findall(text))
    bare = BARE_AMOUNT.fullmatch(text)
    if bare is not None:
        tokens.append(text)
    amounts = frozenset(
        value for token in tokens if (value := _amount_value(token)) is not None
    )
    standalone = bool(amounts) and (
        bare is not None or MONEY.fullmatch(text) is not None
    )
    return amounts, standalone
