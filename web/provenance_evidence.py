# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from web.provenance_amounts import PAYMENT, evidence_amounts

Basis = Literal["text", "date", "quarter", "amount", "refund_terms"]
Date = tuple[int, int, int]
Quarter = tuple[int, int]

SENTENCE_BREAK = re.compile(r"[。!?\n]+|\.(?=\s|$)")
LIMIT_CONTINUATION = re.compile(
    r"[。!?]\s*(?=(?:但|且|仅限|限于|前提是|须在|还须|还需|另需|扣除))"
)
NON_LETTERS = re.compile(r"[\W\d_]+")
DATE_PATTERN = r"(\d{4})(?:年|[-/.])(\d{1,2})(?:月|[-/.])(\d{1,2})(?:[日号])?"
DATE = re.compile(rf"(?<!\d){DATE_PATTERN}(?!\d)")
DATE_FIELD = re.compile(
    rf"(报告日期|提交日期|付款日期|签订日期|拍摄日期|拍摄时间|时间|时回):"
    rf"(?:{DATE_PATTERN}|(\d{{4}})(\d{{2}})(\d{{2}}))"
    rf"((?:星期|周)[一二三四五六日天]?)?"
)
DATE_CONTEXT = {
    "报告日期": re.compile(r"报告"),
    "提交日期": re.compile(r"提交|申报"),
    "付款日期": re.compile(r"付款|支付|转账"),
    "签订日期": re.compile(r"签订|签署|签约"),
    "拍摄日期": re.compile(r"拍摄|检查|核查|勘查"),
    "拍摄时间": re.compile(r"拍摄|检查|核查|勘查"),
    "时间": re.compile(r"拍摄|检查|核查|勘查"),
    "时回": re.compile(r"拍摄|检查|核查|勘查"),
}
QUARTER = re.compile(r"第?(0?[1-4]|[一二三四])季(?:度)?")
YEAR = re.compile(r"(?<!\d)\d{4}年")
QUARTER_NUMBER = {"一": 1, "二": 2, "三": 3, "四": 4}
REPORT_PERIOD = re.compile(r"报告(?:时段|期间|期)")
REFUND_LANGUAGE = re.compile(r"退费|退款|退还|退回|拿回|返还|退全款")
REFUND_TERMS = re.compile(
    r"""
    (?:\d{1,3}[.、)]|[一二三四五六七八九十]{1,3}、)?
    (?:(?:商家|机构|培训机构|课程方)(?:曾|明确)?(?:承诺|约定|规定)[:,]?)?
    (?:如果|如|若|当)?(?:学员|考生)?
    (?:(?P<failed>未能通过|没有通过|未通过|没通过|没过|未过|未考过)|通过|考过)
    (?:(?P<initial>初试|第一轮(?:考试)?|首轮考试)|复试|第二轮(?:考试)?)
    (?:后)?[,]?(?:则)?(?:可|可以)?
    (?:凭借|凭|出示|提供|提交)(?:本人(?:的)?|相应的|考试)?
    (?:(?P<grades>成绩单|分数单|成绩证明)|付款凭证|缴费凭证|支付凭证|付款截图)
    (?:后)?[,]?(?:即可|就可|便可|可以|可|将|也)?
    (?:
        (?P<full>全额退[费款]|退全款|全款退回|
           (?:退回|退还|返还|拿回)(?:全部|所有)(?:学费|培训费|课程费))
        |(?:不予|不能|不得|无法|拒绝)退[费款]
    )
    [。.!?]?
    """,
    re.VERBOSE,
)
EQUIVALENT_TEXT = (
    ("验收通过", "验收合格"),
    ("之日起", "后"),
    ("日内", "天内"),
    ("支付款项", "付款"),
)


def _date(parts: tuple[str, str, str]) -> Date:
    year, month, day = map(int, parts)
    return year, month, day


def _trigrams(text: str) -> frozenset[str]:
    for old, new in EQUIVALENT_TEXT:
        text = text.replace(old, new)
    letters = NON_LETTERS.sub("", text)
    return frozenset(letters[index : index + 3] for index in range(len(letters) - 2))


@dataclass(frozen=True)
class RefundTerms:
    initial_exam: bool
    failed_exam: bool
    grade_report: bool
    full_refund: bool
    additional_terms: str

    @classmethod
    def parse(cls, text: str) -> "RefundTerms | None":
        match = REFUND_TERMS.match(text)
        if match is None:
            return None
        return cls(
            initial_exam=match["initial"] is not None,
            failed_exam=match["failed"] is not None,
            grade_report=match["grades"] is not None,
            full_refund=match["full"] is not None,
            additional_terms=text[match.end() :].strip(",;:。.!?"),
        )


@dataclass(frozen=True)
class Clause:
    text: str
    compact: str
    grams: frozenset[str]
    dates: frozenset[Date]
    quarters: frozenset[Quarter]
    amounts: frozenset[Decimal]
    standalone_amount: bool
    payment: bool
    refund_terms: RefundTerms | None

    @classmethod
    def parse(cls, text: str) -> "Clause":
        normalized = unicodedata.normalize("NFKC", text).casefold()
        compact = "".join(normalized.split())
        dates = frozenset(_date(parts) for parts in DATE.findall(compact))
        years = {int(year[:-1]) for year in YEAR.findall(compact)}
        years.update(year for year, _, _ in dates)
        quarters = (
            frozenset(
                (year, QUARTER_NUMBER[value] if value in QUARTER_NUMBER else int(value))
                for year in years
                for value in QUARTER.findall(compact)
            )
            if len(years) == 1
            else frozenset()
        )
        amounts, standalone_amount = evidence_amounts(compact)
        return cls(
            normalized,
            compact,
            _trigrams(compact),
            dates,
            quarters,
            amounts,
            standalone_amount,
            PAYMENT.search(compact) is not None,
            RefundTerms.parse(compact),
        )


def query_clauses(text: str) -> list[Clause]:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = LIMIT_CONTINUATION.sub(";", normalized)
    return [
        Clause.parse(part)
        for sentence in SENTENCE_BREAK.split(normalized)
        for part in (
            [sentence] if REFUND_LANGUAGE.search(sentence) else sentence.split(";")
        )
        if part.strip()
    ]


def corroborating_clause(
    clauses: list[Clause], source: Clause
) -> tuple[Basis, Clause] | None:
    date_field = DATE_FIELD.fullmatch(source.compact)
    if date_field is not None:
        label, year, month, day, compact_year, compact_month, compact_day, weekday = (
            date_field.groups()
        )
        if label == "时回" and weekday is None:
            return None
        date = _date(
            (year, month, day) if year else (compact_year, compact_month, compact_day)
        )
        context = DATE_CONTEXT[label]
        for clause in clauses:
            if date in clause.dates and context.search(clause.compact):
                return "date", clause
        return None

    for clause in clauses:
        if clause.refund_terms is not None or source.refund_terms is not None:
            if clause.refund_terms == source.refund_terms:
                return "refund_terms", clause
            continue
        shared = len(clause.grams & source.grams)
        if (
            shared >= 3
            and not clause.quarters.isdisjoint(source.quarters)
            and REPORT_PERIOD.search(source.compact)
        ):
            return "quarter", clause
        if (
            clause.payment
            and not clause.amounts.isdisjoint(source.amounts)
            and (source.payment or source.standalone_amount)
        ):
            return "amount", clause
        if shared >= max(5, (len(clause.grams) + 1) // 2, (len(source.grams) + 1) // 2):
            return "text", clause
    return None
