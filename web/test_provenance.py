# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from fastapi.testclient import TestClient

from web.provenance import MatchRequest, create_app, rank_candidates


def test_rank_preserves_source_indexes_and_flags_numeric_conflict():
    request = MatchRequest(
        queries=["验收合格后30天内付款", "保修期为两年"],
        segments=[
            "另一批货物验收通过后60天内付款。",
            "买方应在验收通过之日起３０日内支付款项。",
            "承运方应按照指定路线运输。",
        ],
    )
    matches = rank_candidates(
        request,
        np.array([[1, 0, 0], [0, 0, 1]]),
        np.array([[0.9, 0.4359, 0], [1, 0, 0], [0, 1, 0]]),
    )

    assert [candidate.segment for candidate in matches[0]] == [1, 0]
    assert matches[0][0].status == "review"
    assert matches[0][1].differences == ["数字不一致"]
    assert matches[1] == []


def test_match_handles_empty_ocr_results_and_rejects_invalid_input():
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/provenance/match", json={"queries": ["合同条款"], "segments": []}
        )
        assert response.status_code == 200
        assert response.json() == [[]]
        invalid = client.post(
            "/api/provenance/match", json={"queries": [], "segments": ["原文"]}
        )
        assert invalid.status_code == 422


def test_chat_timestamps_and_acknowledgments_do_not_outrank_evidence():
    request = MatchRequest(
        queries=["当事人的身份和联系方式", "当事人于3月25日转账6800元。"],
        segments=[
            "3月25日 下午5\uff1a56",
            "2026-03-27 15:44",
            "3月27日 下午3:44 好的👌",
            "是的。",
            "报告日期: 2026年3月25日",
            "3月25日 下午5:56 已经转账6800元",
        ],
    )
    queries = np.array([[1, 0], [0, 1]])
    sources = np.array([[0.95, 0.99]] * 4 + [[0.3, 0.84], [0.5, 0.91]])

    matches = rank_candidates(request, queries, sources)

    assert matches[0] == []
    assert [candidate.segment for candidate in matches[1]] == [5]


def test_only_returns_evidence_with_a_corroborating_fact():
    request = MatchRequest(
        queries=[
            "2023年4月23日, 执法人员到企业开展现场检查。",
            "企业须在2023年10月15日前提交第三季度排污许可证执行报告。企业于2023年12月17日提交了报告。",
            "法院核实当事人的姓名与住址。",
        ],
        segments=[
            "地点",
            "告警确认",
            "报告日期: 2023年12月17日",
            "时回: 20230423星期",
            "日期: 2023年4月23日",
            "排污许可证执行报告",
            "排污许可证编号: 9876 报告时段: 2023年第03季",
            "乙方盖章",
        ],
    )
    scores = np.array([1.0, 0.99, 0.86, 0.91, 0.85, 0.98, 0.90, 0.96])
    matches = rank_candidates(request, np.ones((3, 1)), scores[:, None])

    assert [candidate.segment for candidate in matches[0]] == [3]
    assert [candidate.segment for candidate in matches[1]] == [6, 2]
    assert all(candidate.differences == [] for items in matches for candidate in items)
    assert matches[2] == []


def test_refund_paraphrase_preserves_the_condition_proof_and_outcome():
    request = MatchRequest(
        queries=[
            "如果没过第一轮考试, 出示分数单即可拿回所有学费。",
            "未通过初试, 凭成绩单全额退费。",
            "未通过初试, 凭成绩单全额退费; 仅限报名七天内。",
            "未通过初试, 凭成绩单全额退费。仅限报名七天内。",
        ],
        segments=[
            "未通过初试, 凭成绩单也不予退费。",
            "通过初试, 凭成绩单全额退费。",
            "未通过复试, 凭成绩单全额退费。",
            "未通过初试, 凭付款凭证全额退费。",
            "未通过初试, 凭成绩单全额退费, 限报名后7天内。",
            "不过包退 全额退费",
            "3. 未通过初试, 凭成绩单全额退费",
        ],
    )
    queries = np.ones((4, 1))
    scores = np.array([0.99, 0.98, 0.98, 0.97, 0.96, 0.93, 0.91])
    matches = rank_candidates(request, queries, scores[:, None])

    assert [[item.segment for item in row] for row in matches] == [[6], [6], [], []]
    assert matches[0][0].basis == "refund_terms"
    assert matches[0][0].differences == []


def test_verified_evidence_is_not_displaced_by_a_large_batch():
    distractions = [f"环境监管平台告警确认编号 {index}" for index in range(100)]
    request = MatchRequest(
        queries=["企业于2023年12月17日提交了报告。"],
        segments=[*distractions, "报告日期: 2023年12月17日"],
    )
    vectors = np.array([[0.95]] * len(distractions) + [[0.89]])

    (matches,) = rank_candidates(request, np.ones((1, 1)), vectors)

    assert [(item.segment, item.basis) for item in matches] == [
        (len(distractions), "date")
    ]


@pytest.mark.parametrize(
    ("query", "source"),
    [
        ("原告于当日向被告转账50000元。", "五万"),
        ("双方约定原告出资50000。", "人民币伍万元整"),
        ("原告支付50,000元。", "我给你转了五万"),
        ("原告通过银行支付五万元。", "¥50,000.00"),
        ("转账五万零五百元。", "50500"),
        ("出资50000元。", "金额: 5.0万元"),
    ],
)
def test_equal_amounts_in_different_writing_systems(query: str, source: str) -> None:
    request = MatchRequest(queries=[query], segments=[source])
    (matches,) = rank_candidates(request, np.ones((1, 1)), np.full((1, 1), 0.90))

    assert [(item.segment, item.basis, item.differences) for item in matches] == [
        (0, "amount", [])
    ]


def test_unrelated_numbers_do_not_support_a_payment() -> None:
    request = MatchRequest(
        queries=["原告转账50000元。", "案涉编号为50000。", "50000"],
        segments=[
            "五万人",
            "转了五万次",
            "编号50000",
            "五万",
            "六万",
            "金额: 50000美元",
            "金额: 50000.01元",
            "五万五",
            "转了50000.01",
        ],
    )
    queries = np.ones((len(request.queries), 1))
    vectors = np.full((len(request.segments), 1), 0.91)

    matches = rank_candidates(request, queries, vectors)

    assert [[item.segment for item in row] for row in matches] == [[3], [], []]
