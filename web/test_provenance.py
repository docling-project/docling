# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import numpy as np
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
