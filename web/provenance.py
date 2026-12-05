# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import re
import unicodedata
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from web.ocr_review import router as ocr_router
from web.semantic import Sentence, get_encoder
from web.semantic_api import _model_path, router as semantic_router

router = APIRouter(prefix="/api/provenance")
MAX_BODY_BYTES = 4 * 1024 * 1024
MIN_SIMILARITY = 0.80
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
NEGATION = re.compile(
    r"不得|禁止|无需|不包含|未通过|\b(?:not|never|prohibited|no)\b", re.I
)
Text = Annotated[str, Field(min_length=1, max_length=4000)]


class MatchRequest(BaseModel):
    queries: list[Text] = Field(min_length=1, max_length=400)
    segments: list[Text] = Field(max_length=3000)


class Candidate(BaseModel):
    segment: int
    similarity: float
    status: Literal["review", "possible_conflict"]
    differences: list[str]


def _differences(query: str, source: str) -> list[str]:
    query = unicodedata.normalize("NFKC", query)
    source = unicodedata.normalize("NFKC", source)
    values = [
        {Decimal(value.replace(",", "")) for value in NUMBER.findall(text)}
        for text in (query, source)
    ]
    differences = []
    if all(values) and values[0] != values[1]:
        differences.append("数字不一致")
    if bool(NEGATION.search(query)) != bool(NEGATION.search(source)):
        differences.append("否定或限制措辞不同")
    return differences


def rank_candidates(
    request: MatchRequest, query_vectors: np.ndarray, source_vectors: np.ndarray
) -> list[list[Candidate]]:
    scores = np.clip(query_vectors @ source_vectors.T, -1, 1)
    results: list[list[Candidate]] = []
    for query, row in zip(request.queries, scores, strict=True):
        matches = []
        for index in np.argsort(-row, kind="stable")[:3]:
            score = float(row[index])
            if score < MIN_SIMILARITY:
                break
            differences = _differences(query, request.segments[index])
            matches.append(
                Candidate(
                    segment=int(index),
                    similarity=round(score, 3),
                    status="possible_conflict" if differences else "review",
                    differences=differences,
                )
            )
        results.append(matches)
    return results


def _encode_and_rank(request: MatchRequest, model_dir: Path) -> list[list[Candidate]]:
    encoder = get_encoder(model_dir)
    texts = request.queries + request.segments
    vectors = np.asarray(
        encoder.encode([Sentence(i, (), 0, text) for i, text in enumerate(texts)]),
        dtype=np.float32,
    )
    split = len(request.queries)
    return rank_candidates(request, vectors[:split], vectors[split:])


@router.post("/match")
async def match(request: Request) -> list[list[Candidate]]:
    body = bytearray()
    async for block in request.stream():
        if len(body) + len(block) > MAX_BODY_BYTES:
            raise HTTPException(413, "待匹配文本过大。")
        body.extend(block)
    try:
        data = MatchRequest.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(422, "匹配请求格式错误或超出条数限制。") from exc
    if not data.segments:
        return [[] for _ in data.queries]

    model_dir = _model_path()
    if model_dir is None:
        raise HTTPException(503, "本地语义模型尚未配置。")
    try:
        return await run_in_threadpool(_encode_and_rank, data, model_dir)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(503, "本地语义模型加载或计算失败。") from exc


def create_app() -> FastAPI:
    """Run the provenance workspace without the optional Docling Serve app."""
    app = FastAPI(title="Docling 语义溯源")
    app.include_router(router)
    app.include_router(ocr_router)
    app.include_router(semantic_router)
    assets = Path(__file__).resolve().parent / "static"
    app.mount("/workspace", StaticFiles(directory=assets, html=True), name="workspace")

    @app.get("/", include_in_schema=False)
    def index() -> RedirectResponse:
        return RedirectResponse("workspace/provenance.html")

    return app
