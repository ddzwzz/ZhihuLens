#!/usr/bin/env python3
"""
ZhihuLens FastAPI 生产版入口（供 Dockerfile / Azure Container Apps 部署），
核心逻辑完全复用纯标准库 web/engine.py，保持本机与云端行为 100% 一致。
"""
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="ZhihuLens · 知乎认知重构引擎", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/meta")
def api_meta():
    return engine.get_meta()


@app.get("/api/answer")
def api_answer(id: str = Query(default="")):
    return engine.get_answer_detail(id)


@app.get("/api/analyze")
def api_analyze(
    domain: str = Query(default="消费决策"),
    query: str = Query(default=""),
    persona: str = Query(default=""),
    hide_pure_emotion: bool = Query(default=False),
    exclude_marketing: bool = Query(default=False),
    exclude_ai_slop: bool = Query(default=False),
    max_emotion: int = Query(default=5, ge=1, le=5),
    min_density: int = Query(default=1, ge=1, le=5),
    only_comment_signal: bool = Query(default=False),
):
    return engine.analyze_data(
        domain=domain,
        query=query,
        persona=persona,
        hide_pure_emotion=hide_pure_emotion,
        exclude_marketing=exclude_marketing,
        exclude_ai_slop=exclude_ai_slop,
        max_emotion=max_emotion,
        min_density=min_density,
        only_comment_signal=only_comment_signal,
    )


class PersonaAskRequest(BaseModel):
    question: str
    domain: str = "全部"
    persona_keywords: str = ""
    exclude_marketing: bool = False
    max_emotion: int = 5
    hide_pure_emotion: bool = True


@app.post("/api/ask_persona")
def api_ask_persona(req: PersonaAskRequest):
    return engine.ask_persona_query(
        question=req.question,
        domain=req.domain,
        persona_keywords=req.persona_keywords,
        exclude_marketing=req.exclude_marketing,
        max_emotion=req.max_emotion,
        hide_pure_emotion=req.hide_pure_emotion,
    )


class LiveSearchRequest(BaseModel):
    query: str
    count: int = 5


@app.post("/api/live_search")
def api_live_search(req: LiveSearchRequest):
    try:
        return engine.live_zhihu_search(req.query, req.count)
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))
