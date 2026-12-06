#!/usr/bin/env python3
"""
ZhihuLens FastAPI 生产版入口（供 Dockerfile / Azure Container Apps 部署），
核心逻辑完全复用纯标准库 web/engine.py，保持本机与云端行为 100% 一致。
"""
import json
import sys
import urllib.parse
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
SID_COOKIE = "zhihulens_sid"

app = FastAPI(title="ZhihuLens · 知乎认知重构引擎", version="1.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _default_redirect_uri(request: Request) -> str:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc).split(",")[0].strip()
    return f"{proto}://{host}/api/oauth/callback"


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/meta")
def api_meta():
    return engine.get_meta()


@app.get("/api/answer")
def api_answer(id: str = Query(default="")):
    return engine.get_answer_detail(id)


@app.get("/api/oauth/status")
def api_oauth_status(request: Request):
    return engine.oauth_get_status(request.cookies.get(SID_COOKIE, ""))


@app.get("/api/oauth/login")
def api_oauth_login(request: Request):
    try:
        auth_url = engine.oauth_build_authorize_url(_default_redirect_uri(request))
        return RedirectResponse(url=auth_url, status_code=302)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/oauth/callback")
@app.get("/auth/callback")
def api_oauth_callback(
    request: Request,
    authorization_code: str = Query(default=""),
    code: str = Query(default=""),
    state: str = Query(default=""),
):
    final_code = authorization_code or code
    try:
        new_sid, _ = engine.oauth_handle_callback(final_code, state, _default_redirect_uri(request))
        resp = RedirectResponse(url="/?oauth=ok", status_code=302)
        resp.set_cookie(SID_COOKIE, new_sid, path="/", httponly=True, samesite="lax")
        return resp
    except Exception as e:
        err_q = urllib.parse.urlencode({"oauth_error": str(e)[:120]})
        return RedirectResponse(url=f"/?{err_q}", status_code=302)


class OAuthDemoRequest(BaseModel):
    enable: bool = True


@app.post("/api/oauth/demo")
def api_oauth_demo(req: OAuthDemoRequest, request: Request, response: Response):
    sid = request.cookies.get(SID_COOKIE, "")
    new_sid, status = engine.oauth_toggle_demo(sid, req.enable)
    if req.enable and new_sid:
        response.set_cookie(SID_COOKIE, new_sid, path="/", httponly=True, samesite="lax")
    else:
        response.delete_cookie(SID_COOKIE, path="/")
    return status


@app.post("/api/oauth/logout")
def api_oauth_logout(request: Request, response: Response):
    status = engine.oauth_logout(request.cookies.get(SID_COOKIE, ""))
    response.delete_cookie(SID_COOKIE, path="/")
    return status


@app.get("/api/analyze")
def api_analyze(
    request: Request,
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
        session_id=request.cookies.get(SID_COOKIE, ""),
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


class MatchConditionsRequest(BaseModel):
    domain: str = "全部"
    tags: list[str] = []
    hide_pure_emotion: bool = True


@app.post("/api/match_conditions")
def api_match_conditions(req: MatchConditionsRequest):
    return engine.match_conditions(
        domain=req.domain,
        tags=req.tags,
        hide_pure_emotion=req.hide_pure_emotion,
    )


class LiveUrlRequest(BaseModel):
    url: str
    limit: int = 35


class LiveJobRequest(BaseModel):
    url: str
    limit: int = 500
    force_refresh: bool = False
    continue_from_cache: bool = False
    hide_pure_emotion: bool = True
    known_title: str = ""


@app.get("/api/shared_topics")
def api_shared_topics(limit: int = Query(default=30, ge=1, le=60)):
    return {
        "items": engine.list_shared_topics(limit=limit),
        "backend": engine.cache_store.backend_name(),
    }


@app.get("/api/discover_questions")
def api_discover_questions(
    query: str = Query(default=""),
    count: int = Query(default=8, ge=1, le=12),
):
    try:
        return engine.discover_zhihu_questions(query=query, count=count)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/live_job")
def api_start_live_job(req: LiveJobRequest, request: Request):
    try:
        return engine.start_live_job(
            url_or_query=req.url,
            limit=req.limit,
            force_refresh=req.force_refresh,
            continue_from_cache=req.continue_from_cache,
            hide_pure_emotion=req.hide_pure_emotion,
            session_id=request.cookies.get(SID_COOKIE, ""),
            known_title=req.known_title,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/live_job/{job_id}")
def api_get_live_job(
    job_id: str,
    request: Request,
    last_done: int = Query(default=-1),
    hide_pure_emotion: bool = Query(default=True),
):
    return engine.get_live_job_status(
        job_id=job_id,
        last_done=last_done,
        session_id=request.cookies.get(SID_COOKIE, ""),
        hide_pure_emotion=hide_pure_emotion,
    )


@app.get("/api/stream_live_url")
def api_stream_live_url(
    request: Request,
    url: str = Query(default=""),
    limit: int = Query(default=30, ge=5, le=45),
    hide_pure_emotion: bool = Query(default=True),
):
    sid = request.cookies.get(SID_COOKIE, "")

    def gen():
        for ev in engine.stream_live_question(
            url_or_query=url,
            limit=limit,
            session_id=sid,
            hide_pure_emotion=hide_pure_emotion,
        ):
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/analyze_live_url")
def api_analyze_live_url(req: LiveUrlRequest):
    try:
        return engine.analyze_live_question(req.url, req.limit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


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
