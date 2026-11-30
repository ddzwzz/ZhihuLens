#!/usr/bin/env python3
"""
知乎认知重构引擎（ZhihuLens）Web Demo 后端
- 默认加载 data/merged_annotated.jsonl（240 条覆盖 8 大领域的真实标注样本），开箱即用；
- 支持「角色 × 立场」交叉矩阵、去营销号/去情绪/去AI水文滤波、按切面观点简并、评论区反杀/印证预警；
- 支持「……的人对于这个问题的回答是什么？」定向群体问答；
- 支持通过环境变量接入知乎开放平台实时搜索 API（ZHIHU_ACCESS_SECRET）与任意 OpenAI 兼容模型（自训 LoRA vLLM / Azure / Gemini），严禁硬编码密钥。
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "merged_annotated.jsonl"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="知乎认知重构引擎 · ZhihuLens", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_CACHE: dict[str, Any] = {"mtime": 0.0, "rows": []}


def load_dataset() -> list[dict]:
    if not DATA_PATH.exists():
        return []
    mtime = DATA_PATH.stat().st_mtime
    if mtime != _CACHE["mtime"]:
        rows = []
        with DATA_PATH.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        _CACHE["mtime"] = mtime
        _CACHE["rows"] = rows
    return _CACHE["rows"]


def build_persona_haystack(row: dict) -> str:
    raw, tags = row["raw"], row["tags"]
    ap = tags["author_profile"]
    pqi = tags["persona_query_index"]
    facets = " ".join(f"{x.get('axis', '')} {x.get('value', '')}" for x in ap.get("topic_facets", []))
    parts = [
        raw.get("author_name", ""),
        raw.get("author_headline", ""),
        raw.get("author_badge_text", ""),
        ap.get("role_type", ""),
        ap.get("domain_fit", ""),
        ap.get("interest_bias", ""),
        ap.get("experience_depth", ""),
        " ".join(ap.get("demographics_and_context", [])),
        facets,
        pqi.get("persona_label", ""),
        " ".join(pqi.get("searchable_tags", [])),
    ]
    return " ".join(parts).lower()


def filter_rows(
    rows: list[dict],
    domain: str = "",
    query: str = "",
    persona: str = "",
    exclude_marketing: bool = False,
    exclude_ai_slop: bool = False,
    max_emotion: int = 5,
    min_density: int = 1,
    only_comment_signal: bool = False,
) -> list[dict]:
    q_terms = [t.strip().lower() for t in re.split(r"[\s,，、]+", query) if t.strip()]
    p_terms = [t.strip().lower() for t in re.split(r"[\s,，、]+", persona) if t.strip()]

    scored = []
    for row in rows:
        raw, tags = row["raw"], row["tags"]
        ap = tags["author_profile"]
        ca = tags["content_analysis"]
        cc = tags["comment_crosscheck"]

        if domain and domain != "全部" and raw.get("domain") != domain:
            continue
        if exclude_marketing and (
            ap.get("role_type") == "自媒体/测评/营销号"
            or ap.get("interest_bias") == "利益相关/软文引流嫌疑"
        ):
            continue
        if exclude_ai_slop and ca.get("content_authenticity") in ("疑似AI生成水文", "模板化/参数搬运/软文感"):
            continue
        if ca.get("emotion_level", 3) > max_emotion:
            continue
        if ca.get("info_density", 3) < min_density:
            continue
        if only_comment_signal and cc.get("comment_signal") in ("暂无评论", "常规互动/无实质增量"):
            continue

        score = 0
        if q_terms:
            text_blob = (
                f"{raw.get('title', '')} {raw.get('query', '')} {ca.get('one_line_summary', '')} "
                f"{raw.get('content_text', '')[:500]}"
            ).lower()
            q_hit = sum(1 for t in q_terms if t in text_blob)
            if q_hit == 0:
                continue
            score += q_hit * 2

        if p_terms:
            haystack = build_persona_haystack(row)
            p_hit = sum(1 for t in p_terms if t in haystack)
            if p_hit == 0:
                continue
            score += p_hit * 3

        scored.append((score, ca.get("info_density", 3), raw.get("vote_up_count", 0), row))

    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    return [x[3] for x in scored]


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"ok": True, "message": "Frontend not found; visit /docs for API."}
    return FileResponse(str(index_path))


@app.get("/api/meta")
def get_meta():
    rows = load_dataset()
    domain_counts = Counter(r["raw"].get("domain", "其他") for r in rows)
    topics_by_domain: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        d = r["raw"].get("domain", "其他")
        q = r["raw"].get("query", "")
        if q and q not in topics_by_domain[d]:
            topics_by_domain[d].append(q)

    return {
        "total_samples": len(rows),
        "domains": [{"name": k, "count": v, "topics": topics_by_domain[k]} for k, v in domain_counts.items()],
        "engines": {
            "zhihu_live_api": bool(os.environ.get("ZHIHU_ACCESS_SECRET")),
            "llm_endpoint": os.environ.get("LLM_MODEL", "未配置（使用离线标注库+结构化引擎）"),
            "llm_configured": bool(os.environ.get("LLM_API_KEY")),
        },
    }


@app.get("/api/analyze")
def analyze(
    domain: str = Query(default="消费决策"),
    query: str = Query(default=""),
    persona: str = Query(default=""),
    exclude_marketing: bool = Query(default=False),
    exclude_ai_slop: bool = Query(default=False),
    max_emotion: int = Query(default=5, ge=1, le=5),
    min_density: int = Query(default=1, ge=1, le=5),
    only_comment_signal: bool = Query(default=False),
):
    all_rows = load_dataset()
    matched = filter_rows(
        all_rows,
        domain=domain,
        query=query,
        persona=persona,
        exclude_marketing=exclude_marketing,
        exclude_ai_slop=exclude_ai_slop,
        max_emotion=max_emotion,
        min_density=min_density,
        only_comment_signal=only_comment_signal,
    )

    stance_dist = Counter()
    role_dist = Counter()
    comment_dist = Counter()
    matrix_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    claims_by_aspect: dict[str, list[dict]] = defaultdict(list)
    comment_alerts: list[dict] = []
    cards: list[dict] = []

    for row in matched:
        raw, tags = row["raw"], row["tags"]
        ap = tags["author_profile"]
        ca = tags["content_analysis"]
        cc = tags["comment_crosscheck"]
        pqi = tags["persona_query_index"]

        role = ap["role_type"]
        stance = ca["stance"]
        stance_dist[stance] += 1
        role_dist[role] += 1
        comment_dist[cc["comment_signal"]] += 1
        matrix_counts[role][stance] += 1

        for c in ca.get("atomic_claims", []):
            claims_by_aspect[c["aspect"]].append({
                "claim": c["claim"],
                "polarity": c["polarity"],
                "author": raw["author_name"],
                "persona_label": pqi["persona_label"],
                "url": raw["url"],
            })

        if cc.get("comment_delta"):
            comment_alerts.append({
                "sample_id": raw["sample_id"],
                "title": raw["title"],
                "author": raw["author_name"],
                "persona_label": pqi["persona_label"],
                "signal": cc["comment_signal"],
                "credibility": cc["credibility_adjustment"],
                "deltas": cc["comment_delta"],
                "url": raw["url"],
            })

        cards.append({
            "sample_id": raw["sample_id"],
            "domain": raw["domain"],
            "title": raw["title"],
            "url": raw["url"],
            "author_name": raw["author_name"],
            "author_headline": raw["author_headline"],
            "author_badge_text": raw["author_badge_text"],
            "vote_up_count": raw["vote_up_count"],
            "comment_count": raw["comment_count"],
            "create_date": raw["create_date"],
            "edit_date": raw["edit_date"],
            "persona_label": pqi["persona_label"],
            "searchable_tags": pqi["searchable_tags"],
            "author_profile": ap,
            "content_analysis": ca,
            "comment_crosscheck": cc,
        })

    # 将切面按论点数量排序，突出高频核心争点
    merged_claims = [
        {"aspect": aspect, "count": len(items), "claims": items[:8]}
        for aspect, items in sorted(claims_by_aspect.items(), key=lambda x: len(x[1]), reverse=True)[:12]
    ]

    all_stances = list(stance_dist.keys())
    matrix = {
        "stances": all_stances,
        "rows": [
            {
                "role": role,
                "total": role_dist[role],
                "cells": [matrix_counts[role].get(st, 0) for st in all_stances],
            }
            for role, _ in role_dist.most_common()
        ],
    }

    return {
        "total_matched": len(matched),
        "stance_distribution": dict(stance_dist),
        "role_distribution": dict(role_dist),
        "comment_distribution": dict(comment_dist),
        "matrix": matrix,
        "merged_claims": merged_claims,
        "comment_alerts": comment_alerts[:12],
        "items": cards[:50],
    }


class PersonaAskRequest(BaseModel):
    question: str
    domain: str = "全部"
    persona_keywords: str = ""
    exclude_marketing: bool = True
    max_emotion: int = 4


def extract_keywords_from_question(question: str) -> list[str]:
    # 轻量中文关键词提取（去掉常见停用词与提问句式）
    cleaned = re.sub(
        r"(请问|想知道|对于|关于|这个|问题|的|回答|是什么|怎么看|怎么说|的人|群体|看法|观点|有哪些|怎么样|？|\?|。|，|,)",
        " ",
        question,
    )
    return [t.strip() for t in cleaned.split() if len(t.strip()) >= 2]


@app.post("/api/ask_persona")
def ask_persona(req: PersonaAskRequest):
    rows = load_dataset()
    kw_str = req.persona_keywords.strip()
    if not kw_str:
        kw_str = " ".join(extract_keywords_from_question(req.question))

    matched = filter_rows(
        rows,
        domain=req.domain,
        persona=kw_str,
        exclude_marketing=req.exclude_marketing,
        max_emotion=req.max_emotion,
    )
    # 若严格按人物词未命中，则回退到标题+人物联合检索
    if not matched:
        matched = filter_rows(
            rows,
            domain=req.domain,
            query=kw_str,
            exclude_marketing=req.exclude_marketing,
            max_emotion=req.max_emotion,
        )

    top = matched[:8]
    if not top:
        return {
            "answer": "当前知识库中未检索到完全匹配该人物特征的回答。建议放宽「过滤营销号 / 情绪上限」或尝试更通用的特征词（如：车主、被裁、家长、学生、从业者）。",
            "matched_count": 0,
            "citations": [],
        }

    stances = Counter(r["tags"]["content_analysis"]["stance"] for r in top)
    stance_str = "、".join(f"{k}({v}人)" for k, v in stances.most_common())

    # 可选：若环境变量配置了云端/自训 OpenAI 兼容模型，调用其生成自然语言综合答复
    llm_key = os.environ.get("LLM_API_KEY", "")
    llm_base = os.environ.get("LLM_BASE_URL", "")
    llm_model = os.environ.get("LLM_MODEL", "")

    citations = []
    evidence_lines = []
    for idx, r in enumerate(top, 1):
        raw, tags = r["raw"], r["tags"]
        pqi = tags["persona_query_index"]
        ca = tags["content_analysis"]
        cc = tags["comment_crosscheck"]
        citations.append({
            "index": idx,
            "author": raw["author_name"],
            "persona_label": pqi["persona_label"],
            "stance": ca["stance"],
            "summary": ca["one_line_summary"],
            "comment_signal": cc["comment_signal"],
            "comment_delta": cc["comment_delta"],
            "url": raw["url"],
        })
        delta_txt = f" | 评论区补充：{'；'.join(cc['comment_delta'])}" if cc["comment_delta"] else ""
        cond_txt = f" | 成立前提：{'；'.join(ca['conditions'])}" if ca["conditions"] else ""
        evidence_lines.append(
            f"[{idx}] {pqi['persona_label']}（{raw['author_name']}，立场：{ca['stance']}）：{ca['one_line_summary']}{cond_txt}{delta_txt}"
        )

    if llm_key and llm_base and llm_model:
        try:
            prompt = (
                f"用户提问：{req.question}\n"
                f"已从知乎精准筛选出 {len(top)} 位符合特征的回答者（立场分布：{stance_str}）。\n"
                f"请严格基于以下结构化证据，用 150-260 字总结「这类人怎么看、核心共识与分歧是什么、有哪些成立前提、评论区爆出了哪些补充/避坑点」，并在关键结论后用 [1][2] 标注引用编号：\n\n"
                + "\n".join(evidence_lines)
            )
            body = {
                "model": llm_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": "你是严谨的知乎群体观点综合助手，只依据提供的结构化证据作答，禁止编造。"},
                    {"role": "user", "content": prompt},
                ],
            }
            req_http = urllib.request.Request(
                llm_base.rstrip("/") + "/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {llm_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req_http, timeout=40) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            answer = data["choices"][0]["message"]["content"]
            return {"answer": answer, "matched_count": len(matched), "used_llm": llm_model, "citations": citations}
        except Exception:
            pass

    # 无外部 LLM 时的确定性高可读结构化综合答复（零宕机降级）
    deltas = [d for c in citations for d in c["comment_delta"]][:3]
    lines = [
        f"共精准定位到 **{len(matched)}** 位符合特征的知乎回答者（展示高干货前 {len(top)} 位），立场分布：**{stance_str}**。",
        "",
        "**核心观点简并：**",
    ]
    for c in citations[:5]:
        lines.append(f"- **[{c['index']}] {c['persona_label']}**（{c['stance']}）：{c['summary']}")
    if deltas:
        lines.append("")
        lines.append("**评论区交叉验证与避坑提醒：**")
        for d in deltas:
            lines.append(f"- {d}")

    return {
        "answer": "\n".join(lines),
        "matched_count": len(matched),
        "used_llm": "structured-engine",
        "citations": citations,
    }


class LiveSearchRequest(BaseModel):
    query: str
    count: int = 5


@app.post("/api/live_search")
def live_search(req: LiveSearchRequest):
    secret = os.environ.get("ZHIHU_ACCESS_SECRET", "").strip()
    if not secret:
        raise HTTPException(
            status_code=503,
            detail="服务端未配置 ZHIHU_ACCESS_SECRET 环境变量（为防泄露，密钥仅通过服务端环境变量注入）。当前可直接使用内置 240 条 8 大领域真实标注库体验全部功能。",
        )
    params = urllib.parse.urlencode({"Query": req.query, "Count": min(max(req.count, 1), 10)})
    url = f"https://developer.zhihu.com/api/v1/content/zhihu_search?{params}"
    http_req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {secret}",
            "X-Request-Timestamp": str(int(time.time())),
            "Content-Type": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(http_req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"知乎开放平台接口请求失败: {e}")

    if payload.get("Code") != 0:
        raise HTTPException(status_code=502, detail=f"知乎接口返回错误: {payload.get('Message')}")
    items = payload.get("Data", {}).get("Items", []) or []
    return {"query": req.query, "count": len(items), "items": items}
