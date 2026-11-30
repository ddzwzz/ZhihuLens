#!/usr/bin/env python3
"""
ZhihuLens 纯 Python 标准库核心引擎（零第三方依赖）：
- 数据加载与缓存（data/merged_annotated.jsonl）
- 正交维度过滤、角色×立场交叉矩阵、按切面观点简并、评论区反杀/印证预警
- 「……的人对于这个问题的回答是什么？」定向群体问答（支持无 Key 降级 + OpenAI 兼容模型增强）
- 知乎开放平台实时搜索（读取环境变量 ZHIHU_ACCESS_SECRET）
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

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "merged_annotated.jsonl"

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


def get_meta() -> dict:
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
            "llm_endpoint": os.environ.get("LLM_MODEL", "结构化极速引擎"),
            "llm_configured": bool(os.environ.get("LLM_API_KEY")),
        },
    }


def analyze_data(
    domain: str = "消费决策",
    query: str = "",
    persona: str = "",
    exclude_marketing: bool = False,
    exclude_ai_slop: bool = False,
    max_emotion: int = 5,
    min_density: int = 1,
    only_comment_signal: bool = False,
) -> dict:
    all_rows = load_dataset()
    # 先计算当前领域+关键词下的全集（用于统计“一键纯净去噪”过滤掉了多少营销号/水贴/省了多少时间）
    base_scope = filter_rows(all_rows, domain=domain, query=query, persona=persona)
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

    matched_ids = {r["raw"]["sample_id"] for r in matched}
    filtered_out = [r for r in base_scope if r["raw"]["sample_id"] not in matched_ids]
    filtered_marketing = sum(
        1 for r in filtered_out
        if r["tags"]["author_profile"]["role_type"] == "自媒体/测评/营销号"
        or r["tags"]["author_profile"]["interest_bias"] == "利益相关/软文引流嫌疑"
    )
    filtered_ai_slop = sum(
        1 for r in filtered_out
        if r["tags"]["content_analysis"]["content_authenticity"] in ("疑似AI生成水文", "模板化/参数搬运/软文感")
    )
    filtered_emotional = sum(
        1 for r in filtered_out
        if r["tags"]["content_analysis"]["emotion_level"] >= 4
    )
    saved_chars = sum(len(r["raw"].get("content_text", "")) for r in filtered_out)
    saved_minutes = max(1, round(saved_chars / 450)) if filtered_out else 0

    # 从当前领域样本中动态聚合高频「人群胶囊」
    chip_counter = Counter()
    facet_map: dict[str, Counter] = defaultdict(Counter)
    for r in base_scope:
        for t in r["tags"]["persona_query_index"].get("searchable_tags", [])[:6]:
            if 2 <= len(t) <= 8:
                chip_counter[t] += 1
        for f in r["tags"]["author_profile"].get("topic_facets", []):
            axis = (f.get("axis") or "").strip()
            val = (f.get("value") or "").strip()
            if axis and val:
                facet_map[axis][val] += 1
    persona_chips = [{"tag": tag, "count": cnt} for tag, cnt in chip_counter.most_common(12)]
    # 聚合最丰富的 6 组「话题自适应动态分面轴」
    dynamic_facets = []
    for axis, val_counter in sorted(
        facet_map.items(), key=lambda kv: (sum(kv[1].values()), len(kv[1])), reverse=True
    )[:6]:
        dynamic_facets.append({
            "axis": axis,
            "total": sum(val_counter.values()),
            "values": [{"value": v, "count": c} for v, c in val_counter.most_common(8)],
        })

    stance_dist = Counter()
    role_dist = Counter()
    comment_dist = Counter()
    matrix_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    claims_by_aspect: dict[str, list[dict]] = defaultdict(list)
    conditions_by_aspect: dict[str, list[str]] = defaultdict(list)
    comment_alerts: list[dict] = []
    cards: list[dict] = []

    # 立场三极归类（供丝滑渐变条状对抗图：支持 / 中立有条件 / 反对）
    def stance_bucket(st: str) -> str:
        if st in ("明确支持/推荐", "有条件支持"):
            return "pro"
        if st in ("明确反对/劝退", "有条件反对/慎选"):
            return "con"
        return "mid"

    overall_bar = {"pro": 0, "mid": 0, "con": 0}
    role_bars_raw: dict[str, dict[str, int]] = defaultdict(lambda: {"pro": 0, "mid": 0, "con": 0})
    length_bars_raw: dict[str, dict[str, int]] = {
        "短回答 (<350字)": {"pro": 0, "mid": 0, "con": 0, "emo_sum": 0},
        "中篇回答 (350-900字)": {"pro": 0, "mid": 0, "con": 0, "emo_sum": 0},
        "长深度回答 (>900字)": {"pro": 0, "mid": 0, "con": 0, "emo_sum": 0},
    }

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

        bk = stance_bucket(stance)
        overall_bar[bk] += 1
        role_bars_raw[role][bk] += 1
        text_len = len(raw.get("content_text", ""))
        l_key = "短回答 (<350字)" if text_len < 350 else ("中篇回答 (350-900字)" if text_len <= 900 else "长深度回答 (>900字)")
        length_bars_raw[l_key][bk] += 1
        length_bars_raw[l_key]["emo_sum"] += ca["emotion_level"]

        for c in ca.get("atomic_claims", []):
            claims_by_aspect[c["aspect"]].append({
                "claim": c["claim"],
                "polarity": c["polarity"],
                "author": raw["author_name"],
                "persona_label": pqi["persona_label"],
                "url": raw["url"],
            })
            for cond in ca.get("conditions", [])[:2]:
                if cond not in conditions_by_aspect[c["aspect"]]:
                    conditions_by_aspect[c["aspect"]].append(cond)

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

    merged_claims = [
        {
            "aspect": aspect,
            "count": len(items),
            "conditions": conditions_by_aspect[aspect][:4],
            "claims": items[:8],
        }
        for aspect, items in sorted(claims_by_aspect.items(), key=lambda x: len(x[1]), reverse=True)[:12]
    ]
    all_stances = list(stance_dist.keys())
    matrix = {
        "stances": all_stances,
        "rows": [
            {"role": role, "total": role_dist[role], "cells": [matrix_counts[role].get(st, 0) for st in all_stances]}
            for role, _ in role_dist.most_common()
        ],
    }

    filtered_preview = [
        {
            "sample_id": r["raw"]["sample_id"],
            "title": r["raw"]["title"],
            "author": r["raw"]["author_name"],
            "persona_label": r["tags"]["persona_query_index"]["persona_label"],
            "role": r["tags"]["author_profile"]["role_type"],
            "interest_bias": r["tags"]["author_profile"]["interest_bias"],
            "authenticity": r["tags"]["content_analysis"]["content_authenticity"],
            "emotion": r["tags"]["content_analysis"]["emotion_level"],
            "density": r["tags"]["content_analysis"]["info_density"],
            "comment_delta": r["tags"]["comment_crosscheck"]["comment_delta"],
            "url": r["raw"]["url"],
        }
        for r in filtered_out[:15]
    ]

    def to_bar(label: str, d: dict, extra: str = "") -> dict:
        tot = d["pro"] + d["mid"] + d["con"]
        if tot == 0:
            return {"label": label, "total": 0, "pro_pct": 0, "mid_pct": 0, "con_pct": 0, "pro": 0, "mid": 0, "con": 0, "extra": extra}
        pro_p = round(d["pro"] / tot * 100, 1)
        con_p = round(d["con"] / tot * 100, 1)
        mid_p = round(max(0.0, 100.0 - pro_p - con_p), 1)
        return {
            "label": label, "total": tot,
            "pro": d["pro"], "mid": d["mid"], "con": d["con"],
            "pro_pct": pro_p, "mid_pct": mid_p, "con_pct": con_p,
            "extra": extra,
        }

    role_confrontation = [
        to_bar(role.split("/")[0], role_bars_raw[role])
        for role, _ in role_dist.most_common(6)
    ]
    length_confrontation = []
    for lk, ld in length_bars_raw.items():
        tot = ld["pro"] + ld["mid"] + ld["con"]
        avg_emo = round(ld["emo_sum"] / tot, 1) if tot else 0
        length_confrontation.append(to_bar(lk, ld, extra=f"平均情绪 {avg_emo}/5"))

    # 小话题全景概览摘要
    top_aspects = [g["aspect"] for g in merged_claims[:4]]
    top_roles = [f"{r.split('/')[0]}({c}人)" for r, c in role_dist.most_common(3)]
    warn_cnt = sum(1 for a in comment_alerts if a["credibility"] == "提示核查/降权")
    good_cnt = sum(1 for a in comment_alerts if a["credibility"] == "增强可信")
    overall_b = to_bar("全量回答总对抗", overall_bar)
    topic_digest = {
        "headline": f"共覆盖 {len(matched)} 条有效回答：支持/有条件支持 {overall_b['pro_pct']}% · 中立/经历 {overall_b['mid_pct']}% · 反对/劝退 {overall_b['con_pct']}%",
        "who_speaks": "主力发声群体：" + ("、".join(top_roles) if top_roles else "暂无"),
        "core_focus": "高频讨论切面：" + (" / ".join(top_aspects) if top_aspects else "暂无"),
        "comment_pulse": f"评论区交叉验证：{good_cnt} 条获同经历印证，{warn_cnt} 条触发打脸/降权预警",
    }

    return {
        "total_in_scope": len(base_scope),
        "total_matched": len(matched),
        "noise_stats": {
            "filtered_total": len(filtered_out),
            "filtered_marketing": filtered_marketing,
            "filtered_ai_slop": filtered_ai_slop,
            "filtered_emotional": filtered_emotional,
            "saved_minutes": saved_minutes,
        },
        "topic_digest": topic_digest,
        "confrontation": {
            "overall": overall_b,
            "by_role": role_confrontation,
            "by_length": length_confrontation,
        },
        "persona_chips": persona_chips,
        "dynamic_facets": dynamic_facets,
        "stance_distribution": dict(stance_dist),
        "role_distribution": dict(role_dist),
        "comment_distribution": dict(comment_dist),
        "matrix": matrix,
        "merged_claims": merged_claims,
        "comment_alerts": comment_alerts[:12],
        "items": cards[:50],
        "filtered_preview": filtered_preview,
    }


def extract_keywords_from_question(question: str) -> list[str]:
    cleaned = re.sub(
        r"(请问|想知道|对于|关于|这个|问题|的|回答|是什么|怎么看|怎么说|的人|群体|看法|观点|有哪些|怎么样|？|\?|。|，|,)",
        " ",
        question,
    )
    return [t.strip() for t in cleaned.split() if len(t.strip()) >= 2]


def ask_persona_query(
    question: str,
    domain: str = "全部",
    persona_keywords: str = "",
    exclude_marketing: bool = True,
    max_emotion: int = 4,
) -> dict:
    rows = load_dataset()
    kw_str = persona_keywords.strip() or " ".join(extract_keywords_from_question(question))

    matched = filter_rows(
        rows, domain=domain, persona=kw_str, exclude_marketing=exclude_marketing, max_emotion=max_emotion
    )
    if not matched:
        matched = filter_rows(
            rows, domain=domain, query=kw_str, exclude_marketing=exclude_marketing, max_emotion=max_emotion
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

    llm_key = os.environ.get("LLM_API_KEY", "")
    llm_base = os.environ.get("LLM_BASE_URL", "")
    llm_model = os.environ.get("LLM_MODEL", "")
    if llm_key and llm_base and llm_model:
        try:
            prompt = (
                f"用户提问：{question}\n"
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
            return {"answer": data["choices"][0]["message"]["content"], "matched_count": len(matched), "used_llm": llm_model, "citations": citations}
        except Exception:
            pass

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

    return {"answer": "\n".join(lines), "matched_count": len(matched), "used_llm": "structured-engine", "citations": citations}


def live_zhihu_search(query: str, count: int = 5) -> dict:
    secret = os.environ.get("ZHIHU_ACCESS_SECRET", "").strip()
    if not secret:
        raise ValueError("服务端未配置 ZHIHU_ACCESS_SECRET 环境变量。")
    params = urllib.parse.urlencode({"Query": query, "Count": min(max(count, 1), 10)})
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
    with urllib.request.urlopen(http_req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("Code") != 0:
        raise RuntimeError(f"知乎接口返回错误: {payload.get('Message')}")
    items = payload.get("Data", {}).get("Items", []) or []
    return {"query": query, "count": len(items), "items": items}
