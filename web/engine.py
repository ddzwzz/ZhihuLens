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
import secrets
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cache_store

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "merged_annotated.jsonl"
DEFAULT_ZHIHU_CLI = os.environ.get(
    "ZHIHU_CLI_PATH",
    r"C:\Users\23534\AppData\Local\ZhihuCLI\current\zhihu-cli.exe",
)

_CACHE: dict[str, Any] = {"mtime": 0.0, "rows": []}
# 运行时动态抓题轻量内存 LRU（上限 40 条，配合 CloudBase PostgreSQL / 本地 JSON 持久化）
_MAX_LIVE_TOPICS = 40
_LIVE_LOCK = threading.RLock()
_LIVE_TOPICS: OrderedDict[str, list[dict]] = OrderedDict()
_LIVE_STANCE_SPECS: dict[str, dict[str, Any]] = {}
_LIVE_LABEL_SOURCES: dict[str, str] = {}
_LIVE_META: dict[str, dict[str, Any]] = {}
# 后台异步全量透视任务池（免疫 CloudBase 60 秒网关超时）
_LIVE_JOBS: dict[str, dict[str, Any]] = {}
_ACTIVE_JOB_BY_KEY: dict[str, str] = {}
# 知乎 OAuth 服务端会话存储（Token 严格留在服务端，浏览器只持随机会话 Cookie）
_OAUTH_SESSIONS: dict[str, dict[str, Any]] = {}
_OAUTH_STATES: dict[str, float] = {}


def _store_live_topic(
    domain_name: str,
    rows: list[dict],
    spec: dict[str, Any],
    label_source: str,
    meta: dict[str, Any] | None = None,
) -> None:
    with _LIVE_LOCK:
        _LIVE_TOPICS[domain_name] = rows
        _LIVE_TOPICS.move_to_end(domain_name)
        _LIVE_STANCE_SPECS[domain_name] = spec
        _LIVE_LABEL_SOURCES[domain_name] = label_source
        if meta is not None:
            _LIVE_META[domain_name] = {**_LIVE_META.get(domain_name, {}), **meta}
        while len(_LIVE_TOPICS) > _MAX_LIVE_TOPICS:
            old_key, _ = _LIVE_TOPICS.popitem(last=False)
            _LIVE_STANCE_SPECS.pop(old_key, None)
            _LIVE_LABEL_SOURCES.pop(old_key, None)
            _LIVE_META.pop(old_key, None)


def _hydrate_from_cached_record(rec: dict, bump_view: bool = False) -> str | None:
    if not rec or not rec.get("rows") or not rec.get("domain"):
        return None
    dom = rec["domain"]
    spec = rec.get("stance_spec") or _infer_live_stance_spec(rec.get("title") or dom)
    meta = {
        "cache_key": rec.get("cache_key", ""),
        "qid": rec.get("qid", ""),
        "question_url": rec.get("question_url", ""),
        "title": rec.get("title", ""),
        "is_complete": bool(rec.get("is_complete", True)),
        "next_offset": int(rec.get("next_offset") or 0),
        "total_hint": int(rec.get("total_hint") or 0),
        "view_count": int(rec.get("view_count") or 1),
        "updated_at": rec.get("updated_at", ""),
        "time_ago": rec.get("time_ago", "近期"),
        "from_cache": True,
    }
    _store_live_topic(dom, rec["rows"], spec, rec.get("label_source") or "社区共享缓存", meta=meta)
    if bump_view and rec.get("cache_key"):
        cache_store.increment_view_async(rec["cache_key"])
    return dom


def _ensure_domain_loaded(domain: str) -> None:
    if not domain or not domain.startswith("实时透视·"):
        return
    with _LIVE_LOCK:
        if domain in _LIVE_TOPICS:
            return
    rec = cache_store.get_by_domain(domain)
    if rec:
        _hydrate_from_cached_record(rec, bump_view=True)


def load_dataset() -> list[dict]:
    if not DATA_PATH.exists():
        base = []
    else:
        mtime = DATA_PATH.stat().st_mtime
        if mtime != _CACHE["mtime"]:
            rows = []
            with DATA_PATH.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
            _CACHE["mtime"] = mtime
            _CACHE["rows"] = rows
        base = _CACHE["rows"]
    with _LIVE_LOCK:
        if not _LIVE_TOPICS:
            return base
        live_rows = [r for grp in _LIVE_TOPICS.values() for r in grp]
    return live_rows + base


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


def clean_author(raw: dict) -> str:
    name = (raw.get("author_name") or "").strip()
    return name if name else "知乎匿名答主"


# 标注来源如实披露：仅「后悔买电车」单题由微调后的学生模型推理标注，其余为 Teacher 大模型标注
STUDENT_LABELED_DOMAINS: dict[str, str] = {
    "单题全景·后悔买电车": "Qwen3-8B LoRA v0.2 学生模型标注",
}


def get_answer_detail(sample_id: str) -> dict:
    """详情抽屉：按需返回单条回答的完整原文、精选评论与全部正交标签。"""
    for row in load_dataset():
        raw = row["raw"]
        if raw.get("sample_id") != sample_id:
            continue
        tags = row["tags"]
        eff = resolve_canonical_stance(row)
        spec = get_stance_spec(raw.get("domain", ""))
        bucket = "pro" if eff in ("明确支持/推荐", "有条件支持") else ("con" if eff in ("明确反对/劝退", "有条件反对/慎选") else "mid")
        return {
            "sample_id": sample_id,
            "domain": raw.get("domain", ""),
            "title": raw.get("title", ""),
            "url": raw.get("url", ""),
            "author_name": clean_author(raw),
            "author_headline": raw.get("author_headline", ""),
            "author_badge_text": raw.get("author_badge_text", ""),
            "vote_up_count": raw.get("vote_up_count", 0),
            "comment_count": raw.get("comment_count", 0),
            "create_date": raw.get("create_date", ""),
            "content_text": raw.get("content_text", ""),
            "top_comments": raw.get("top_comments") or [],
            "display_stance": spec.get("stance_names", {}).get(eff, eff),
            "stance_bucket": bucket,
            "stance_target": spec.get("target", ""),
            "is_pure_emotion": is_pure_emotion(row),
            "tags": tags,
        }
    return {"error": "not_found", "sample_id": sample_id}


def is_pure_emotion(row: dict) -> bool:
    """纯情绪输出：高情绪(>=4)且低信息干货(<=2)——适合在阅读区折叠，但完整保留于统计中。"""
    ca = row["tags"]["content_analysis"]
    return ca.get("emotion_level", 3) >= 4 and ca.get("info_density", 3) <= 2


# 每个单题与领域明确绑定「立场宾语 / 锚定命题」，彻底消除无宾语的“支持/反对”歧义
TOPIC_STANCE_SPECS: dict[str, dict[str, Any]] = {
    "热榜全景·14万戒指争议": {
        "target": "失主应履行 5000 元悬赏尾款约定",
        "pro_label": "支持付尾款 / 谴责失主赖账",
        "pro_short": "支持付尾款",
        "mid_label": "各打五十大板 / 客观复盘 / 跑题",
        "mid_short": "中立/跑题",
        "con_label": "质疑拾得人索酬 / 偏理解失主",
        "con_short": "质疑索酬",
        "stance_names": {
            "明确支持/推荐": "力挺兑现尾款",
            "有条件支持": "有条件认同付尾款",
            "中立权衡/视情况": "各打五十大板",
            "客观陈述/经历分享": "客观复盘",
            "质疑问题前提/转移焦点": "借题发挥/跑题",
            "有条件反对/慎选": "质疑报酬过高",
            "明确反对/劝退": "质疑拾得人动机",
        },
    },
    "单题全景·后悔买电车": {
        "target": "购买新能源汽车（值得买 / 不后悔）",
        "pro_label": "支持买电车 / 不后悔推荐",
        "pro_short": "支持买电车",
        "mid_label": "油电权衡 / 客观用车经历",
        "mid_short": "权衡/经历",
        "con_label": "后悔买电车 / 劝退慎买",
        "con_short": "后悔劝退",
        "stance_names": {
            "明确支持/推荐": "力挺电车/不后悔",
            "有条件支持": "有条件推荐电车",
            "中立权衡/视情况": "油电权衡/看场景",
            "客观陈述/经历分享": "客观用车经历",
            "质疑问题前提/转移焦点": "质疑前提/跑题",
            "有条件反对/慎选": "慎买电车(看条件)",
            "明确反对/劝退": "明确后悔/劝退",
        },
    },
    "超级单题·AI淘汰程序员": {
        "target": "程序员将在 10 年内被 AI 淘汰",
        "pro_label": "认为会被 AI 淘汰 / 大幅替代",
        "pro_short": "会被淘汰",
        "mid_label": "能力分层 / 行业分化观望",
        "mid_short": "分化观望",
        "con_label": "认为不会被淘汰 / 仅改工作形态",
        "con_short": "不会被淘汰",
        "stance_names": {
            "明确支持/推荐": "明确会被AI淘汰",
            "有条件支持": "部分岗位将被替代",
            "中立权衡/视情况": "视层级分化",
            "客观陈述/经历分享": "一线实测经历",
            "质疑问题前提/转移焦点": "质疑命题前提",
            "有条件反对/慎选": "难替代(需转型)",
            "明确反对/劝退": "明确不会被淘汰",
        },
    },
    "经典单题·程序员35岁": {
        "target": "35 岁程序员可顺利突围破局",
        "pro_label": "看好破局出路 / 经验仍值钱",
        "pro_short": "看好破局",
        "mid_label": "客观经历 / 视技术与赛道",
        "mid_short": "经历/视情况",
        "con_label": "警示年龄危机 / 劝退纯卷码农",
        "con_short": "警示危机",
        "stance_names": {
            "明确支持/推荐": "明确看好破局",
            "有条件支持": "有条件可突围",
            "中立权衡/视情况": "视个人赛道",
            "客观陈述/经历分享": "亲历复盘",
            "质疑问题前提/转移焦点": "质疑前提",
            "有条件反对/慎选": "警示高风险",
            "明确反对/劝退": "明确劝退/看空",
        },
    },
    "消费决策": {
        "target": "入手所讨论的消费品（电车 / 家电 / 数码）",
        "pro_label": "推荐购买 / 体验正向",
        "pro_short": "推荐入手",
        "mid_label": "按需求权衡 / 真实实测",
        "mid_short": "看场景/实测",
        "con_label": "劝退避坑 / 慎买拔草",
        "con_short": "劝退避坑",
        "stance_names": {
            "明确支持/推荐": "明确推荐入手",
            "有条件支持": "有条件推荐买",
            "中立权衡/视情况": "看预算场景",
            "客观陈述/经历分享": "客观实测体验",
            "质疑问题前提/转移焦点": "质疑对比前提",
            "有条件反对/慎选": "慎买/防踩坑",
            "明确反对/劝退": "明确劝退拔草",
        },
    },
    "学业就业": {
        "target": "选择读研 / 读博 / 留学深造",
        "pro_label": "推荐深造 / 读研读博值得",
        "pro_short": "推荐深造",
        "mid_label": "看院校专业 / 经历分享",
        "mid_short": "看专业/经历",
        "con_label": "劝退深造 / 建议早就业",
        "con_short": "劝退深造",
        "stance_names": {
            "明确支持/推荐": "明确推荐深造",
            "有条件支持": "有条件值得读",
            "中立权衡/视情况": "看院校专业",
            "客观陈述/经历分享": "亲身经历分享",
            "质疑问题前提/转移焦点": "质疑前提",
            "有条件反对/慎选": "慎选深造",
            "明确反对/劝退": "明确劝退读研博",
        },
    },
    "房产理财": {
        "target": "当前买房或提前还房贷",
        "pro_label": "支持买房 / 赞成提前还贷",
        "pro_short": "支持买/还贷",
        "mid_label": "算账权衡 / 视现金流而定",
        "mid_short": "算账权衡",
        "con_label": "反对买房 / 警示缩水与负债",
        "con_short": "反对/警示风险",
        "stance_names": {
            "明确支持/推荐": "明确支持买/还贷",
            "有条件支持": "有条件支持",
            "中立权衡/视情况": "算账看现金流",
            "客观陈述/经历分享": "客观算账经历",
            "质疑问题前提/转移焦点": "质疑前提",
            "有条件反对/慎选": "慎防负债风险",
            "明确反对/劝退": "明确反对/劝退",
        },
    },
    "职场规划": {
        "target": "采取所讨论的职场路径（裸辞 / 进体制 / 转型）",
        "pro_label": "支持该职场选择",
        "pro_short": "支持该路径",
        "mid_label": "亲历复盘 / 视阶段权衡",
        "mid_short": "经历/权衡",
        "con_label": "劝退该选择 / 警示风险",
        "con_short": "劝退该路径",
        "stance_names": {
            "明确支持/推荐": "明确推荐该路径",
            "有条件支持": "有条件可行",
            "中立权衡/视情况": "视个人阶段",
            "客观陈述/经历分享": "真实职场经历",
            "质疑问题前提/转移焦点": "质疑前提",
            "有条件反对/慎选": "慎选该路径",
            "明确反对/劝退": "明确劝退",
        },
    },
    "科技AI": {
        "target": "看好当前 AI / 机器人落地与投入",
        "pro_label": "看好技术落地 / 值得投入",
        "pro_short": "看好落地",
        "mid_label": "理性实测 / 客观拆解",
        "mid_short": "理性实测",
        "con_label": "质疑泡沫 / 劝退盲目投入",
        "con_short": "质疑泡沫",
        "stance_names": {
            "明确支持/推荐": "明确看好落地",
            "有条件支持": "有条件值得投入",
            "中立权衡/视情况": "看落地场景",
            "客观陈述/经历分享": "技术实测复盘",
            "质疑问题前提/转移焦点": "质疑炒作前提",
            "有条件反对/慎选": "慎防高估风险",
            "明确反对/劝退": "明确看空泡沫",
        },
    },
    "健康生活": {
        "target": "选择该健康或生活方式（近视手术 / 养宠等）",
        "pro_label": "推荐尝试 / 正向体验",
        "pro_short": "推荐尝试",
        "mid_label": "客观科普 / 视体质预算",
        "mid_short": "看体质/科普",
        "con_label": "劝退警示 / 提示后遗症与成本",
        "con_short": "劝退警示",
        "stance_names": {
            "明确支持/推荐": "明确推荐体验",
            "有条件支持": "有条件适合做",
            "中立权衡/视情况": "看个人体质",
            "客观陈述/经历分享": "亲身恢复记录",
            "质疑问题前提/转移焦点": "质疑前提",
            "有条件反对/慎选": "慎做/看风险",
            "明确反对/劝退": "明确劝退避雷",
        },
    },
    "情感家庭": {
        "target": "步入婚姻或生育选择",
        "pro_label": "认同值得 / 正向体验",
        "pro_short": "认同值得",
        "mid_label": "视伴侣条件权衡 / 经历",
        "mid_short": "看伴侣/经历",
        "con_label": "后悔警示 / 劝退冲动婚育",
        "con_short": "后悔劝退",
        "stance_names": {
            "明确支持/推荐": "明确认同值得",
            "有条件支持": "遇对人值得",
            "中立权衡/视情况": "视伴侣条件",
            "客观陈述/经历分享": "真实婚姻经历",
            "质疑问题前提/转移焦点": "质疑前提",
            "有条件反对/慎选": "慎婚/多考察",
            "明确反对/劝退": "明确后悔劝退",
        },
    },
    "行业争议": {
        "target": "认可该行业模式或政策（预制菜 / 网约车 / 创业）",
        "pro_label": "认可支持该行业模式",
        "pro_short": "认可模式",
        "mid_label": "客观拆解 / 视合规与成本",
        "mid_short": "客观拆解",
        "con_label": "反对质疑 / 揭露内幕风险",
        "con_short": "反对揭露",
        "stance_names": {
            "明确支持/推荐": "明确支持模式",
            "有条件支持": "合规前提下认可",
            "中立权衡/视情况": "视合规与成本",
            "客观陈述/经历分享": "行业一线复盘",
            "质疑问题前提/转移焦点": "质疑讨论前提",
            "有条件反对/慎选": "警示隐性风险",
            "明确反对/劝退": "明确反对劝退",
        },
    },
    "数码硬件": {
        "target": "入手或升级该数码硬件产品（显卡 / 手机 / 笔记本 / 外设）",
        "pro_label": "推荐入手 / 体验正向",
        "pro_short": "推荐入手",
        "mid_label": "看预算配置 / 客观实测",
        "mid_short": "看需求/实测",
        "con_label": "劝退拔草 / 警示溢价翻车",
        "con_short": "劝退避坑",
        "stance_names": {
            "明确支持/推荐": "明确推荐入手",
            "有条件支持": "有条件值得买",
            "中立权衡/视情况": "看预算需求",
            "客观陈述/经历分享": "实测体验复盘",
            "质疑问题前提/转移焦点": "质疑对比前提",
            "有条件反对/慎选": "慎买/等降价",
            "明确反对/劝退": "明确劝退拔草",
        },
    },
    "汽车智驾": {
        "target": "选购该车型或信任高阶智驾方案",
        "pro_label": "推荐购车 / 看好智驾体验",
        "pro_short": "推荐/看好",
        "mid_label": "视路况场景 / 客观实测",
        "mid_short": "看场景/实测",
        "con_label": "劝退慎买 / 警示安全与成本",
        "con_short": "劝退/警示风险",
        "stance_names": {
            "明确支持/推荐": "明确推荐/看好",
            "有条件支持": "有条件推荐",
            "中立权衡/视情况": "看用车场景",
            "客观陈述/经历分享": "真实车主实测",
            "质疑问题前提/转移焦点": "质疑宣传前提",
            "有条件反对/慎选": "慎买/防踩坑",
            "明确反对/劝退": "明确劝退/看空",
        },
    },
    "家居装修": {
        "target": "采用该装修方案或家电配置",
        "pro_label": "推荐采纳 / 实用真香",
        "pro_short": "推荐采纳",
        "mid_label": "看户型预算 / 施工复盘",
        "mid_short": "看户型/复盘",
        "con_label": "劝退避雷 / 警示智商税与返工",
        "con_short": "劝退避雷",
        "stance_names": {
            "明确支持/推荐": "明确推荐做",
            "有条件支持": "满足条件可做",
            "中立权衡/视情况": "看户型预算",
            "客观陈述/经历分享": "真实装修复盘",
            "质疑问题前提/转移焦点": "质疑前提",
            "有条件反对/慎选": "慎装/防增项",
            "明确反对/劝退": "明确劝退避雷",
        },
    },
    "医疗健康": {
        "target": "采用该诊疗方式 / 体检或健康干预方案",
        "pro_label": "推荐规范采纳 / 正向改善",
        "pro_short": "推荐采纳",
        "mid_label": "客观科普 / 视体质遵医嘱",
        "mid_short": "科普/遵医嘱",
        "con_label": "劝退慎做 / 警示副作用与智商税",
        "con_short": "劝退/警示风险",
        "stance_names": {
            "明确支持/推荐": "明确推荐",
            "有条件支持": "适应症下可行",
            "中立权衡/视情况": "视体质遵医嘱",
            "客观陈述/经历分享": "诊疗/科普记录",
            "质疑问题前提/转移焦点": "质疑伪科学前提",
            "有条件反对/慎选": "慎选/看风险",
            "明确反对/劝退": "明确劝退避坑",
        },
    },
    "金融保险": {
        "target": "配置该金融产品 / 保险或理财策略",
        "pro_label": "推荐配置 / 认可策略价值",
        "pro_short": "推荐配置",
        "mid_label": "算账权衡 / 视家庭风险敞口",
        "mid_short": "算账/视情况",
        "con_label": "劝退避坑 / 警示条款与亏损风险",
        "con_short": "劝退避坑",
        "stance_names": {
            "明确支持/推荐": "明确推荐配置",
            "有条件支持": "看条款可配",
            "中立权衡/视情况": "算账看敞口",
            "客观陈述/经历分享": "客观拆解/理赔",
            "质疑问题前提/转移焦点": "质疑话术前提",
            "有条件反对/慎选": "慎选/防坑",
            "明确反对/劝退": "明确劝退避坑",
        },
    },
    "职场考编": {
        "target": "选择考公考编 / 跳槽或该职场路线",
        "pro_label": "支持该路线 / 值得冲刺",
        "pro_short": "支持该路线",
        "mid_label": "看地区岗位 / 亲历复盘",
        "mid_short": "看岗位/复盘",
        "con_label": "劝退该路线 / 警示内卷与机会成本",
        "con_short": "劝退/警示成本",
        "stance_names": {
            "明确支持/推荐": "明确推荐",
            "有条件支持": "看岗位可行",
            "中立权衡/视情况": "看个人阶段",
            "客观陈述/经历分享": "一线职场经历",
            "质疑问题前提/转移焦点": "质疑前提",
            "有条件反对/慎选": "慎选该路线",
            "明确反对/劝退": "明确劝退",
        },
    },
}

DEFAULT_STANCE_SPEC: dict[str, Any] = {
    "target": "各问题核心讨论选项或命题",
    "pro_label": "支持 / 推荐目标选项",
    "pro_short": "支持目标选项",
    "mid_label": "中立权衡 / 客观经历 / 质疑前提",
    "mid_short": "中立/经历",
    "con_label": "反对 / 劝退目标选项",
    "con_short": "反对目标选项",
    "stance_names": {
        "明确支持/推荐": "明确支持目标项",
        "有条件支持": "有条件支持目标项",
        "中立权衡/视情况": "中立权衡",
        "客观陈述/经历分享": "客观经历",
        "质疑问题前提/转移焦点": "质疑前提/跑题",
        "有条件反对/慎选": "有条件反对/慎选",
        "明确反对/劝退": "明确反对/劝退",
    },
}


def get_stance_spec(domain: str) -> dict[str, Any]:
    _ensure_domain_loaded(domain)
    with _LIVE_LOCK:
        if domain in _LIVE_STANCE_SPECS:
            return _LIVE_STANCE_SPECS[domain]
    return TOPIC_STANCE_SPECS.get(domain, DEFAULT_STANCE_SPEC)


def resolve_canonical_stance(row: dict) -> str:
    """
    将立场统一锚定到话题标准宾语：
    特别修正「热榜全景·14万戒指争议」早期标注因开放题干无宾语产生的极性漂移——
    统一以「失主应履行5000元悬赏尾款约定」为宾语，使“挺拾得人”与“斥失主赖账”归一到同一侧，
    仅将真正质疑拾得人动机/认为报酬过高的回答保留在反对侧。
    """
    raw_st = row["tags"]["content_analysis"]["stance"]
    dom = row["raw"].get("domain", "")
    if dom == "热榜全景·14万戒指争议" and raw_st in ("明确反对/劝退", "有条件反对/慎选"):
        ca = row["tags"]["content_analysis"]
        summary = ca.get("one_line_summary", "")
        claims_txt = " ".join(c.get("claim", "") for c in ca.get("atomic_claims", []))
        blob = summary + " " + claims_txt
        anti_finder_cues = (
            "报酬过高", "极可能一度想侵吞", "拾得人太贪", "质疑拾得人索酬",
            "不好意思再要报酬", "看风向", "天上掉馅饼", "索酬的正当性",
        )
        if any(cue in blob for cue in anti_finder_cues):
            return raw_st
        if "分情形劝人别捡" in summary:
            return "中立权衡/视情况"
        # 其余标为“反对”的实为「反对失主拒付/谴责赖账」，在锚定命题「失主应履行5000元尾款约定」下属于支持侧
        return "明确支持/推荐"
    return raw_st


def get_meta() -> dict:
    rows = load_dataset()
    domain_counts = Counter(r["raw"].get("domain", "其他") for r in rows)
    topics_by_domain: dict[str, list[str]] = defaultdict(list)
    titles_by_domain: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        d = r["raw"].get("domain", "其他")
        q = (r["raw"].get("query") or "").strip()
        t = (r["raw"].get("title") or "").strip()
        if q and q not in topics_by_domain[d]:
            topics_by_domain[d].append(q)
        if t:
            titles_by_domain[d][t] += 1

    domains_list = []
    for k, v in domain_counts.items():
        is_single = ("单题" in k) or ("全景" in k)
        if k.startswith("实时透视·") and topics_by_domain[k]:
            top_title = topics_by_domain[k][0]
        else:
            top_title = titles_by_domain[k].most_common(1)[0][0] if titles_by_domain[k] else (topics_by_domain[k][0] if topics_by_domain[k] else k)
        domains_list.append({
            "name": k,
            "count": v,
            "is_single": is_single or k.startswith("实时透视·"),
            "is_live": k.startswith("实时透视·"),
            "question_title": top_title,
            "label_source": _LIVE_LABEL_SOURCES.get(k, STUDENT_LABELED_DOMAINS.get(k, "Teacher 大模型标注")),
            "topics": topics_by_domain[k],
        })

    # 优先顺序：实时刚抓取的单题 > 有体量的单问题全景 (>=15条) > 多领域全景 > 极少量试水样本
    domains_list.sort(
        key=lambda d: (
            3 if d.get("is_live") else (2 if (d["is_single"] and d["count"] >= 15) else (1 if d["count"] >= 10 else 0)),
            d["count"],
        ),
        reverse=True,
    )

    shared_topics = cache_store.list_summaries(limit=30, min_items=5)

    return {
        "total_samples": len(rows),
        "domains": domains_list,
        "shared_topics": shared_topics,
        "engines": {
            "zhihu_live_api": bool(os.environ.get("ZHIHU_ACCESS_SECRET")),
            "llm_endpoint": os.environ.get("LLM_MODEL", "结构化极速引擎"),
            "llm_configured": bool(os.environ.get("LLM_API_KEY")),
            "cache_backend": cache_store.backend_name(),
        },
    }


def analyze_data(
    domain: str = "消费决策",
    query: str = "",
    persona: str = "",
    hide_pure_emotion: bool = False,
    exclude_marketing: bool = False,
    exclude_ai_slop: bool = False,
    max_emotion: int = 5,
    min_density: int = 1,
    only_comment_signal: bool = False,
    session_id: str = "",
) -> dict:
    _ensure_domain_loaded(domain)
    all_rows = load_dataset()
    # 1) 全集范围（用于对比手动硬筛选掉的条数）
    base_scope = filter_rows(all_rows, domain=domain, query=query, persona=persona)
    # 2) 统计全量层（stats_rows）：始终保留纯情绪内容，确保对抗光谱与群体统计不失真
    stats_rows = filter_rows(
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

    # 3) 阅读展示层（reading_rows）：开启「折叠纯情绪」时仅隐藏纯情绪输出(情绪>=4且干货<=2)，
    #    保留所有带情绪的高干货好回答(情绪>=4且干货>=3)与优质测评/分析，且纯情绪完整计入上方统计！
    pure_emo_in_stats = [r for r in stats_rows if is_pure_emotion(r)]
    if hide_pure_emotion:
        reading_rows = [r for r in stats_rows if not is_pure_emotion(r)]
        folded_pure_rows = pure_emo_in_stats
    else:
        reading_rows = stats_rows
        folded_pure_rows = []

    stats_ids = {r["raw"]["sample_id"] for r in stats_rows}
    hard_filtered_out = [r for r in base_scope if r["raw"]["sample_id"] not in stats_ids]
    filtered_out = folded_pure_rows + hard_filtered_out

    filtered_marketing = sum(
        1 for r in hard_filtered_out
        if r["tags"]["author_profile"]["role_type"] == "自媒体/测评/营销号"
        or r["tags"]["author_profile"]["interest_bias"] == "利益相关/软文引流嫌疑"
    )
    filtered_ai_slop = sum(
        1 for r in hard_filtered_out
        if r["tags"]["content_analysis"]["content_authenticity"] in ("疑似AI生成水文", "模板化/参数搬运/软文感")
    )
    filtered_emotional = len(folded_pure_rows) + sum(
        1 for r in hard_filtered_out
        if r["tags"]["content_analysis"]["emotion_level"] >= 4
    )
    saved_chars = sum(len(r["raw"].get("content_text", "")) for r in filtered_out)
    saved_minutes = max(1, round(saved_chars / 450)) if filtered_out else 0

    # 从当前领域样本中动态聚合高频「人群胶囊」与精炼「话题自适应动态分面轴」
    chip_counter = Counter()
    facet_map: dict[str, Counter] = defaultdict(Counter)
    for r in base_scope:
        for t in r["tags"]["persona_query_index"].get("searchable_tags", [])[:6]:
            t_clean = (t or "").strip()
            if 2 <= len(t_clean) <= 9:
                chip_counter[t_clean] += 1
        for f in r["tags"]["author_profile"].get("topic_facets", []):
            raw_axis = f.get("axis")
            raw_val = f.get("value")
            axis = ("/".join(map(str, raw_axis)) if isinstance(raw_axis, list) else str(raw_axis or "")).strip()
            val = ("/".join(map(str, raw_val)) if isinstance(raw_val, list) else str(raw_val or "")).strip()
            if axis and val and 2 <= len(val) <= 16:
                facet_map[axis][val] += 1

    persona_chips = [{"tag": tag, "count": cnt} for tag, cnt in chip_counter.most_common(14)]
    dynamic_facets = []
    # 首行固定提供高命中率的精炼人群/特征标签，确保任意话题都有极简可点选的高频胶囊
    top_chips = [c for c in persona_chips if c["count"] >= 2][:8] or persona_chips[:8]
    if top_chips:
        dynamic_facets.append({
            "axis": "高频人群特征",
            "total": sum(c["count"] for c in top_chips),
            "values": [{"value": c["tag"], "count": c["count"]} for c in top_chips],
        })

    # 聚合最精炼、信息量最高的 3 组话题自适应分面轴（过滤满屏长句 1 次标签）
    for axis, val_counter in sorted(
        facet_map.items(),
        key=lambda kv: (
            sum(c for v, c in kv[1].items() if c >= 2 or len(v) <= 11),
            sum(1 for v, c in kv[1].items() if c >= 2),
        ),
        reverse=True,
    ):
        if len(dynamic_facets) >= 4:
            break
        curated = [
            {"value": v, "count": c}
            for v, c in val_counter.most_common(12)
            if (c >= 2 and len(v) <= 14) or len(v) <= 11
        ][:7]
        if len(curated) >= 2:
            dynamic_facets.append({
                "axis": axis,
                "total": sum(x["count"] for x in curated),
                "values": curated,
            })

    stance_dist = Counter()
    role_dist = Counter()
    comment_dist = Counter()
    matrix_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    claims_by_aspect: dict[str, list[dict]] = defaultdict(list)
    conditions_by_aspect: dict[str, list[str]] = defaultdict(list)
    comment_alerts: list[dict] = []
    cards: list[dict] = []

    # 立场三极归类（供丝滑渐变条状对抗图：均锚定当前话题的显式宾语）
    stance_spec = get_stance_spec(domain)
    stance_name_map = stance_spec.get("stance_names", {})

    def stance_bucket(st: str) -> str:
        if st in ("明确支持/推荐", "有条件支持"):
            return "pro"
        if st in ("明确反对/劝退", "有条件反对/慎选"):
            return "con"
        return "mid"

    def format_stance(row: dict, eff_st: str) -> str:
        row_spec = get_stance_spec(row["raw"].get("domain", domain))
        return row_spec.get("stance_names", {}).get(eff_st, stance_name_map.get(eff_st, eff_st))

    overall_bar = {"pro": 0, "mid": 0, "con": 0}
    pure_emo_bar = {"pro": 0, "mid": 0, "con": 0}
    role_bars_raw: dict[str, dict[str, int]] = defaultdict(lambda: {"pro": 0, "mid": 0, "con": 0})
    length_bars_raw: dict[str, dict[str, int]] = {
        "短回答 (<350字)": {"pro": 0, "mid": 0, "con": 0, "emo_sum": 0},
        "中篇回答 (350-900字)": {"pro": 0, "mid": 0, "con": 0, "emo_sum": 0},
        "长深度回答 (>900字)": {"pro": 0, "mid": 0, "con": 0, "emo_sum": 0},
    }

    # 第一层：基于 stats_rows 完成全量统计（纯情绪内容始终计入统计，立场统一锚定宾语）
    for row in stats_rows:
        raw, tags = row["raw"], row["tags"]
        ap = tags["author_profile"]
        ca = tags["content_analysis"]
        cc = tags["comment_crosscheck"]

        role = ap["role_type"]
        stance = resolve_canonical_stance(row)
        stance_dist[stance] += 1
        role_dist[role] += 1
        comment_dist[cc["comment_signal"]] += 1
        matrix_counts[role][stance] += 1

        bk = stance_bucket(stance)
        overall_bar[bk] += 1
        if is_pure_emotion(row):
            pure_emo_bar[bk] += 1
        role_bars_raw[role][bk] += 1
        text_len = len(raw.get("content_text", ""))
        l_key = "短回答 (<350字)" if text_len < 350 else ("中篇回答 (350-900字)" if text_len <= 900 else "长深度回答 (>900字)")
        length_bars_raw[l_key][bk] += 1
        length_bars_raw[l_key]["emo_sum"] += ca["emotion_level"]

    # 第二层：基于 reading_rows 构建阅读区（切面简并、评论区预警、原回答证据池）
    for row in reading_rows:
        raw, tags = row["raw"], row["tags"]
        ap = tags["author_profile"]
        ca = tags["content_analysis"]
        cc = tags["comment_crosscheck"]
        pqi = tags["persona_query_index"]
        text_len = len(raw.get("content_text", ""))
        author_disp = clean_author(raw)
        eff_st = resolve_canonical_stance(row)
        eff_bk = stance_bucket(eff_st)
        disp_st = format_stance(row, eff_st)
        for c in ca.get("atomic_claims", []):
            claims_by_aspect[c["aspect"]].append({
                "sample_id": raw["sample_id"],
                "claim": c["claim"],
                "polarity": c["polarity"],
                "stance_bucket": eff_bk,
                "author": author_disp,
                "persona_label": pqi["persona_label"],
                "role": ap["role_type"].split("/")[0],
                "url": raw["url"],
            })
            for cond in ca.get("conditions", [])[:2]:
                if cond not in conditions_by_aspect[c["aspect"]]:
                    conditions_by_aspect[c["aspect"]].append(cond)

        if cc.get("comment_delta"):
            comment_alerts.append({
                "sample_id": raw["sample_id"],
                "title": raw["title"],
                "author": author_disp,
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
            "author_name": author_disp,
            "author_headline": raw["author_headline"],
            "author_badge_text": raw["author_badge_text"],
            "vote_up_count": raw["vote_up_count"],
            "comment_count": raw["comment_count"],
            "text_len": text_len,
            "is_pure_emotion": is_pure_emotion(row),
            "display_stance": disp_st,
            "stance_bucket": stance_bucket(eff_st),
            "create_date": raw["create_date"],
            "edit_date": raw["edit_date"],
            "persona_label": pqi["persona_label"],
            "searchable_tags": pqi["searchable_tags"],
            "author_profile": ap,
            "content_analysis": ca,
            "comment_crosscheck": cc,
        })

    merged_claims = []
    for aspect, items in sorted(claims_by_aspect.items(), key=lambda x: len(x[1]), reverse=True)[:12]:
        # 严格按回答锚定宾语后的 canonical stance_bucket 划分正反阵营，杜绝“正/负”极性与宾语错位
        pro_items = [x for x in items if x.get("stance_bucket") == "pro"]
        con_items = [x for x in items if x.get("stance_bucket") == "con"]
        mid_items = [x for x in items if x.get("stance_bucket") not in ("pro", "con")]
        merged_claims.append({
            "aspect": aspect,
            "count": len(items),
            "pro": len(pro_items),
            "mid": len(mid_items),
            "con": len(con_items),
            "conditions": conditions_by_aspect[aspect][:4],
            "claims": items[:10],
            "pro_claims": pro_items[:3],
            "con_claims": con_items[:3],
            "mid_claims": mid_items[:2],
        })

    # 代表性短/长回答声音脉冲（跟随阅读展示层，折叠纯情绪时展示有实质观点的短评脉冲）
    voice_pulses = []
    seen_pulse_ids = set()
    high_den_sorted = sorted(reading_rows, key=lambda r: (r["tags"]["content_analysis"]["info_density"], r["raw"].get("vote_up_count", 0)), reverse=True)
    high_emo_short = sorted(
        [r for r in reading_rows if len(r["raw"].get("content_text", "")) < 350],
        key=lambda r: (r["tags"]["content_analysis"]["emotion_level"], r["tags"]["content_analysis"]["info_density"]),
        reverse=True,
    )
    short_pulse_label = "精炼短评视角" if hide_pure_emotion else "短评情绪脉冲"
    for bucket_label, src_list, cap in [("深度代表", high_den_sorted, 3), (short_pulse_label, high_emo_short, 3)]:
        cnt = 0
        for r in src_list:
            sid = r["raw"]["sample_id"]
            if sid in seen_pulse_ids:
                continue
            seen_pulse_ids.add(sid)
            eff_p = resolve_canonical_stance(r)
            voice_pulses.append({
                "kind": bucket_label,
                "sample_id": sid,
                "author": clean_author(r["raw"]),
                "persona_label": r["tags"]["persona_query_index"]["persona_label"],
                "role": r["tags"]["author_profile"]["role_type"].split("/")[0],
                "stance": format_stance(r, eff_p),
                "emotion": r["tags"]["content_analysis"]["emotion_level"],
                "density": r["tags"]["content_analysis"]["info_density"],
                "summary": r["tags"]["content_analysis"]["one_line_summary"],
                "url": r["raw"]["url"],
            })
            cnt += 1
            if cnt >= cap:
                break

    # 根据当前话题动态生成 3 个高价值「问透这类人」建议（跳过身份不明/自媒体与过长词）
    prefer_roles = [
        r.split("/")[0]
        for r, _ in role_dist.most_common()
        if r.split("/")[0] not in ("身份不明", "自媒体")
    ]
    if not prefer_roles:
        prefer_roles = [r.split("/")[0] for r, _ in role_dist.most_common(2)]
    short_tags = [
        c["tag"] for c in persona_chips
        if 2 <= len(c["tag"]) <= 8 and c["tag"] not in prefer_roles
    ]
    quick_questions = []
    if prefer_roles:
        quick_questions.append({"label": f"{prefer_roles[0]}怎么看这个问题？", "kw": prefer_roles[0]})
    if len(prefer_roles) > 1:
        quick_questions.append({"label": f"{prefer_roles[1]}的核心分歧是什么？", "kw": prefer_roles[1]})
    if short_tags:
        quick_questions.append({"label": f"「{short_tags[0]}」视角下有哪些共识？", "kw": short_tags[0]})
    elif len(prefer_roles) > 2:
        quick_questions.append({"label": f"{prefer_roles[2]}有哪些避坑提醒？", "kw": prefer_roles[2]})

    short_total = sum(1 for r in stats_rows if len(r["raw"].get("content_text", "")) < 350)
    high_den_total = sum(1 for r in stats_rows if r["tags"]["content_analysis"]["info_density"] >= 4)
    pure_emo_total = len(pure_emo_in_stats)
    passionate_good_total = sum(
        1 for r in stats_rows
        if r["tags"]["content_analysis"]["emotion_level"] >= 4
        and r["tags"]["content_analysis"]["info_density"] >= 3
    )
    hero_kpis = {
        "total_stats": len(stats_rows),
        "total_reading": len(reading_rows),
        "total_matched": len(reading_rows),
        "total_in_scope": len(base_scope),
        "short_count": short_total,
        "short_pct": round(short_total / len(stats_rows) * 100, 1) if stats_rows else 0.0,
        "high_density_count": high_den_total,
        "pure_emotion_count": pure_emo_total,
        "pure_emotion_pct": round(pure_emo_total / len(stats_rows) * 100, 1) if stats_rows else 0.0,
        "passionate_good_count": passionate_good_total,
    }
    all_stances = list(stance_dist.keys())
    matrix = {
        "stances": all_stances,
        "rows": [
            {"role": role, "total": role_dist[role], "cells": [matrix_counts[role].get(st, 0) for st in all_stances]}
            for role, _ in role_dist.most_common()
        ],
    }

    folded_ids = {r["raw"]["sample_id"] for r in folded_pure_rows}
    filtered_preview = []
    for r in filtered_out[:25]:
        eff_f = resolve_canonical_stance(r)
        filtered_preview.append({
            "sample_id": r["raw"]["sample_id"],
            "title": r["raw"]["title"],
            "author": clean_author(r["raw"]),
            "persona_label": r["tags"]["persona_query_index"]["persona_label"],
            "role": r["tags"]["author_profile"]["role_type"],
            "stance": format_stance(r, eff_f),
            "summary": r["tags"]["content_analysis"]["one_line_summary"],
            "interest_bias": r["tags"]["author_profile"]["interest_bias"],
            "authenticity": r["tags"]["content_analysis"]["content_authenticity"],
            "emotion": r["tags"]["content_analysis"]["emotion_level"],
            "density": r["tags"]["content_analysis"]["info_density"],
            "comment_delta": r["tags"]["comment_crosscheck"]["comment_delta"],
            "counted_in_stats": r["raw"]["sample_id"] in folded_ids,
            "url": r["raw"]["url"],
        })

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

    total_stats_safe = max(1, len(stats_rows))
    role_confrontation = []
    for role, cnt in role_dist.most_common(6):
        share_pct = round(cnt / total_stats_safe * 100, 1)
        b = to_bar(role.split("/")[0], role_bars_raw[role])
        b["share_pct"] = share_pct
        role_confrontation.append(b)

    # 自动计算「群体认知反差雷达」：找出样本量>=5的具名群体中，对锚定命题立场差距最大的一组
    contrast_radar = None
    eligible_roles = [r for r in role_confrontation if r["total"] >= 5 and r["label"] != "身份不明"]
    if len(eligible_roles) >= 2:
        best = None
        for metric_key, metric_lbl, bucket_name in [
            ("pro_pct", stance_spec["pro_short"], "pro"),
            ("con_pct", stance_spec["con_short"], "con"),
        ]:
            s_roles = sorted(eligible_roles, key=lambda x: x[metric_key], reverse=True)
            hi, lo = s_roles[0], s_roles[-1]
            gap = round(hi[metric_key] - lo[metric_key], 1)
            if gap >= 12.0 and (best is None or gap > best["gap"]):
                best = {
                    "high_role": hi["label"],
                    "high_pct": hi[metric_key],
                    "high_total": hi["total"],
                    "low_role": lo["label"],
                    "low_pct": lo[metric_key],
                    "low_total": lo["total"],
                    "gap": gap,
                    "metric_label": metric_lbl,
                    "bucket": bucket_name,
                }
        contrast_radar = best

    # 4) 高赞偏差体检（全量发声口径 vs 高赞加权口径）
    vote_weighted = None
    voted_rows = [r for r in stats_rows if (r["raw"].get("vote_up_count") or 0) > 0]
    total_votes = sum(r["raw"].get("vote_up_count") or 0 for r in voted_rows)
    if len(voted_rows) >= 10 and total_votes >= 100:
        w_counts = {"pro": 0, "mid": 0, "con": 0}
        for r in voted_rows:
            bk = stance_bucket(resolve_canonical_stance(r))
            w_counts[bk] += int(r["raw"].get("vote_up_count") or 0)
        w_bar = to_bar("高赞加权口径", w_counts)
        overall_tmp = to_bar("全量", overall_bar)
        pro_delta = round(w_bar["pro_pct"] - overall_tmp["pro_pct"], 1)
        mid_delta = round(w_bar["mid_pct"] - overall_tmp["mid_pct"], 1)
        con_delta = round(w_bar["con_pct"] - overall_tmp["con_pct"], 1)
        top_delta, top_lbl = max(
            [
                (pro_delta, stance_spec["pro_short"]),
                (con_delta, stance_spec["con_short"]),
                (mid_delta, stance_spec["mid_short"]),
            ],
            key=lambda x: x[0],
        )
        bias_gap = max(abs(pro_delta), abs(con_delta), abs(mid_delta))
        bias_desc = (
            f"高赞更偏向「{top_lbl}」（+{top_delta:.1f}%）"
            if top_delta >= 6.0
            else "高赞与全量发声基本一致"
        )
        vote_weighted = {
            **w_bar,
            "voted_count": len(voted_rows),
            "total_votes": total_votes,
            "pro_delta": pro_delta,
            "mid_delta": mid_delta,
            "con_delta": con_delta,
            "bias_gap": round(bias_gap, 1),
            "significant": top_delta >= 8.0,
            "bias_desc": bias_desc,
        }

    # 5) 立场随时间演化（按年份聚合，自动合并极少早期年份，至少 2 个时段才启用）
    year_raw: dict[str, dict[str, int]] = defaultdict(lambda: {"pro": 0, "mid": 0, "con": 0})
    for r in stats_rows:
        cd = (r["raw"].get("create_date") or "").strip()
        if len(cd) >= 4 and cd[:4].isdigit():
            yr = cd[:4]
            bk = stance_bucket(resolve_canonical_stance(r))
            year_raw[yr][bk] += 1
    by_time = []
    if len(year_raw) >= 2:
        sorted_yrs = sorted(year_raw.keys())
        buckets_ordered: list[tuple[str, dict[str, int]]] = []
        early_acc = {"pro": 0, "mid": 0, "con": 0}
        early_yrs = []
        for yr in sorted_yrs:
            cnt = sum(year_raw[yr].values())
            if yr < "2024" and cnt < 5:
                for k in ("pro", "mid", "con"):
                    early_acc[k] += year_raw[yr][k]
                early_yrs.append(yr)
            else:
                buckets_ordered.append((f"{yr}年", year_raw[yr]))
        if early_yrs and sum(early_acc.values()) > 0:
            lbl = f"{early_yrs[-1]}年及以前" if len(early_yrs) > 1 else f"{early_yrs[0]}年"
            buckets_ordered.insert(0, (lbl, early_acc))
        if len(buckets_ordered) >= 2:
            dated_total = sum(sum(d.values()) for _, d in buckets_ordered)
            for lbl, d in buckets_ordered:
                tot = sum(d.values())
                b = to_bar(lbl, d, extra=f"占带时间戳样本 {round(tot / max(1, dated_total) * 100, 1)}%")
                b["share_pct"] = round(tot / max(1, dated_total) * 100, 1)
                by_time.append(b)

    # 6) 条件导航器预设维度（复用角色 + 高频分面/人群特征，保证交集匹配率）
    decision_conditions = []
    role_opts = [
        {"value": r["label"], "count": r["total"]}
        for r in role_confrontation
        if r["label"] != "身份不明" and r["total"] >= 2
    ][:5]
    role_set = {x["value"] for x in role_opts}
    if role_opts:
        decision_conditions.append({"axis": "回答者身份", "values": role_opts})
    for f in dynamic_facets:
        if len(decision_conditions) >= 3:
            break
        if f["axis"] == "高频人群特征" and len(dynamic_facets) > 2:
            continue
        vals = [v for v in f["values"] if 2 <= len(v["value"]) <= 10 and v["count"] >= 2 and v["value"] not in role_set][:6]
        if len(vals) >= 2:
            decision_conditions.append({"axis": f["axis"], "values": vals})
    if len(decision_conditions) < 3:
        skip_meta = {"低互动", "无实证", "参数搬运", "高情绪", "纯情绪", "水文", "广告", "引流"}
        chip_opts = [
            {"value": c["tag"], "count": c["count"]}
            for c in persona_chips
            if 2 <= len(c["tag"]) <= 8 and c["count"] >= 3 and c["tag"] not in role_set and c["tag"] not in skip_meta
        ][:6]
        if len(chip_opts) >= 2:
            decision_conditions.append({"axis": "细分画像特征", "values": chip_opts})

    # 7) 知乎 OAuth「我关注的人怎么看」（含真实 OAuth 关注列表交集 + 演示预览态）
    following_circle = compute_following_circle(stats_rows, session_id, stance_spec, overall_bar, to_bar, stance_bucket)

    length_confrontation = []
    for lk, ld in length_bars_raw.items():
        tot = ld["pro"] + ld["mid"] + ld["con"]
        avg_emo = round(ld["emo_sum"] / tot, 1) if tot else 0
        b = to_bar(lk, ld, extra=f"平均情绪 {avg_emo}/5")
        b["avg_emotion"] = avg_emo
        b["share_pct"] = round(tot / total_stats_safe * 100, 1)
        length_confrontation.append(b)

    pure_emo_bar_obj = to_bar("纯情绪发声", pure_emo_bar)
    pure_emotion_stats = {
        "total_in_stats": pure_emo_total,
        "pct_in_stats": round(pure_emo_total / len(stats_rows) * 100, 1) if stats_rows else 0.0,
        "folded_count": len(folded_pure_rows),
        "hide_pure_emotion": hide_pure_emotion,
        "passionate_good_kept": passionate_good_total,
        "stance_bar": pure_emo_bar_obj,
    }

    canonical_stances = [
        ("明确支持/推荐", "pro"),
        ("有条件支持", "pro"),
        ("中立权衡/视情况", "mid"),
        ("客观陈述/经历分享", "mid"),
        ("质疑问题前提/转移焦点", "mid"),
        ("有条件反对/慎选", "con"),
        ("明确反对/劝退", "con"),
    ]
    stance_breakdown = [
        {
            "stance": st,
            "short": stance_name_map.get(st, st),
            "bucket": bk,
            "count": stance_dist.get(st, 0),
        }
        for st, bk in canonical_stances
        if stance_dist.get(st, 0) > 0
    ]

    # 小话题全景概览摘要 & 自适应题型识别（debate 正反争议 / compare 对比选型 / open_explore 开放归因）
    top_aspects = [g["aspect"] for g in merged_claims[:4]]
    top_roles = [f"{r.split('/')[0]}({c}人)" for r, c in role_dist.most_common(3)]
    warn_cnt = sum(1 for a in comment_alerts if a["credibility"] == "提示核查/降权")
    good_cnt = sum(1 for a in comment_alerts if a["credibility"] == "增强可信")
    overall_b = to_bar("全量回答总对抗", overall_bar)

    # 聚合 Top 5 核心归因/讨论流派（过滤「问题回应/核心观点/资产选择」等空洞元词，零额外大模型消耗）
    _hollow_aspects = {
        "", "核心观点", "其他", "问题回应", "总体评价", "综合观点", "整体观点",
        "个人观点", "立场判断", "现象描述", "基本看法", "回复", "回应", "结论",
        "总结", "总体看法", "综合评价", "核心结论", "一般看法", "直接回应",
        "论证依据", "推荐理由", "选择逻辑", "评判标准", "评价标准", "分类标准",
        "选购建议", "投资建议", "决策建议", "资产定义", "资产选择", "资产标的",
        "资产类别", "资产类型", "标的推荐", "选项分析", "选择标准",
    }
    _meta_suffixes = ("定义", "选择", "标的", "类别", "类型", "依据", "理由", "标准", "回应", "评价", "观点")

    def _is_hollow_aspect(name: str) -> bool:
        s = (name or "").strip()
        if not s or s in _hollow_aspects:
            return True
        if len(s) <= 5 and s.endswith(_meta_suffixes):
            return True
        return False

    specific_claims = [g for g in merged_claims if not _is_hollow_aspect(g.get("aspect") or "")]
    src_claims = specific_claims[:5] if len(specific_claims) >= 3 else merged_claims[:5]
    aspect_total_mentions = sum(max(1, int(g.get("count") or len(g.get("claims") or []))) for g in src_claims)
    aspect_spectrum: list[dict[str, Any]] = []
    running_pct = 0.0
    for idx, g in enumerate(src_claims):
        cnt = max(1, int(g.get("count") or len(g.get("claims") or [])))
        if idx == len(src_claims) - 1 and aspect_total_mentions > 0:
            pct = round(max(0.0, 100.0 - running_pct), 1)
        else:
            pct = round(cnt / max(1, aspect_total_mentions) * 100, 1)
            running_pct += pct
        claims_list = g.get("claims") or []
        pol_counts = Counter(c.get("polarity", "中性/条件") for c in claims_list)
        dom_pol = pol_counts.most_common(1)[0][0] if pol_counts else "中性/条件"
        sample_claim = (claims_list[0].get("claim") or "")[:68] if claims_list else ""
        aspect_spectrum.append({
            "aspect": g.get("aspect") or f"视角 {idx + 1}",
            "count": cnt,
            "share_pct": pct,
            "sample_claim": sample_claim,
            "dominant_polarity": dom_pol,
            "color_idx": idx,
        })

    with _LIVE_LOCK:
        live_meta = dict(_LIVE_META.get(domain, {})) if domain in _LIVE_META else None

    title_for_mode = (live_meta or {}).get("title") or stance_spec.get("target") or domain
    recommend_cues = ("什么是", "选什么", "买什么", "推荐", "有哪些", "哪款", "哪个好", "最值得", "必去", "什么最", "怎么选")
    open_cues = ("为什么", "为何", "如何看待", "怎么评价", "怎样看待", "怎么看", "有哪些", "如何破局", "怎么破局", "什么体验", "是怎样的")
    has_recommend_cue = any(cue in title_for_mode for cue in recommend_cues)
    has_open_cue = any(cue in title_for_mode for cue in open_cues)

    # 针对「选什么 / 推荐哪些 / 什么是 X」类问题，零成本聚合高频具体提名选项排行
    _opt_noise_vals = {
        "", "其他", "未知", "无", "暂无", "身份不明", "无背景泛谈", "客观陈述", "纯情绪宣泄",
        "明确支持", "有条件支持", "中立权衡", "有条件反对", "明确反对", "低信息密度",
        "高原创亲历", "常规个人观点", "普通经验分享", "一线亲历者", "行业从业者", "旁观者",
        "自媒体", "专业人士", "潜在决策者", "短评", "长文", "中性", "正面", "负面",
        "主观判断", "类比推理", "个人经历", "资产配置", "长期趋势", "宏观经济",
    }
    _opt_noise_axes = {"高频人群特征", "人群特征", "情绪倾向", "信息密度", "回答长度", "参与角色", "立场"}
    opt_sids: dict[str, set[str]] = defaultdict(set)
    opt_quote: dict[str, str] = {}
    for r_idx, r in enumerate(stats_rows):
        sid = str(r.get("sample_id") or r.get("id") or r_idx)
        ap = r["tags"].get("author_profile") or {}
        ca = r["tags"].get("content_analysis") or {}
        summary_txt = (ca.get("one_line_summary") or "").strip()
        # 1) 优先从 topic_facets 提取具体被提名选项（排除人群/态度通用轴与噪声词）
        for tf in (ap.get("topic_facets") or []):
            if not isinstance(tf, dict):
                continue
            axis = str(tf.get("axis") or "").strip()
            val = str(tf.get("value") or "").strip()
            if not val or len(val) < 2 or len(val) > 12:
                continue
            if axis in _opt_noise_axes or val in _opt_noise_vals or _is_hollow_aspect(val):
                continue
            opt_sids[val].add(sid)
            if val not in opt_quote and summary_txt:
                opt_quote[val] = summary_txt[:66]
        # 2) 补充非空泛元词的 atomic_claims.aspect
        for cl in (ca.get("atomic_claims") or []):
            if not isinstance(cl, dict):
                continue
            asp = str(cl.get("aspect") or "").strip()
            if not asp or len(asp) < 2 or len(asp) > 10 or asp in _opt_noise_vals or _is_hollow_aspect(asp):
                continue
            opt_sids[asp].add(sid)
            if asp not in opt_quote:
                c_txt = (cl.get("claim") or summary_txt or "").strip()
                if c_txt:
                    opt_quote[asp] = c_txt[:66]

    ranked_opts = sorted(
        [(k, len(v)) for k, v in opt_sids.items() if len(v) >= 2],
        key=lambda x: (-x[1], x[0]),
    )[:6]
    opt_max_cnt = ranked_opts[0][1] if ranked_opts else 1
    opt_sum_cnt = sum(c for _, c in ranked_opts) or 1
    option_ranking: list[dict[str, Any]] = [
        {
            "option": opt,
            "count": cnt,
            "share_pct": round(cnt / opt_sum_cnt * 100, 1),
            "bar_pct": round(cnt / opt_max_cnt * 100, 1),
            "sample_claim": opt_quote.get(opt, ""),
            "color_idx": i,
        }
        for i, (opt, cnt) in enumerate(ranked_opts)
    ]

    is_mid_dominant = (
        overall_b["mid_pct"] >= 65.0
        or (overall_b["mid_pct"] >= 55.0 and min(overall_b["pro_pct"], overall_b["con_pct"]) < 8.0)
    )
    if stance_spec.get("mode_hint") == "compare":
        question_mode = "compare"
    elif has_recommend_cue and len(option_ranking) >= 3:
        question_mode = "recommend"
    elif ((has_open_cue and overall_b["mid_pct"] >= 45.0) or is_mid_dominant) and len(aspect_spectrum) >= 3:
        question_mode = "open_explore"
    else:
        question_mode = "debate"

    if question_mode == "recommend" and option_ranking:
        top3_str = "、".join(f"「{x['option']}」({x['count']}次)" for x in option_ranking[:3])
        digest_headline = f"围绕「{stance_spec['target']}」共统计 {len(stats_rows)} 条回答，高频被提名的具体选项依次为 {top3_str} 等 {len(option_ranking)} 项"
    elif question_mode == "open_explore" and aspect_spectrum:
        top2_str = "、".join(f"「{x['aspect']}」({x['share_pct']}%)" for x in aspect_spectrum[:2])
        digest_headline = f"围绕「{stance_spec['target']}」共统计 {len(stats_rows)} 条开放讨论，核心聚焦在 {top2_str} 等 {len(aspect_spectrum)} 大视角流派"
    else:
        digest_headline = f"围绕「{stance_spec['target']}」共统计 {len(stats_rows)} 条：{stance_spec['pro_short']} {overall_b['pro_pct']}% · {stance_spec['mid_short']} {overall_b['mid_pct']}% · {stance_spec['con_short']} {overall_b['con_pct']}%"

    topic_digest = {
        "headline": digest_headline,
        "who_speaks": "主力发声群体：" + ("、".join(top_roles) if top_roles else "暂无"),
        "core_focus": "高频讨论切面：" + (" / ".join(top_aspects) if top_aspects else "暂无"),
        "comment_pulse": f"评论区互证：{good_cnt} 条获同经历印证，{warn_cnt} 条有质疑或补充提示",
    }

    return {
        "total_in_scope": len(base_scope),
        "total_stats": len(stats_rows),
        "total_matched": len(reading_rows),
        "stance_spec": stance_spec,
        "live_meta": live_meta,
        "pure_emotion_stats": pure_emotion_stats,
        "noise_stats": {
            "filtered_total": len(filtered_out),
            "folded_pure_emotion": len(folded_pure_rows),
            "hard_filtered_total": len(hard_filtered_out),
            "filtered_marketing": filtered_marketing,
            "filtered_ai_slop": filtered_ai_slop,
            "filtered_emotional": filtered_emotional,
            "saved_minutes": saved_minutes,
        },
        "topic_digest": topic_digest,
        "hero_kpis": hero_kpis,
        "quick_questions": quick_questions,
        "voice_pulses": voice_pulses,
        "confrontation": {
            "stance_spec": stance_spec,
            "question_mode": question_mode,
            "aspect_spectrum": aspect_spectrum,
            "option_ranking": option_ranking,
            "overall": overall_b,
            "vote_weighted": vote_weighted,
            "following_circle": following_circle,
            "stance_breakdown": stance_breakdown,
            "by_role": role_confrontation,
            "by_length": length_confrontation,
            "by_time": by_time,
            "contrast_radar": contrast_radar,
        },
        "decision_conditions": decision_conditions,
        "persona_chips": persona_chips,
        "dynamic_facets": dynamic_facets,
        "stance_distribution": dict(stance_dist),
        "role_distribution": dict(role_dist),
        "comment_distribution": dict(comment_dist),
        "matrix": matrix,
        "merged_claims": merged_claims,
        "comment_alerts": comment_alerts[:12],
        "items": cards[:500],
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
    exclude_marketing: bool = False,
    max_emotion: int = 5,
    hide_pure_emotion: bool = True,
) -> dict:
    _ensure_domain_loaded(domain)
    rows = load_dataset()
    kw_str = persona_keywords.strip() or " ".join(extract_keywords_from_question(question))

    # 若关键词为精确角色短名（如「自媒体」「行业从业者」「一线亲历者」），优先精确匹配 role_type，保证与群体分化条计数 100% 一致
    exact_roles = {"自媒体", "行业从业者", "一线亲历者", "专业人士", "旁观者", "潜在决策者", "身份不明"}
    if kw_str in exact_roles:
        scoped = filter_rows(rows, domain=domain, exclude_marketing=exclude_marketing, max_emotion=max_emotion)
        matched = [r for r in scoped if r["tags"]["author_profile"]["role_type"].split("/")[0] == kw_str]
    else:
        matched = filter_rows(
            rows, domain=domain, persona=kw_str, exclude_marketing=exclude_marketing, max_emotion=max_emotion
        )
        if not matched:
            matched = filter_rows(
                rows, domain=domain, query=kw_str, exclude_marketing=exclude_marketing, max_emotion=max_emotion
            )

    # 抽样展示高干货代表观点时优先跳过纯情绪宣泄，保留带情绪的高干货好回答
    substantive = [r for r in matched if not is_pure_emotion(r)] if hide_pure_emotion else matched
    top = (substantive or matched)[:8]
    if not top:
        return {
            "answer": "当前知识库中未检索到完全匹配该人物特征的回答。建议放宽「精细筛选」条件或尝试更通用的特征词（如：车主、被裁、家长、学生、从业者）。",
            "matched_count": 0,
            "citations": [],
        }

    spec = get_stance_spec(domain)
    s_names = spec.get("stance_names", {})
    stances = Counter(resolve_canonical_stance(r) for r in matched)
    stance_str = "、".join(f"{s_names.get(k, k)}({v}人)" for k, v in stances.most_common(4))
    pro_n = sum(v for k, v in stances.items() if k in ("明确支持/推荐", "有条件支持"))
    con_n = sum(v for k, v in stances.items() if k in ("明确反对/劝退", "有条件反对/慎选"))
    mid_n = len(matched) - pro_n - con_n
    tot_m = max(1, len(matched))
    pro_p = round(pro_n / tot_m * 100, 1)
    con_p = round(con_n / tot_m * 100, 1)
    mid_p = round(max(0.0, 100.0 - pro_p - con_p), 1)
    stance_bar = {"pro": pro_n, "mid": mid_n, "con": con_n, "pro_pct": pro_p, "mid_pct": mid_p, "con_pct": con_p}

    citations = []
    evidence_lines = []
    for idx, r in enumerate(top, 1):
        raw, tags = r["raw"], r["tags"]
        pqi = tags["persona_query_index"]
        ca = tags["content_analysis"]
        cc = tags["comment_crosscheck"]
        author_disp = clean_author(raw)
        eff_st = resolve_canonical_stance(r)
        row_spec = get_stance_spec(raw.get("domain", domain))
        disp_st = row_spec.get("stance_names", {}).get(eff_st, s_names.get(eff_st, eff_st))
        bk = "pro" if eff_st in ("明确支持/推荐", "有条件支持") else ("con" if eff_st in ("明确反对/劝退", "有条件反对/慎选") else "mid")
        citations.append({
            "index": idx,
            "sample_id": raw["sample_id"],
            "author": author_disp,
            "persona_label": pqi["persona_label"],
            "role": tags["author_profile"]["role_type"].split("/")[0],
            "stance": disp_st,
            "stance_bucket": bk,
            "density": ca["info_density"],
            "summary": ca["one_line_summary"],
            "conditions": ca.get("conditions", [])[:2],
            "comment_signal": cc["comment_signal"],
            "comment_delta": cc["comment_delta"],
            "url": raw["url"],
        })
        delta_txt = f" | 评论区补充：{'；'.join(cc['comment_delta'])}" if cc["comment_delta"] else ""
        cond_txt = f" | 成立前提：{'；'.join(ca['conditions'])}" if ca["conditions"] else ""
        evidence_lines.append(
            f"[{idx}] {pqi['persona_label']}（{author_disp}，立场：{disp_st}）：{ca['one_line_summary']}{cond_txt}{delta_txt}"
        )

    deltas = [d for c in citations for d in c["comment_delta"]][:4]
    llm_key = os.environ.get("LLM_API_KEY", "")
    llm_base = os.environ.get("LLM_BASE_URL", "")
    llm_model = os.environ.get("LLM_MODEL", "")
    if llm_key and llm_base and llm_model:
        try:
            prompt = (
                f"用户提问：{question}\n"
                f"当前话题锚定命题：{spec['target']}\n"
                f"已从知乎精准筛选出 {len(matched)} 位符合特征的回答者（立场分布：{stance_str}）。\n"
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
            return {
                "answer": data["choices"][0]["message"]["content"],
                "matched_count": len(matched),
                "stance_spec": spec,
                "stance_bar": stance_bar,
                "stance_summary": [{"stance": s_names.get(k, k), "count": v} for k, v in stances.most_common()],
                "comment_deltas": deltas,
                "used_llm": llm_model,
                "citations": citations,
            }
        except Exception:
            pass

    lines = [
        f"围绕「{spec['target']}」，共精准定位到 **{len(matched)}** 位符合特征的知乎回答者（展示高干货前 {len(top)} 位），立场分布：**{stance_str}**。",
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
        "stance_spec": spec,
        "stance_bar": stance_bar,
        "stance_summary": [{"stance": s_names.get(k, k), "count": v} for k, v in stances.most_common()],
        "comment_deltas": deltas,
        "used_llm": "structured-engine",
        "citations": citations,
    }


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


# ==============================================================================
# 1. 知乎 Hackathon OAuth × 「我关注的人怎么看」（信息茧房体检）
# ==============================================================================
def oauth_is_configured() -> bool:
    return bool(
        os.environ.get("ZHIHU_OAUTH_APP_ID", "").strip()
        and os.environ.get("ZHIHU_OAUTH_APP_KEY", "").strip()
    )


def oauth_get_status(session_id: str = "") -> dict:
    sess = _OAUTH_SESSIONS.get(session_id) if session_id else None
    if sess and sess.get("expires_at") and time.time() >= float(sess["expires_at"]):
        _OAUTH_SESSIONS.pop(session_id, None)
        sess = None
    configured = oauth_is_configured()
    if not sess:
        return {
            "configured": configured,
            "logged_in": False,
            "mode": "none",
            "user": None,
            "followees_count": 0,
            "note": (
                "已配置知乎 OAuth 凭据，点击登录即可同步本人关注列表"
                if configured
                else "当前未配置 ZHIHU_OAUTH_APP_ID/APP_KEY（12月5日组委会发放后填入 .env 即可一键切换真实登录），可先开启预览态体验关注圈偏差对比"
            ),
        }
    return {
        "configured": configured,
        "logged_in": True,
        "mode": sess.get("mode", "preview"),
        "user": sess.get("user"),
        "followees_count": len(sess.get("followees", [])),
        "note": sess.get("note", ""),
    }


def oauth_build_authorize_url(default_redirect_uri: str) -> str:
    app_id = os.environ.get("ZHIHU_OAUTH_APP_ID", "").strip()
    if not app_id or not os.environ.get("ZHIHU_OAUTH_APP_KEY", "").strip():
        raise ValueError("尚未配置 ZHIHU_OAUTH_APP_ID 或 ZHIHU_OAUTH_APP_KEY")
    redirect_uri = os.environ.get("ZHIHU_OAUTH_REDIRECT_URI", "").strip() or default_redirect_uri
    state = secrets.token_urlsafe(16)
    # 清理过期 state（15 分钟）
    now = time.time()
    for k in list(_OAUTH_STATES.keys()):
        if now - _OAUTH_STATES[k] > 900:
            _OAUTH_STATES.pop(k, None)
    _OAUTH_STATES[state] = now
    qs = urllib.parse.urlencode({
        "redirect_uri": redirect_uri,
        "app_id": app_id,
        "response_type": "code",
        "state": state,
    })
    return f"https://openapi.zhihu.com/authorize?{qs}"


def _fetch_oauth_followees(access_token: str, max_pages: int = 3) -> list[dict]:
    secret = os.environ.get("ZHIHU_ACCESS_SECRET", "").strip()
    if not secret or not access_token:
        return []
    followees: list[dict] = []
    offset = 0
    for _ in range(max_pages):
        params = urllib.parse.urlencode({"Offset": offset, "Limit": 50})
        url = f"https://developer.zhihu.com/api/v1/user/followees?{params}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {secret}",
                "X-OAuth-Token": access_token,
                "X-Request-Timestamp": str(int(time.time())),
                "Content-Type": "application/json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            break
        if payload.get("Code") != 0:
            break
        data = payload.get("Data") or {}
        items = data.get("Items") or []
        for it in items:
            name = (it.get("Fullname") or it.get("Name") or "").strip()
            if name:
                followees.append({
                    "name": name,
                    "headline": (it.get("Headline") or "").strip(),
                    "url": (it.get("Url") or "").strip(),
                })
        paging = data.get("Paging") or {}
        if paging.get("IsEnd", True) or paging.get("NextOffset") is None:
            break
        offset = paging["NextOffset"]
    return followees


def oauth_handle_callback(code: str, state: str, default_redirect_uri: str) -> tuple[str, dict]:
    if not code:
        raise ValueError("回调缺少 authorization_code / code 参数")
    # 遵循官方文档说明：若回传了 state 则校验并销毁；部分知乎回调环境可能省略 state
    if state and _OAUTH_STATES:
        if state not in _OAUTH_STATES:
            raise ValueError("OAuth state 校验失败或已过期，请重新发起登录")
        _OAUTH_STATES.pop(state, None)

    app_id = os.environ.get("ZHIHU_OAUTH_APP_ID", "").strip()
    app_key = os.environ.get("ZHIHU_OAUTH_APP_KEY", "").strip()
    redirect_uri = os.environ.get("ZHIHU_OAUTH_REDIRECT_URI", "").strip() or default_redirect_uri
    if not app_id or not app_key:
        raise ValueError("服务端未配置 ZHIHU_OAUTH_APP_ID / ZHIHU_OAUTH_APP_KEY")

    form_body = urllib.parse.urlencode({
        "app_id": app_id,
        "app_key": app_key,
        "grant_type": "authorization_code",
        "redirect_uri": redirect_uri,
        "code": code,
    }).encode("utf-8")
    token_req = urllib.request.Request(
        "https://openapi.zhihu.com/access_token",
        data=form_body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(token_req, timeout=20) as resp:
        token_payload = json.loads(resp.read().decode("utf-8"))
    access_token = (
        token_payload.get("access_token")
        or (token_payload.get("data") or {}).get("access_token")
        or (token_payload.get("Data") or {}).get("access_token")
        or ""
    ).strip()
    if not access_token:
        raise RuntimeError(
            f"换取 access_token 失败：{token_payload.get('message') or token_payload.get('Message') or token_payload.get('error') or '未知响应'}"
        )
    raw_exp = (
        token_payload.get("expires_in")
        or (token_payload.get("data") or {}).get("expires_in")
        or (token_payload.get("Data") or {}).get("expires_in")
    )
    try:
        expires_at = time.time() + float(raw_exp) if raw_exp is not None else None
    except Exception:
        expires_at = None

    user_info = {"name": "知乎登录用户", "headline": "", "avatar_url": ""}
    try:
        access_secret = os.environ.get("ZHIHU_ACCESS_SECRET", "").strip()
        u_headers = {
            "X-OAuth-Token": access_token,
            "X-Request-Timestamp": str(int(time.time())),
            "Content-Type": "application/json",
        }
        if access_secret:
            u_headers["Authorization"] = f"Bearer {access_secret}"
        else:
            u_headers["Authorization"] = f"Bearer {access_token}"
        u_req = urllib.request.Request(
            "https://openapi.zhihu.com/user",
            headers=u_headers,
            method="GET",
        )
        with urllib.request.urlopen(u_req, timeout=15) as u_resp:
            u_payload = json.loads(u_resp.read().decode("utf-8"))
        u_data = (
            u_payload.get("data")
            if isinstance(u_payload.get("data"), dict)
            else u_payload.get("Data")
            if isinstance(u_payload.get("Data"), dict)
            else u_payload.get("user")
            if isinstance(u_payload.get("user"), dict)
            else u_payload
        )
        user_info["name"] = (
            u_data.get("name") or u_data.get("Fullname") or u_data.get("fullname") or "知乎登录用户"
        ).strip()
        user_info["headline"] = (u_data.get("headline") or u_data.get("Headline") or "").strip()
        user_info["avatar_url"] = (
            u_data.get("avatar_url") or u_data.get("AvatarUrl") or u_data.get("avatar") or ""
        ).strip()
    except Exception:
        pass

    followees = _fetch_oauth_followees(access_token, max_pages=3)
    sid = secrets.token_urlsafe(24)
    _OAUTH_SESSIONS[sid] = {
        "mode": "oauth",
        "access_token": access_token,  # 严格仅存于服务端内存，永不下发浏览器
        "expires_at": expires_at,
        "user": user_info,
        "followees": followees,
        "followee_names": {f["name"].lower() for f in followees},
        "created_at": time.time(),
        "note": f"已通过知乎 OAuth 登录（同步关注 {len(followees)} 位答主）",
    }
    return sid, oauth_get_status(sid)


def oauth_logout(session_id: str) -> dict:
    # 严格清除会话，绝不静默回退到 Access Secret
    if session_id:
        _OAUTH_SESSIONS.pop(session_id, None)
    return oauth_get_status("")


def oauth_toggle_demo(session_id: str, enable: bool) -> tuple[str, dict]:
    if not enable:
        if session_id:
            _OAUTH_SESSIONS.pop(session_id, None)
        return "", oauth_get_status("")
    sid = session_id or secrets.token_urlsafe(24)
    _OAUTH_SESSIONS[sid] = {
        "mode": "preview",
        "user": {
            "name": "一线科技圈订阅视角",
            "headline": "OAuth 预览态（模拟关注行业从业者与专业答主）",
            "avatar_url": "",
        },
        "followees": [],
        "followee_names": set(),
        "created_at": time.time(),
        "note": "OAuth 预览态：模拟关注「行业从业者/专业人士」高干货答主，配置 App ID 后自动切换为你本人的真实关注列表",
    }
    return sid, oauth_get_status(sid)


def compute_following_circle(
    stats_rows: list[dict],
    session_id: str,
    stance_spec: dict[str, Any],
    overall_bar: dict[str, int],
    to_bar,
    stance_bucket,
) -> dict | None:
    sess = _OAUTH_SESSIONS.get(session_id) if session_id else None
    if not sess:
        return None
    mode = sess.get("mode", "preview")
    matched: list[dict] = []

    if mode == "oauth":
        names = sess.get("followee_names") or set()
        for r in stats_rows:
            aname = (r["raw"].get("author_name") or "").strip().lower()
            if aname and aname in names:
                matched.append(r)
    else:
        # 预览态：诚实按确定性规则筛选具名「行业从业者/专业人士/高干货一线亲历者」作为模拟关注圈，直观呈现信息茧房偏移量
        preferred = []
        fallback = []
        for r in stats_rows:
            aname = (r["raw"].get("author_name") or "").strip()
            if not aname or aname.startswith("知乎匿名") or aname.startswith("知乎答主_") or aname == "知乎用户":
                continue
            role = r["tags"]["author_profile"]["role_type"].split("/")[0]
            den = r["tags"]["content_analysis"].get("info_density", 3)
            if role in ("行业从业者", "专业人士") and den >= 3:
                preferred.append(r)
            elif role == "一线亲历者" and den >= 4:
                fallback.append(r)
        pool = preferred if len(preferred) >= 4 else (preferred + fallback)
        if not pool:
            pool = [r for r in stats_rows if r["tags"]["content_analysis"].get("info_density", 3) >= 4]
        matched = pool[:24]

    overall_b = to_bar("全站大盘", overall_bar)
    if not matched:
        return {
            "active": True,
            "mode": mode,
            "user_name": (sess.get("user") or {}).get("name", "知乎用户"),
            "followees_total": len(sess.get("followees", [])),
            "matched_count": 0,
            "label": "我关注的答主",
            "total": 0,
            "pro": 0, "mid": 0, "con": 0,
            "pro_pct": 0.0, "mid_pct": 0.0, "con_pct": 0.0,
            "gap_desc": "你关注的答主暂未在本话题下公开发言",
            "significant_bubble": False,
            "authors": [],
            "note": sess.get("note", ""),
        }

    f_counts = {"pro": 0, "mid": 0, "con": 0}
    authors_preview = []
    s_names = stance_spec.get("stance_names", {})
    for r in matched:
        eff = resolve_canonical_stance(r)
        bk = stance_bucket(eff)
        f_counts[bk] += 1
        if len(authors_preview) < 8:
            authors_preview.append({
                "sample_id": r["raw"]["sample_id"],
                "author": clean_author(r["raw"]),
                "role": r["tags"]["author_profile"]["role_type"].split("/")[0],
                "stance": s_names.get(eff, eff),
                "bucket": bk,
            })

    f_bar = to_bar("我关注的答主", f_counts)
    pro_delta = round(f_bar["pro_pct"] - overall_b["pro_pct"], 1)
    mid_delta = round(f_bar["mid_pct"] - overall_b["mid_pct"], 1)
    con_delta = round(f_bar["con_pct"] - overall_b["con_pct"], 1)
    top_delta, top_lbl = max(
        [
            (pro_delta, stance_spec["pro_short"]),
            (con_delta, stance_spec["con_short"]),
            (mid_delta, stance_spec["mid_short"]),
        ],
        key=lambda x: x[0],
    )
    max_gap = max(abs(pro_delta), abs(con_delta), abs(mid_delta))
    if top_delta < 6.0:
        gap_desc = "关注圈视角与全站大盘基本一致"
    else:
        gap_desc = f"关注圈比全站更偏向「{top_lbl}」（+{top_delta:.1f}%）"

    return {
        **f_bar,
        "active": True,
        "mode": mode,
        "user_name": (sess.get("user") or {}).get("name", "知乎用户"),
        "followees_total": len(sess.get("followees", [])) if mode == "oauth" else len(matched),
        "matched_count": len(matched),
        "pro_delta": pro_delta,
        "mid_delta": mid_delta,
        "con_delta": con_delta,
        "max_gap": round(max_gap, 1),
        "significant_bubble": top_delta >= 10.0,
        "gap_desc": gap_desc,
        "authors": authors_preview,
        "note": sess.get("note", ""),
    }


# ==============================================================================
# 2. 「我的立场匹配 / 条件导航器」（帮决策者找到与自身条件重合的回答者）
# ==============================================================================
def match_conditions(
    domain: str,
    tags: list[str],
    hide_pure_emotion: bool = True,
) -> dict:
    clean_tags = []
    for t in (tags or []):
        s = str(t).strip()
        if s and s not in clean_tags:
            clean_tags.append(s)
    clean_tags = clean_tags[:5]

    _ensure_domain_loaded(domain)
    rows = load_dataset()
    scoped = filter_rows(rows, domain=domain)
    spec = get_stance_spec(domain)
    s_names = spec.get("stance_names", {})

    if not clean_tags:
        return {
            "selected_tags": [],
            "matched_count": 0,
            "exact_count": 0,
            "using_exact": False,
            "stance_spec": spec,
            "stance_bar": {"pro": 0, "mid": 0, "con": 0, "pro_pct": 0.0, "mid_pct": 0.0, "con_pct": 0.0},
            "summary_line": "请至少勾选 1 个与你自身情况相符的条件标签",
            "citations": [],
        }

    exact_roles = {"自媒体", "行业从业者", "一线亲历者", "专业人士", "旁观者", "潜在决策者", "身份不明"}
    scored: list[tuple[int, int, int, list[str], dict]] = []
    for r in scoped:
        raw, tg = r["raw"], r["tags"]
        role_short = tg["author_profile"]["role_type"].split("/")[0]
        ca = tg["content_analysis"]
        hay = (
            build_persona_haystack(r)
            + " "
            + " ".join(ca.get("conditions") or [])
            + " "
            + (ca.get("one_line_summary") or "")
            + " "
            + (raw.get("content_text") or "")[:320]
        ).lower()
        hit_tags = []
        for t in clean_tags:
            if t in exact_roles:
                if role_short == t:
                    hit_tags.append(t)
            elif t.lower() in hay:
                hit_tags.append(t)
        if hit_tags:
            scored.append((len(hit_tags), ca.get("info_density", 3), raw.get("vote_up_count", 0), hit_tags, r))

    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    exact_items = [x for x in scored if x[0] == len(clean_tags)]
    use_exact = len(clean_tags) > 1 and len(exact_items) >= 3
    stat_pool = [x[4] for x in (exact_items if use_exact else scored)]

    def sbk(st: str) -> str:
        if st in ("明确支持/推荐", "有条件支持"):
            return "pro"
        if st in ("明确反对/劝退", "有条件反对/慎选"):
            return "con"
        return "mid"

    counts = {"pro": 0, "mid": 0, "con": 0}
    for r in stat_pool:
        counts[sbk(resolve_canonical_stance(r))] += 1
    tot = len(stat_pool)
    if tot:
        pro_p = round(counts["pro"] / tot * 100, 1)
        con_p = round(counts["con"] / tot * 100, 1)
        mid_p = round(max(0.0, 100.0 - pro_p - con_p), 1)
    else:
        pro_p = mid_p = con_p = 0.0
    stance_bar = {**counts, "pro_pct": pro_p, "mid_pct": mid_p, "con_pct": con_p}

    display_pool = exact_items if use_exact else scored
    citations = []
    for _, _, _, h_tags, r in display_pool:
        if hide_pure_emotion and is_pure_emotion(r) and len(display_pool) > 4:
            continue
        raw, tg = r["raw"], r["tags"]
        eff = resolve_canonical_stance(r)
        ca = tg["content_analysis"]
        citations.append({
            "sample_id": raw["sample_id"],
            "author": clean_author(raw),
            "persona_label": tg["persona_query_index"]["persona_label"],
            "role": tg["author_profile"]["role_type"].split("/")[0],
            "stance": s_names.get(eff, eff),
            "stance_bucket": sbk(eff),
            "density": ca["info_density"],
            "summary": ca["one_line_summary"],
            "conditions": (ca.get("conditions") or [])[:2],
            "matched_tags": h_tags,
            "url": raw["url"],
        })
        if len(citations) >= 5:
            break

    tags_disp = " + ".join(f"「{t}」" for t in clean_tags)
    if tot == 0:
        summary_line = f"当前话题下暂无同时命中 {tags_disp} 的回答，可尝试取消 1 个条件放宽范围。"
    elif use_exact:
        summary_line = f"精准找到 {len(exact_items)} 位同时满足 {tags_disp} 的回答者：{spec['pro_short']} {pro_p}% · {spec['mid_short']} {mid_p}% · {spec['con_short']} {con_p}%"
    elif len(clean_tags) > 1:
        summary_line = f"完全命中全部条件仅 {len(exact_items)} 位，已按相关度放宽至 {tot} 位（命中任一条件）：{spec['pro_short']} {pro_p}% · {spec['mid_short']} {mid_p}% · {spec['con_short']} {con_p}%"
    else:
        summary_line = f"命中 {tags_disp} 的回答者共 {tot} 位：{spec['pro_short']} {pro_p}% · {spec['mid_short']} {mid_p}% · {spec['con_short']} {con_p}%"

    return {
        "selected_tags": clean_tags,
        "matched_count": len(scored),
        "exact_count": len(exact_items),
        "using_exact": use_exact,
        "stance_spec": spec,
        "stance_bar": stance_bar,
        "summary_line": summary_line,
        "citations": citations,
    }


# ==============================================================================
# 3. 「粘贴任意知乎问题 URL 现场透视」（官方 API 实时抓取 + 快速结构化标注）
# ==============================================================================
def _clean_zhihu_text(text: str) -> str:
    s = re.sub(r"<[^>]+>", "", text or "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _fetch_question_answers_page(question_url: str, offset: int = 0, limit: int = 50) -> tuple[list[dict], dict]:
    secret = os.environ.get("ZHIHU_ACCESS_SECRET", "").strip()
    limit = min(max(int(limit), 5), 50)
    offset = max(0, int(offset))
    if secret:
        params = urllib.parse.urlencode({"QuestionUrl": question_url, "Offset": offset, "Limit": limit})
        api_url = f"https://developer.zhihu.com/api/v1/content/question_answers?{params}"
        req = urllib.request.Request(
            api_url,
            headers={
                "Authorization": f"Bearer {secret}",
                "X-Request-Timestamp": str(int(time.time())),
                "Content-Type": "application/json",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if payload.get("Code") != 0:
            raise RuntimeError(f"知乎开放平台接口报错：{payload.get('Message') or payload.get('Code')}")
        data = payload.get("Data") or {}
        return data.get("Items") or [], data.get("Paging") or {}

    cli = Path(DEFAULT_ZHIHU_CLI)
    if cli.exists():
        cmd = [
            str(cli), "question", "answers",
            "--question-url", question_url,
            "--offset", str(offset),
            "--limit", str(limit),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)
        raw_out = (proc.stdout or proc.stderr or "").strip()
        try:
            payload = json.loads(raw_out) if raw_out.startswith("{") else {}
        except Exception:
            payload = {}
        if proc.returncode != 0 or payload.get("Code", -1) != 0:
            msg = payload.get("Message") or raw_out[:180] or "未知错误"
            if "not found" in msg.lower() or "invalid" in msg.lower():
                raise RuntimeError("未找到该知乎问题或链接无效，请核对知乎问题 URL（例如 https://www.zhihu.com/question/397751632）。")
            raise RuntimeError(f"知乎开放平台返回错误：{msg}")
        data = payload.get("Data") or {}
        return data.get("Items") or [], data.get("Paging") or {}

    raise ValueError("服务端未配置 ZHIHU_ACCESS_SECRET，且本机未找到 zhihu-cli，无法实时拉取知乎问题。")


def _fetch_question_answers_paginated(
    question_url: str,
    start_offset: int = 0,
    target_count: int = 500,
    max_pages: int = 22,
) -> dict[str, Any]:
    """按官方 Paging.IsEnd + Paging.NextOffset 协议持续翻页，拉取单题全量回答（单次默认上限 500，最高 1000）。"""
    target_count = min(max(int(target_count), 10), 1000)
    offset = max(0, int(start_offset))
    collected: list[dict] = []
    seen_tokens: set[str] = set()
    is_end = False
    next_offset = offset
    total_hint = 0
    pages_fetched = 0

    for _ in range(max_pages):
        remain = target_count - len(collected)
        if remain <= 0:
            break
        page_limit = min(50, max(20, remain))
        try:
            items, paging = _fetch_question_answers_page(question_url, offset=offset, limit=page_limit)
        except Exception:
            if collected:
                # 已经拉到前几页数据时，遇到限流或偶发超时优雅保留已拉取结果
                break
            raise
        pages_fetched += 1
        if isinstance(paging.get("Totals"), (int, float)) and paging.get("Totals", 0) > 0:
            total_hint = int(paging["Totals"])
        for it in items:
            tok = str(it.get("ContentToken") or "").strip()
            if tok and tok not in seen_tokens:
                seen_tokens.add(tok)
                collected.append(it)
        if bool(paging.get("IsEnd")):
            is_end = True
            next_offset = 0
            break
        raw_next = paging.get("NextOffset")
        if raw_next is None:
            is_end = True
            next_offset = 0
            break
        try:
            next_off_int = int(raw_next)
        except Exception:
            is_end = True
            next_offset = 0
            break
        if next_off_int <= offset:
            is_end = True
            next_offset = 0
            break
        offset = next_off_int
        next_offset = next_off_int

    return {
        "items": collected[:target_count],
        "is_end": is_end,
        "next_offset": 0 if is_end else next_offset,
        "total_hint": total_hint,
        "pages_fetched": pages_fetched,
    }


def _fetch_question_answers_official(question_url: str, limit: int = 35) -> list[dict]:
    return _fetch_question_answers_paginated(question_url, start_offset=0, target_count=limit)["items"]


def _fetch_zhihu_search_official(query: str, count: int = 10) -> list[dict]:
    if not query.strip():
        return []
    secret = os.environ.get("ZHIHU_ACCESS_SECRET", "").strip()
    if secret:
        try:
            return live_zhihu_search(query, count=count).get("items", [])
        except Exception:
            return []
    cli = Path(DEFAULT_ZHIHU_CLI)
    if cli.exists():
        try:
            cmd = [str(cli), "search", "zhihu", "--query", query, "--count", str(min(max(count, 1), 10))]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                payload = json.loads(proc.stdout)
                if payload.get("Code") == 0:
                    return (payload.get("Data") or {}).get("Items") or []
        except Exception:
            return []
    return []


def _fetch_question_recommendations_official(query: str, count: int = 8) -> list[dict]:
    """调用知乎官方问题推荐 API（零大模型费用），按关键词返回真实知乎具体问题列表。"""
    q = (query or "").strip()
    count = min(max(int(count or 8), 1), 20)
    secret = os.environ.get("ZHIHU_ACCESS_SECRET", "").strip()
    if secret:
        params_dict: dict[str, Any] = {"Count": count}
        if q:
            params_dict["Query"] = q
        params = urllib.parse.urlencode(params_dict)
        api_url = f"https://developer.zhihu.com/api/v1/user/question_recommendations?{params}"
        req = urllib.request.Request(
            api_url,
            headers={
                "Authorization": f"Bearer {secret}",
                "X-Request-Timestamp": str(int(time.time())),
                "Content-Type": "application/json",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if payload.get("Code") != 0:
            raise RuntimeError(f"知乎问题发现接口报错：{payload.get('Message') or payload.get('Code')}")
        return (payload.get("Data") or {}).get("Items") or []

    cli = Path(DEFAULT_ZHIHU_CLI)
    if cli.exists():
        cmd = [str(cli), "question", "recommend", "--count", str(count)]
        if q:
            cmd.extend(["--query", q])
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
        raw_out = (proc.stdout or proc.stderr or "").strip()
        try:
            payload = json.loads(raw_out) if raw_out.startswith("{") else {}
        except Exception:
            payload = {}
        if proc.returncode == 0 and payload.get("Code") == 0:
            return (payload.get("Data") or {}).get("Items") or []
    return []


def discover_zhihu_questions(query: str, count: int = 8) -> dict:
    """
    先搜再点（零大模型费用）：
    输入关键词，通过知乎开放平台返回 5–8 个具体知乎小话题/问题候选；
    若某问题已在社区 PostgreSQL 缓存中，自动标出「已缓存 · 秒开」，用户点击后才触发深度分析。
    """
    q = (query or "").strip()
    if len(q) < 1:
        raise ValueError("请输入想探索的关键词（如：RTX 5070、新能源车、考公、AI 编程）。")
    count = min(max(int(count or 8), 3), 12)

    # 先查社区已有缓存索引，给已缓存问题打上「秒开」标记
    cached_by_key = {
        x["cache_key"]: x
        for x in cache_store.list_summaries(limit=60, min_items=1)
        if x.get("cache_key")
    }

    candidates: list[dict] = []
    seen_keys: set[str] = set()
    rec_err = ""

    # 1) 首选知乎官方「按主题发现问题」接口（直接返回可分页拉全量的具体 Question URL）
    try:
        rec_items = _fetch_question_recommendations_official(q, count=count)
    except Exception as e:
        rec_items = []
        rec_err = str(e)

    for it in rec_items:
        title = re.sub(r"\s*[-–—]\s*知乎\s*$", "", _clean_zhihu_text(it.get("Title") or "")).strip()
        url = str(it.get("Url") or "").strip()
        m = re.search(r"zhihu\.com/question/(\d+)", url)
        if not title or not m:
            continue
        qid = m.group(1)
        ckey = f"q:{qid}"
        if ckey in seen_keys:
            continue
        seen_keys.add(ckey)
        clean_url = f"https://www.zhihu.com/question/{qid}"
        hit = cached_by_key.get(ckey)
        candidates.append({
            "kind": "question",
            "qid": qid,
            "title": title,
            "url": clean_url,
            "target": clean_url,
            "cached": bool(hit),
            "cached_count": int(hit["count"]) if hit else 0,
            "cached_domain": hit["domain"] if hit else "",
            "source": "知乎问题发现",
        })

    # 2) 若问题推荐不足 4 条，用知乎搜索补充高相关问题标题作为候选（去重）
    if len(candidates) < 4:
        s_items = _fetch_zhihu_search_official(q, count=10)
        seen_titles = {c["title"] for c in candidates}
        for it in s_items:
            title = re.sub(r"\s*[-–—]\s*知乎\s*$", "", _clean_zhihu_text(it.get("Title") or "")).strip()
            url = str(it.get("Url") or "").strip()
            if not title or title in seen_titles:
                continue
            m = re.search(r"zhihu\.com/question/(\d+)", url)
            if m:
                qid = m.group(1)
                ckey = f"q:{qid}"
                if ckey in seen_keys:
                    continue
                seen_keys.add(ckey)
                seen_titles.add(title)
                clean_url = f"https://www.zhihu.com/question/{qid}"
                hit = cached_by_key.get(ckey)
                candidates.append({
                    "kind": "question",
                    "qid": qid,
                    "title": title,
                    "url": clean_url,
                    "target": clean_url,
                    "cached": bool(hit),
                    "cached_count": int(hit["count"]) if hit else 0,
                    "cached_domain": hit["domain"] if hit else "",
                    "source": "知乎搜索",
                })
            else:
                ckey, _ = cache_store.normalize_cache_key(title)
                if ckey in seen_keys:
                    continue
                seen_keys.add(ckey)
                seen_titles.add(title)
                hit = cached_by_key.get(ckey)
                candidates.append({
                    "kind": "topic",
                    "qid": "",
                    "title": title,
                    "url": url,
                    "target": title,
                    "cached": bool(hit),
                    "cached_count": int(hit["count"]) if hit else 0,
                    "cached_domain": hit["domain"] if hit else "",
                    "source": "知乎搜索",
                    "votes": int(it.get("VoteUpCount") or 0),
                })
            if len(candidates) >= count:
                break

    if not candidates and rec_err:
        raise RuntimeError(rec_err)

    return {
        "query": q,
        "count": len(candidates),
        "items": candidates[:count],
    }


def _infer_live_stance_spec(title: str) -> dict[str, Any]:
    clean_t = re.sub(r"\s*[-–—]\s*知乎\s*$", "", title).strip()
    clean_t = clean_t.rstrip("？?！!。 ")
    short_target = clean_t[:26] + ("…" if len(clean_t) > 26 else "")

    # 自动识别 A vs B 对比型问题（如「5070能打过4070ts吗」「买油车还是电车」「体制内还是大厂」）
    cmp_m = re.search(
        r"([A-Za-z0-9\u4e00-\u9fa5]{2,12}?)(?:还是|vs\.?|VS\.?|能打过|打得过|对比|和|与)([A-Za-z0-9\u4e00-\u9fa5]{2,12}?)(?:哪个|哪款|怎么选|选哪个|更值得|更好|更强|更香|吗|$)",
        clean_t,
    )
    if cmp_m and not any(k in clean_t for k in ("为什么", "为何", "如何看待")):
        opt_a = re.sub(r"^(?:买|选|用|去|读|在|现在|应该|到底)", "", cmp_m.group(1)).strip()[:10]
        opt_b = re.sub(r"^(?:买|选|用|去|读|在)", "", cmp_m.group(2)).strip()[:10]
        if len(opt_a) >= 2 and len(opt_b) >= 2 and opt_a != opt_b:
            return {
                "target": short_target or "当前对比选项",
                "mode_hint": "compare",
                "pro_label": f"偏向 {opt_a} / 更推荐前者",
                "pro_short": f"偏向 {opt_a}",
                "mid_label": "视预算与场景权衡",
                "mid_short": "视场景权衡",
                "con_label": f"偏向 {opt_b} / 更推荐后者",
                "con_short": f"偏向 {opt_b}",
                "stance_names": {
                    "明确支持/推荐": f"明确偏向 {opt_a}",
                    "有条件支持": f"有条件偏 {opt_a}",
                    "中立权衡/视情况": "视场景权衡",
                    "客观陈述/经历分享": "客观对比实测",
                    "质疑问题前提/转移焦点": "质疑对比前提",
                    "有条件反对/慎选": f"有条件偏 {opt_b}",
                    "明确反对/劝退": f"明确偏向 {opt_b}",
                },
            }

    return {
        "target": short_target or "当前知乎问题核心命题",
        "pro_label": "正向支持 / 肯定命题",
        "pro_short": "支持/肯定",
        "mid_label": "中立权衡 / 客观经历 / 视情况",
        "mid_short": "中立/权衡",
        "con_label": "反对质疑 / 劝退否定",
        "con_short": "反对/劝退",
        "stance_names": {
            "明确支持/推荐": "明确支持/肯定",
            "有条件支持": "有条件认同",
            "中立权衡/视情况": "中立权衡",
            "客观陈述/经历分享": "客观经历分享",
            "质疑问题前提/转移焦点": "质疑问题前提",
            "有条件反对/慎选": "有条件反对/慎选",
            "明确反对/劝退": "明确反对/劝退",
        },
    }


def _heuristic_tag_live_answer(raw: dict, target_title: str) -> dict:
    """零 Key 极速结构化预标引擎（毫秒级），供无 LLM 端点时即刻完成正交透视。"""
    text = raw.get("content_text", "")
    author = raw.get("author_name", "")
    hl = (raw.get("author_headline") or "") + " " + (raw.get("author_badge_text") or "")
    blob = f"{hl} {text[:600]}"
    length = len(text)

    # 1. 角色推断（严格对齐 schema/tag_schema.json v1.2 枚举）
    role_type = "旁观者/吃瓜路人"
    exp_depth = "无实证信息"
    interest_bias = "相对中立"
    if any(k in hl for k in ("律师", "医生", "教授", "博士", "研究员", "架构师", "主治", "法律", "金融", "经济")):
        role_type = "专业人士/学术研究者"
        exp_depth = "明确一手亲历"
    elif any(k in hl for k in ("测评", "自媒体", "博主", "MCN", "公众号", "关注", "专栏", "带货")) or any(
        k in text for k in ("点击下方卡片", "领券", "私信我", "评论区置顶", "限时优惠")
    ):
        role_type = "自媒体/测评/营销号"
        interest_bias = "利益相关/软文引流嫌疑"
        exp_depth = "参数搬运/云评测"
    elif any(k in blob for k in ("从业", "程序员", "工程师", "HR", "研发", "运营", "产品经理", "工厂", "一线", "业内", "公司干了", "做了十年")):
        role_type = "行业从业者/内部人士"
        exp_depth = "长期重度/多轮追更" if any(k in blob for k in ("十年", "8年", "资深", "总监", "经理")) else "明确一手亲历"
    elif any(k in text[:350] for k in ("我自己", "亲身经历", "我买了", "我刚", "开了三年", "干了", "我家", "去年我", "本人")):
        role_type = "一线亲历者/真实用户"
        exp_depth = "明确一手亲历"
    elif any(k in text[:250] for k in ("准备买", "打算", "纠结", "想问", "观望")):
        role_type = "潜在决策者/选购观望中"
        exp_depth = "无实证信息"
    elif not author or author.startswith("知乎答主_"):
        role_type = "身份不明"

    # 2. 立场与条件推断
    pro_hits = sum(1 for k in ("值得", "推荐", "支持", "必须", "赞成", "肯定会", "没错", "真香", "强烈建议", "利大于弊", "必然") if k in text)
    con_hits = sum(1 for k in ("后悔", "劝退", "别买", "不值得", "反对", "不会", "不可能", "坑", "智商税", "千万别", "没必要", "骗局", "纯属") if k in text)
    cond_hits = sum(1 for k in ("如果", "前提", "看情况", "取决于", "除非", "适合", "分人", "视情况", "预算", "一方面") if k in text)
    question_premise = any(k in text[:180] for k in ("先问是不是", "伪命题", "偷换概念", "题主想多了", "问法有问题"))

    if question_premise and abs(pro_hits - con_hits) <= 1:
        stance = "质疑问题前提/转移焦点"
    elif con_hits >= pro_hits + 2:
        stance = "有条件反对/慎选" if cond_hits >= 2 else "明确反对/劝退"
    elif pro_hits >= con_hits + 2:
        stance = "有条件支持" if cond_hits >= 2 else "明确支持/推荐"
    elif con_hits > pro_hits:
        stance = "有条件反对/慎选"
    elif pro_hits > con_hits:
        stance = "有条件支持"
    elif cond_hits >= 2:
        stance = "中立权衡/视情况"
    else:
        stance = "客观陈述/经历分享"

    # 3. 情绪烈度 & 信息干货度
    excl = text.count("！") + text.count("!") + text.count("？") + text.count("?")
    rant_cues = sum(1 for k in ("笑死", "搞笑", "傻逼", "离谱", "无语", "垃圾", "恶心", "扯淡", "脑残", "纯纯", "活该") if k in text)
    emotion = 2
    if rant_cues >= 2 or excl >= 6:
        emotion = 5
    elif rant_cues >= 1 or excl >= 3:
        emotion = 4
    elif excl >= 1 or stance in ("明确反对/劝退", "明确支持/推荐"):
        emotion = 3

    has_numbers = len(re.findall(r"\d+(?:\.\d+)?[%万千元块年个月小时公里]", text))
    has_structure = any(m in text for m in ("第一", "第二", "1.", "1、", "首先", "其次", "总结"))
    density = 2
    if length >= 500 and (has_numbers >= 2 or has_structure):
        density = 5
    elif length >= 280 or (length >= 160 and (has_numbers >= 1 or has_structure)):
        density = 4
    elif length >= 110:
        density = 3
    elif length < 55:
        density = 1

    # 4. 一句话核心总结 & 条件提取
    sents = [s.strip() for s in re.split(r"[。！？\n]+", text) if len(s.strip()) >= 8]
    summary = (sents[0] if sents else text)[:58].strip()
    if len(summary) == 58:
        summary += "…"
    conditions = []
    for s in sents[:6]:
        if any(k in s for k in ("如果", "前提", "适合", "预算", "除非", "只有")) and 8 <= len(s) <= 45:
            conditions.append(s)
        if len(conditions) >= 2:
            break

    # 5. 切面观点提取
    aspect_rules = [
        ("成本与性价比", ("钱", "贵", "便宜", "成本", "价格", "预算", "费用", "工资", "收入")),
        ("长期体验与风险", ("长期", "风险", "后悔", "坑", "耐用", "保值", "衰退", "稳定")),
        ("技术与能力壁垒", ("技术", "能力", "AI", "工具", "专业", "效率", "替代", "核心")),
        ("规则与权责边界", ("法律", "合同", "规则", "公平", "道德", "政策", "制度")),
        ("实际使用场景", ("场景", "上班", "通勤", "家庭", "孩子", "城市", "行业", "公司")),
    ]
    aspect = "核心观点"
    for asp_name, kws in aspect_rules:
        if any(k in text for k in kws):
            aspect = asp_name
            break
    claim_pol = "正面" if stance in ("明确支持/推荐", "有条件支持") else ("负面" if stance in ("明确反对/劝退", "有条件反对/慎选") else "条件/中立")

    # 6. 评论区交叉印证
    comments = raw.get("top_comments") or []
    c_sig = "暂无评论"
    c_cred = "无明显影响"
    c_delta: list[str] = []
    if comments:
        c_blob = " ".join(comments)
        if any(k in c_blob for k in ("胡说", "假", "瞎说", "不对", "打脸", "错", "洗地", "广告")):
            c_sig = "质疑打脸/明显反驳"
            c_cred = "提示核查/降权"
            c_delta = [comments[0][:48]]
        elif any(k in c_blob for k in ("同感", "确实", "我也", "真实", "赞同", "一模一样")):
            c_sig = "同经历交叉印证"
            c_cred = "增强可信"
            c_delta = [comments[0][:48]]
        else:
            c_sig = "常规互动/无实质增量"

    role_short = role_type.split("/")[0]
    kw_tags = [role_short, aspect]
    for cand in ("一线", "资深", "成本", "风险", "实测", "预算", "长期", "技术", "行业"):
        if cand in text and cand not in kw_tags and len(kw_tags) < 5:
            kw_tags.append(cand)

    return {
        "author_profile": {
            "role_type": role_type,
            "domain_fit": "普通经验分享" if role_short in ("一线亲历者", "行业从业者", "专业人士") else "无背景泛谈",
            "interest_bias": interest_bias,
            "experience_depth": exp_depth,
            "demographics_and_context": [hl.strip()[:18]] if hl.strip() else [],
            "topic_facets": [{"axis": "关注切面", "value": aspect}],
        },
        "content_analysis": {
            "stance_target": target_title[:30],
            "stance": stance,
            "emotion_level": emotion,
            "info_density": density,
            "content_authenticity": "模板化/参数搬运/软文感" if interest_bias != "相对中立" else "常规个人观点",
            "one_line_summary": summary or "暂缺摘要",
            "atomic_claims": [{"aspect": aspect, "claim": summary or text[:40], "polarity": claim_pol}],
            "conditions": conditions,
            "caveats_or_pitfalls": [],
        },
        "comment_crosscheck": {
            "comment_signal": c_sig,
            "comment_delta": c_delta,
            "credibility_adjustment": c_cred,
        },
        "persona_query_index": {
            "persona_label": f"{role_short}（{aspect}视角）",
            "searchable_tags": kw_tags,
        },
    }


STUDENT_SYSTEM_PROMPT = (
    "你是知乎问答「回答者 × 观点 × 评论」正交精细打标引擎。"
    "请根据输入的知乎回答/文章、作者简介、认证、赞评数据及精选评论，"
    "严格输出一个可溯源、各维度正交的 JSON 对象，包含 author_profile、content_analysis、"
    "comment_crosscheck、persona_query_index 四个顶级字段。禁止脑补未提及的人物背景，只输出合法 JSON。"
)

# 通用外部 API（如 DeepSeek Flash / V4-Pro）专用固定 System Prompt：
# 完整置于 system 消息首位以 100% 触发 DeepSeek 前缀缓存（Context Caching 最高 50x 折扣），
# 融入 7 波次沉淀的正交校准铁律、Evidence-First 键序与 1-shot 标准样例。
GENERIC_LLM_SYSTEM_PROMPT = """你是 ZhihuLens「知乎回答者 × 观点 × 评论」正交结构化透视引擎。请根据输入的知乎回答/文章、作者简介、官方认证、互动数据与精选评论，输出严格合法的纯 JSON 对象（不要输出任何解释或 Markdown 围栏）。

【核心校准铁律】
1. 严格正交与证据锚定（严禁脑补未出现的年龄、职业、学历）：
   - role_type 仅限：一线亲历者/真实用户 | 行业从业者/内部人士 | 专业人士/学术研究者 | 自媒体/测评/营销号 | 潜在决策者/选购观望中 | 旁观者/吃瓜路人 | 身份不明
   - domain_fit 仅限：本领域专业认证 | 跨领域认证 | 无认证但有硬核实测 | 普通经验分享 | 无背景泛谈
     * 官方认证与话题专业对口才标「本领域专业认证」；对不上专业标「跨领域认证」；无认证但含一手账单/量化数据/深度拆解标「无认证但有硬核实测」；纯空谈标「无背景泛谈」。
   - interest_bias 仅限：相对中立 | 利益相关/软文引流嫌疑 | 维权/避雷吐槽 | 品牌/阵营拥趸 | 纯情绪宣泄
     * 注意防误杀：自媒体/测评号若给出了正反优缺点与实测依据，应标「相对中立」；仅当存在明显带货引流、单边吹捧或参数搬运软文感时才标「利益相关/软文引流嫌疑」。
   - experience_depth 仅限：长期重度/多轮追更 | 明确一手亲历 | 短期体验/浅尝 | 二手转述/身边案例 | 参数搬运/云评测 | 无实证信息
2. 情绪与干货严格解耦（支撑「阅读折叠纯情绪 × 统计保真」）：
   - emotion_level (1-5)：1=冷静客观，3=有倾向，5=强烈宣泄/攻击。
   - info_density (1-5)：1=纯吐槽/玩梗无依据，3=有基本论据，5=高密度一手实测/数据/原理拆解。
   - 严禁因情绪高而压低干货分！带强烈情绪但有真实账单或具体经历的回答应如实标 emotion_level=4~5 且 info_density=3~5。
3. 显式宾语锚定（杜绝开放争议极性漂移）：
   - 必须将输入中的【立场锚定宾语】写入 content_analysis.stance_target，并严格相对该同一宾语判定 stance：
   - stance 仅限：明确支持/推荐 | 有条件支持 | 中立权衡/视情况 | 有条件反对/慎选 | 明确反对/劝退 | 客观陈述/经历分享 | 质疑问题前提/转移焦点
   - evidence_type（数组，1-3项）仅限：一手账单/量化数据 | 长期实测/追更对比 | 底层原理/行业机制 | 个人经历/个案叙述 | 参数罗列/资料汇总 | 类比推理/主观判断 | 纯情绪输出
   - content_authenticity 仅限：高原创亲历 | 常规个人观点 | 模板化/参数搬运/软文感 | 疑似AI生成水文
4. 评论区独立互证层：
   - 无精选评论时：comment_signal 必须为「暂无评论」，comment_delta 为 []，credibility_adjustment 为「保持中性」。
   - 有精选评论时：comment_signal 仅限 同经历交叉印证 | 补充盲区/指出缺点 | 质疑打脸/明显反驳 | 正反争议分化 | 常规互动/无实质增量 | 暂无评论；vote_comment_ratio_hint 仅限 高赞认同型 | 高评争议型 | 低互动冷门 | 常规互动；credibility_adjustment 仅限 增强可信 | 保持中性 | 提示核查/降权。
5. 短词分面与精炼输出：
   - topic_facets 每项为 {"axis":"2-6字维度名","value":"2-8字可聚合短词"}（最多3项，严禁写长句）。
   - atomic_claims 为 1-4 条 {"aspect":"2-6字具体议题切面或具体选项","claim":"极简独立论点","polarity":"正面|中性/条件|负面"}（aspect 必须具体；若问题属于「什么是/选什么/推荐哪些/买什么」类选择或列举问题，aspect 与 topic_facets.value 必须直接填答主具体提名的对象/品类/选项名如「黄金」「美股指数」「核心房产」「潮汕火锅」，严禁填「资产定义」「资产选择」「资产标的」「资产类别」「论证依据」「问题回应」「核心观点」等空泛元词）。
   - one_line_summary 为 25-55 字客观核心结论；conditions 提炼 0-3 条简短成立前提；persona_label 用一句极简短语概括“这是谁”。

【必须严格遵守的 Evidence-First 输出 JSON 结构示例】
{"author_profile":{"persona_evidence":"自述已开电车3年、有私桩，列出年度电费与保费明细","demographics_and_context":["有家充","3年电车车主"],"topic_facets":[{"axis":"补能条件","value":"有家充"},{"axis":"用车场景","value":"日常通勤"}],"role_type":"一线亲历者/真实用户","domain_fit":"无认证但有硬核实测","interest_bias":"相对中立","experience_depth":"长期重度/多轮追更"},"content_analysis":{"stance_target":"购买新能源汽车","one_line_summary":"3年有家充电车老车主算清年度总账后认为，日常通勤为主且有私桩时电车明显更省心省钱。","conditions":["具备私人家充桩","日常通勤为主"],"atomic_claims":[{"aspect":"用车成本","claim":"家充年电费不足千元，综合保费仍低于同级油车","polarity":"正面"}],"stance":"有条件支持","evidence_type":["一手账单/量化数据","个人经历/个案叙述"],"content_authenticity":"高原创亲历","emotion_level":2,"info_density":5},"comment_crosscheck":{"comment_delta":["同款车主补充冬季续航约打七折，但有私桩影响不大"],"comment_signal":"同经历交叉印证","vote_comment_ratio_hint":"高赞认同型","credibility_adjustment":"增强可信"},"persona_query_index":{"persona_label":"有私桩且给出年度细账的3年电车老车主","searchable_tags":["一线亲历者","有家充","电车车主","日常通勤","有条件支持"]}}"""

_VALID_ROLES = {
    "一线亲历者/真实用户", "行业从业者/内部人士", "专业人士/学术研究者",
    "自媒体/测评/营销号", "潜在决策者/选购观望中", "旁观者/吃瓜路人", "身份不明",
}
_VALID_FITS = {"本领域专业认证", "跨领域认证", "无认证但有硬核实测", "普通经验分享", "无背景泛谈"}
_VALID_BIAS = {"相对中立", "利益相关/软文引流嫌疑", "维权/避雷吐槽", "品牌/阵营拥趸", "纯情绪宣泄"}
_VALID_DEPTH = {"长期重度/多轮追更", "明确一手亲历", "短期体验/浅尝", "二手转述/身边案例", "参数搬运/云评测", "无实证信息"}
_VALID_STANCES = {
    "明确支持/推荐", "有条件支持", "中立权衡/视情况", "有条件反对/慎选",
    "明确反对/劝退", "客观陈述/经历分享", "质疑问题前提/转移焦点",
}
_VALID_AUTH = {"高原创亲历", "常规个人观点", "模板化/参数搬运/软文感", "疑似AI生成水文"}
_VALID_CSIG = {"同经历交叉印证", "补充盲区/指出缺点", "质疑打脸/明显反驳", "正反争议分化", "常规互动/无实质增量", "暂无评论"}
_VALID_CRED = {"增强可信", "保持中性", "提示核查/降权"}


def _normalize_llm_tags(parsed: dict, raw: dict, target_title: str) -> dict | None:
    """防御性归一化通用 LLM 输出，确保 100% 匹配前端渲染契约并零崩溃。"""
    if not isinstance(parsed, dict):
        return None
    ap = parsed.get("author_profile")
    ca = parsed.get("content_analysis")
    pqi = parsed.get("persona_query_index")
    if not (isinstance(ap, dict) and isinstance(ca, dict) and isinstance(pqi, dict)):
        return None
    cc = parsed.get("comment_crosscheck") if isinstance(parsed.get("comment_crosscheck"), dict) else {}

    def pick(val, valid_set, default):
        s = str(val or "").strip()
        if s in valid_set:
            return s
        for cand in valid_set:
            if s and (s in cand or cand.split("/")[0] in s):
                return cand
        return default

    def clamp_int(val, default=3):
        try:
            return max(1, min(5, int(round(float(val)))))
        except Exception:
            return default

    role_type = pick(ap.get("role_type"), _VALID_ROLES, "旁观者/吃瓜路人")
    domain_fit = pick(ap.get("domain_fit"), _VALID_FITS, "无背景泛谈")
    interest_bias = pick(ap.get("interest_bias"), _VALID_BIAS, "相对中立")
    exp_depth = pick(ap.get("experience_depth"), _VALID_DEPTH, "无实证信息")
    demo = [str(x).strip() for x in (ap.get("demographics_and_context") or []) if str(x).strip()][:6]
    facets = []
    for f in (ap.get("topic_facets") or []):
        if isinstance(f, dict) and f.get("axis") and f.get("value"):
            facets.append({"axis": str(f["axis"]).strip()[:10], "value": str(f["value"]).strip()[:12]})
        if len(facets) >= 4:
            break

    stance = pick(ca.get("stance"), _VALID_STANCES, "中立权衡/视情况")
    auth = pick(ca.get("content_authenticity"), _VALID_AUTH, "常规个人观点")
    emo = clamp_int(ca.get("emotion_level"), 3)
    den = clamp_int(ca.get("info_density"), 3)
    summary = str(ca.get("one_line_summary") or "").strip()[:120] or (raw.get("content_text") or "")[:55]
    conds = [str(x).strip() for x in (ca.get("conditions") or []) if str(x).strip()][:4]
    claims = []
    for c in (ca.get("atomic_claims") or []):
        if isinstance(c, dict) and c.get("claim"):
            pol = str(c.get("polarity") or "中性/条件").strip()
            if pol not in ("正面", "中性/条件", "负面"):
                pol = "正面" if "正" in pol else ("负面" if "负" in pol else "中性/条件")
            claims.append({
                "aspect": str(c.get("aspect") or "核心观点").strip()[:12],
                "claim": str(c["claim"]).strip()[:120],
                "polarity": pol,
            })
        if len(claims) >= 5:
            break
    if not claims:
        claims = [{"aspect": "核心观点", "claim": summary, "polarity": "中性/条件"}]

    has_comments = bool(raw.get("top_comments"))
    c_sig = pick(cc.get("comment_signal"), _VALID_CSIG, "常规互动/无实质增量" if has_comments else "暂无评论")
    if not has_comments:
        c_sig = "暂无评论"
        c_delta = []
        c_cred = "保持中性"
    else:
        c_delta = [str(x).strip() for x in (cc.get("comment_delta") or []) if str(x).strip()][:4]
        c_cred = pick(cc.get("credibility_adjustment"), _VALID_CRED, "保持中性")

    persona_label = str(pqi.get("persona_label") or "").strip()[:48] or f"{role_type.split('/')[0]}视角"
    s_tags = [str(x).strip() for x in (pqi.get("searchable_tags") or []) if str(x).strip()][:8]

    return {
        "author_profile": {
            "role_type": role_type,
            "domain_fit": domain_fit,
            "interest_bias": interest_bias,
            "experience_depth": exp_depth,
            "demographics_and_context": demo,
            "topic_facets": facets,
            "persona_evidence": str(ap.get("persona_evidence") or "").strip()[:120],
        },
        "content_analysis": {
            "stance_target": str(ca.get("stance_target") or target_title).strip()[:36],
            "stance": stance,
            "conditions": conds,
            "evidence_type": [str(x).strip() for x in (ca.get("evidence_type") or []) if str(x).strip()][:3] or ["类比推理/主观判断"],
            "content_authenticity": auth,
            "emotion_level": emo,
            "info_density": den,
            "one_line_summary": summary,
            "atomic_claims": claims,
        },
        "comment_crosscheck": {
            "comment_signal": c_sig,
            "vote_comment_ratio_hint": str(cc.get("vote_comment_ratio_hint") or "常规互动").strip(),
            "comment_delta": c_delta,
            "credibility_adjustment": c_cred,
        },
        "persona_query_index": {
            "persona_label": persona_label,
            "searchable_tags": s_tags or [role_type.split("/")[0]],
        },
    }


def _format_student_user_input(raw: dict, target_title: str) -> str:
    comments = raw.get("top_comments") or []
    comments_str = "\n".join(f"- {c}" for c in comments) if comments else "（无精选评论）"
    target_line = f"【立场锚定宾语】{target_title}\n" if target_title else ""
    return (
        f"【问题/标题】{raw.get('title', '')}\n"
        f"{target_line}"
        f"【类型】{raw.get('content_type', 'Answer')} | 【发布/编辑】{raw.get('create_date', '')} / {raw.get('edit_date', '')}\n"
        f"【作者】{raw.get('author_name', '')} | 【官方认证】{raw.get('author_badge_text') or '无'} | 【权威度】{raw.get('authority_level', '')}\n"
        f"【作者简介】{raw.get('author_headline') or '无'}\n"
        f"【互动】赞同 {raw.get('vote_up_count', 0)} / 评论 {raw.get('comment_count', 0)}\n"
        f"【正文】\n{(raw.get('content_text') or '')[:1400]}\n"
        f"【精选评论】\n{comments_str}"
    )


def _llm_tag_live_answer(raw: dict, target_title: str, llm_base: str, llm_key: str, llm_model: str) -> dict | None:
    is_student = any(k in llm_model.lower() for k in ("zhihulens", "v04", "v03", "lora"))
    sys_msg = STUDENT_SYSTEM_PROMPT if is_student else GENERIC_LLM_SYSTEM_PROMPT
    user_msg = _format_student_user_input(raw, target_title)
    body: dict[str, Any] = {
        "model": llm_model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
    }
    if not is_student:
        body["response_format"] = {"type": "json_object"}

    def _call(req_body: dict) -> dict | None:
        req = urllib.request.Request(
            llm_base.rstrip("/") + "/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {llm_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=35) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = re.sub(r"<think>.*?</think>", "", data["choices"][0]["message"]["content"], flags=re.S).strip()
        m = re.search(r"\{[\s\S]*\}", content)
        if not m:
            return None
        return _normalize_llm_tags(json.loads(m.group(0)), raw, target_title)

    try:
        return _call(body)
    except Exception:
        # 若个别兼容端点不支持 response_format=json_object，自动去掉该字段重试一次
        if "response_format" in body:
            body.pop("response_format", None)
            try:
                return _call(body)
            except Exception:
                return None
        return None


def _extract_related_questions(s_items: list[dict]) -> list[dict]:
    seen_qids: set[str] = set()
    out: list[dict] = []
    for it in s_items:
        u = str(it.get("Url") or "")
        m = re.search(r"zhihu\.com/question/(\d+)", u)
        if not m:
            continue
        qid = m.group(1)
        if qid in seen_qids:
            continue
        seen_qids.add(qid)
        title = re.sub(r"\s*[-–—]\s*知乎\s*$", "", _clean_zhihu_text(it.get("Title") or "")).strip()
        out.append({
            "qid": qid,
            "title": title or f"知乎问题 #{qid}",
            "url": f"https://www.zhihu.com/question/{qid}",
        })
        if len(out) >= 3:
            break
    return out


def _infer_title_from_summaries_llm(summaries: list[str], qid: str) -> str:
    """当用户直接粘贴冷门问题链接且知乎搜索未返回标题时，根据前几条回答摘要反推中文问题标题。"""
    llm_key = os.environ.get("LLM_API_KEY", "").strip()
    llm_base = os.environ.get("LLM_BASE_URL", "").strip()
    llm_model = os.environ.get("LLM_MODEL", "").strip()
    if not (llm_key and llm_base and llm_model and summaries):
        return ""
    snippet = "\n".join(f"{i+1}. {s[:180]}" for i, s in enumerate(summaries[:5]))
    body = {
        "model": llm_model,
        "temperature": 0.0,
        "max_tokens": 60,
        "messages": [
            {
                "role": "system",
                "content": "根据给出的几条知乎回答摘要，提炼出最贴合的原知乎问题标题（10-28字，以问号结尾，不要加引号或多余说明）。",
            },
            {"role": "user", "content": snippet},
        ],
    }
    try:
        req = urllib.request.Request(
            llm_base.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {llm_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = re.sub(r"<think>.*?</think>", "", data["choices"][0]["message"]["content"], flags=re.S).strip()
        out = out.splitlines()[0].strip().strip("「」《》\"'“”")
        if 6 <= len(out) <= 45:
            return out
    except Exception:
        pass
    return ""


def _fetch_live_raw_records(
    url_or_query: str,
    limit: int = 100,
    start_offset: int = 0,
    known_title: str = "",
) -> dict:
    """通用抓取层：支持知乎问题 URL/ID 分页拉全量，或自然语言关键词检索并提取关联问题。"""
    raw_in = (url_or_query or "").strip()
    if len(raw_in) < 2:
        raise ValueError("请输入知乎问题链接（如 https://www.zhihu.com/question/397751632）或任意搜索关键词。")

    cache_key, qid = cache_store.normalize_cache_key(raw_in)
    raw_records: list[dict] = []
    search_enriched_cnt = 0
    q_url = ""
    is_end = True
    next_offset = 0
    total_hint = 0
    related_questions: list[dict] = []

    if qid:
        q_url = f"https://www.zhihu.com/question/{qid}"
        pag = _fetch_question_answers_paginated(
            q_url,
            start_offset=start_offset,
            target_count=min(max(int(limit), 10), 1000),
        )
        qa_items = pag["items"]
        is_end = bool(pag["is_end"])
        next_offset = int(pag["next_offset"] or 0)
        total_hint = int(pag["total_hint"] or 0)
        if not qa_items and start_offset == 0:
            raise RuntimeError("未从知乎接口获取到该问题下的有效回答摘要，请确认问题链接是否正确。")

        search_enriched: dict[str, dict] = {}
        inferred_title = re.sub(r"\s*[-–—]\s*知乎\s*$", "", (known_title or "")).strip()
        if inferred_title.startswith("知乎问题 #"):
            inferred_title = ""
        if start_offset == 0 and qa_items:
            token_set = {str(x.get("ContentToken") or "") for x in qa_items}
            snips = [_clean_zhihu_text(x.get("Summary") or "")[:28] for x in qa_items[:3]]
            q_tries = [qid] + [s for s in snips if len(s) >= 8]
            for q_try in q_tries:
                if not q_try:
                    continue
                s_items = _fetch_zhihu_search_official(q_try, count=10)
                for it in s_items:
                    u = str(it.get("Url") or "")
                    t = _clean_zhihu_text(it.get("Title") or "")
                    cid = str(it.get("ContentID") or "")
                    if f"/question/{qid}" in u or (cid and cid in token_set):
                        if t and not inferred_title:
                            inferred_title = t
                        if cid:
                            search_enriched[cid] = it
                if inferred_title and search_enriched:
                    break
            if not inferred_title:
                inferred_title = _infer_title_from_summaries_llm(
                    [_clean_zhihu_text(x.get("Summary") or "") for x in qa_items[:5] if x.get("Summary")],
                    qid,
                )
        search_enriched_cnt = len(search_enriched)
        clean_title = re.sub(r"\s*[-–—]\s*知乎\s*$", "", inferred_title).strip() if inferred_title else f"知乎问题 #{qid}"
        short_dom_title = clean_title[:12] + ("…" if len(clean_title) > 12 else "")
        domain_name = f"实时透视·{short_dom_title}"

        seen_tokens: set[str] = set()
        for it in qa_items:
            token = str(it.get("ContentToken") or "").strip()
            summary = _clean_zhihu_text(it.get("Summary") or "")
            if not token or not summary or token in seen_tokens:
                continue
            seen_tokens.add(token)
            rich = search_enriched.get(token) or {}
            comments = [
                _clean_zhihu_text(c.get("Content") or "")
                for c in (rich.get("CommentInfoList") or [])
                if c.get("Content")
            ][:5]
            edit_ts = rich.get("EditTime")
            c_date = time.strftime("%Y-%m-%d", time.localtime(edit_ts)) if isinstance(edit_ts, (int, float)) and edit_ts > 0 else ""
            content_full = _clean_zhihu_text(rich.get("ContentText") or "")
            raw_records.append({
                "sample_id": f"LiveQ{qid}_Ans_{token}",
                "domain": domain_name,
                "query": clean_title,
                "title": clean_title,
                "content_type": it.get("ContentType") or "Answer",
                "url": it.get("Url") or f"{q_url}/answer/{token}",
                "author_name": (rich.get("AuthorName") or f"知乎答主_{token[-4:]}").strip(),
                "author_headline": (rich.get("AuthorHeadline") or "").strip(),
                "author_badge_text": (rich.get("AuthorBadgeText") or "").strip(),
                "authority_level": str(rich.get("AuthorityLevel") or ""),
                "vote_up_count": int(rich.get("VoteUpCount") or 0),
                "comment_count": int(rich.get("CommentCount") or 0),
                "create_date": c_date,
                "edit_date": c_date,
                "content_text": content_full if len(content_full) > len(summary) else summary,
                "top_comments": comments,
            })
    else:
        clean_title = raw_in
        short_dom_title = clean_title[:12] + ("…" if len(clean_title) > 12 else "")
        domain_name = f"实时透视·{short_dom_title}"
        s_items = _fetch_zhihu_search_official(clean_title, count=10)
        if not s_items:
            raise RuntimeError(f"未搜索到与「{clean_title}」相关的知乎回答，请尝试换一组关键词。")
        related_questions = _extract_related_questions(s_items)
        seen_cids: set[str] = set()
        for idx, it in enumerate(s_items):
            cid = str(it.get("ContentID") or f"s{idx}").strip()
            content_full = _clean_zhihu_text(it.get("ContentText") or "")
            if not content_full or cid in seen_cids:
                continue
            seen_cids.add(cid)
            comments = [
                _clean_zhihu_text(c.get("Content") or "")
                for c in (it.get("CommentInfoList") or [])
                if c.get("Content")
            ][:5]
            edit_ts = it.get("EditTime")
            c_date = time.strftime("%Y-%m-%d", time.localtime(edit_ts)) if isinstance(edit_ts, (int, float)) and edit_ts > 0 else ""
            raw_records.append({
                "sample_id": f"LiveS_{abs(hash(clean_title)) % 100000}_{cid}",
                "domain": domain_name,
                "query": clean_title,
                "title": _clean_zhihu_text(it.get("Title") or clean_title),
                "content_type": it.get("ContentType") or "Answer",
                "url": it.get("Url") or "",
                "author_name": (it.get("AuthorName") or "知乎匿名答主").strip(),
                "author_headline": (it.get("AuthorHeadline") or "").strip(),
                "author_badge_text": (it.get("AuthorBadgeText") or "").strip(),
                "authority_level": str(it.get("AuthorityLevel") or ""),
                "vote_up_count": int(it.get("VoteUpCount") or 0),
                "comment_count": int(it.get("CommentCount") or 0),
                "create_date": c_date,
                "edit_date": c_date,
                "content_text": content_full,
                "top_comments": comments,
            })
        search_enriched_cnt = len(raw_records)

    if not raw_records and start_offset == 0:
        raise RuntimeError("拉取到的回答内容均为空，暂时无法透视该主题。")

    # 优先把含评论/高赞/较长的高信息回答排前面，让首屏前 5 条质量拉满
    raw_records.sort(
        key=lambda r: (
            1 if r.get("top_comments") else 0,
            int(r.get("vote_up_count") or 0),
            len(r.get("content_text") or ""),
        ),
        reverse=True,
    )
    return {
        "cache_key": cache_key,
        "domain_name": domain_name,
        "qid": qid,
        "q_url": q_url,
        "clean_title": clean_title,
        "raw_records": raw_records,
        "search_enriched_cnt": search_enriched_cnt,
        "is_end": is_end,
        "next_offset": next_offset,
        "total_hint": total_hint,
        "related_questions": related_questions,
    }


def _resolve_live_tagger(clean_title: str):
    llm_key = os.environ.get("LLM_API_KEY", "").strip()
    llm_base = os.environ.get("LLM_BASE_URL", "").strip()
    llm_model = os.environ.get("LLM_MODEL", "").strip()
    use_llm = bool(llm_key and llm_base and llm_model)
    is_student = use_llm and any(k in llm_model.lower() for k in ("zhihulens", "v04", "v03", "lora"))
    workers = 4 if is_student else (16 if use_llm else 1)
    if use_llm:
        lbl_source = f"实时小模型精标 ({llm_model})" if is_student else f"实时大模型精标 ({llm_model})"
    else:
        lbl_source = "实时快速结构化引擎（配置 v0.4 小模型 LLM_BASE_URL 自动切换精标）"

    def tag_one(rec: dict) -> dict:
        tags = None
        if use_llm:
            tags = _llm_tag_live_answer(rec, clean_title, llm_base, llm_key, llm_model)
        if tags is None:
            tags = _heuristic_tag_live_answer(rec, clean_title)
        return {"raw": rec, "tags": tags}

    return use_llm, workers, lbl_source, tag_one


def _compute_stance_pcts(rows: list[dict]) -> tuple[float, float, float]:
    if not rows:
        return 0.0, 0.0, 0.0
    pro = con = mid = 0
    for r in rows:
        st = resolve_canonical_stance(r)
        if st in ("明确支持/推荐", "有条件支持"):
            pro += 1
        elif st in ("明确反对/劝退", "有条件反对/慎选"):
            con += 1
        else:
            mid += 1
    tot = max(1, pro + con + mid)
    pro_p = round(pro / tot * 100, 1)
    con_p = round(con / tot * 100, 1)
    mid_p = round(max(0.0, 100.0 - pro_p - con_p), 1)
    return pro_p, mid_p, con_p


def _persist_live_topic(
    cache_key: str,
    domain_name: str,
    title: str,
    qid: str,
    q_url: str,
    rows: list[dict],
    spec: dict[str, Any],
    lbl_source: str,
    is_complete: bool,
    next_offset: int,
    total_hint: int,
) -> bool:
    pro_p, mid_p, con_p = _compute_stance_pcts(rows)
    return cache_store.upsert_topic(
        cache_key=cache_key,
        domain_name=domain_name,
        title=title,
        qid=qid,
        question_url=q_url,
        rows=rows,
        stance_spec=spec,
        label_source=lbl_source,
        is_complete=is_complete,
        next_offset=next_offset,
        total_hint=total_hint,
        pro_pct=pro_p,
        mid_pct=mid_p,
        con_pct=con_p,
    )


def list_shared_topics(limit: int = 30) -> list[dict]:
    return cache_store.list_summaries(limit=limit, min_items=5)


def start_live_job(
    url_or_query: str,
    limit: int = 500,
    force_refresh: bool = False,
    continue_from_cache: bool = False,
    hide_pure_emotion: bool = True,
    session_id: str = "",
    known_title: str = "",
) -> dict:
    """
    异步全量透视任务入口（免疫 CloudBase 60 秒网关超时 + 共享持久化缓存秒开）：
    - 命中缓存且未要求强制刷新/续拉时，直接 0 成本秒返结果；
    - 否则启动后台线程并发翻页+打标，前端通过 /api/live_job/<job_id> 短轮询渐进渲染。
    """
    raw_in = (url_or_query or "").strip()
    passed_title = re.sub(r"\s*[-–—]\s*知乎\s*$", "", (known_title or "")).strip()
    if len(raw_in) < 2:
        raise ValueError("请输入知乎问题链接（如 https://www.zhihu.com/question/397751632）或任意搜索关键词。")
    limit = min(max(int(limit or 500), 10), 1000)
    cache_key, qid = cache_store.normalize_cache_key(raw_in)

    # 1) 优先查持久化缓存（零 API 费、零知乎额度、毫秒级秒开）
    cached_rec = cache_store.get_by_key(cache_key)
    if cached_rec and cached_rec.get("rows") and not force_refresh and not continue_from_cache:
        # 若旧缓存误存了「知乎问题 #数字」，且本次带了真实标题，顺手自动修复
        if passed_title and str(cached_rec.get("title") or "").startswith("知乎问题 #"):
            cached_rec["title"] = passed_title
        dom = _hydrate_from_cached_record(cached_rec, bump_view=True)
        if dom:
            snap = analyze_data(domain=dom, hide_pure_emotion=hide_pure_emotion, session_id=session_id)
            return {
                "status": "cached",
                "cache_hit": True,
                "cache_key": cache_key,
                "domain": dom,
                "title": cached_rec.get("title") or passed_title or raw_in,
                "qid": cached_rec.get("qid") or qid,
                "question_url": cached_rec.get("question_url") or "",
                "count": len(cached_rec["rows"]),
                "is_complete": bool(cached_rec.get("is_complete", True)),
                "next_offset": int(cached_rec.get("next_offset") or 0),
                "total_hint": int(cached_rec.get("total_hint") or 0),
                "label_source": cached_rec.get("label_source") or "社区共享缓存",
                "time_ago": cached_rec.get("time_ago") or "近期",
                "snapshot": snap,
            }

    # 2) 若同一 cache_key 已有运行中的任务，直接复用，防止并发重复扣费
    now = time.time()
    with _LIVE_LOCK:
        # 清理超过 30 分钟的已完成旧任务
        for jid in list(_LIVE_JOBS.keys()):
            if now - _LIVE_JOBS[jid].get("updated_ts", now) > 1800 and _LIVE_JOBS[jid].get("status") in ("done", "error"):
                _LIVE_JOBS.pop(jid, None)
        existing_jid = _ACTIVE_JOB_BY_KEY.get(cache_key)
        if existing_jid and existing_jid in _LIVE_JOBS and _LIVE_JOBS[existing_jid].get("status") in ("fetching", "tagging"):
            j = _LIVE_JOBS[existing_jid]
            return {
                "status": j["status"],
                "job_id": existing_jid,
                "cache_hit": False,
                "cache_key": cache_key,
                "domain": j.get("domain", ""),
                "title": j.get("title", passed_title or raw_in),
                "done": j.get("done", 0),
                "total": j.get("total", 0),
                "message": j.get("message", "任务正在进行中…"),
            }

        job_id = secrets.token_hex(8)
        job: dict[str, Any] = {
            "job_id": job_id,
            "cache_key": cache_key,
            "status": "fetching",
            "message": "正在连接知乎开放平台分页拉取回答…",
            "domain": (cached_rec or {}).get("domain", ""),
            "title": passed_title or (cached_rec or {}).get("title") or raw_in,
            "qid": qid,
            "question_url": f"https://www.zhihu.com/question/{qid}" if qid else "",
            "done": len((cached_rec or {}).get("rows") or []) if continue_from_cache else 0,
            "total": 0,
            "pct": 0,
            "is_complete": False,
            "next_offset": int((cached_rec or {}).get("next_offset") or 0) if continue_from_cache else 0,
            "total_hint": int((cached_rec or {}).get("total_hint") or 0) if continue_from_cache else 0,
            "related_questions": [],
            "label_source": "",
            "error": "",
            "created_ts": now,
            "updated_ts": now,
        }
        _LIVE_JOBS[job_id] = job
        _ACTIVE_JOB_BY_KEY[cache_key] = job_id

    def _worker():
        try:
            existing_rows: list[dict] = []
            start_offset = 0
            worker_title = passed_title
            if continue_from_cache and cached_rec and cached_rec.get("rows"):
                existing_rows = list(cached_rec["rows"])
                start_offset = int(cached_rec.get("next_offset") or 0)
                if not worker_title:
                    worker_title = str(cached_rec.get("title") or "")
                if cached_rec.get("is_complete") or start_offset <= 0:
                    dom = _hydrate_from_cached_record(cached_rec, bump_view=False) or cached_rec["domain"]
                    with _LIVE_LOCK:
                        job.update({
                            "status": "done",
                            "domain": dom,
                            "title": worker_title or cached_rec.get("title") or raw_in,
                            "done": len(existing_rows),
                            "total": len(existing_rows),
                            "pct": 100,
                            "is_complete": True,
                            "next_offset": 0,
                            "message": f"该问题已拉取全部 {len(existing_rows)} 条有效回答",
                            "updated_ts": time.time(),
                        })
                    return

            fetched = _fetch_live_raw_records(
                raw_in,
                limit=limit,
                start_offset=start_offset,
                known_title=worker_title,
            )
            domain_name = (cached_rec["domain"] if (continue_from_cache and cached_rec and cached_rec.get("domain")) else fetched["domain_name"])
            clean_title = fetched["clean_title"]
            # 确保增量记录的 domain 字段与已有缓存完全一致
            for rec in fetched["raw_records"]:
                rec["domain"] = domain_name
            seen_ids = {r["raw"]["sample_id"] for r in existing_rows}
            new_raws = [rec for rec in fetched["raw_records"] if rec["sample_id"] not in seen_ids]

            spec = (cached_rec.get("stance_spec") if (continue_from_cache and cached_rec) else None) or _infer_live_stance_spec(clean_title)
            use_llm, workers, lbl_source, tag_one = _resolve_live_tagger(clean_title)
            total_target = len(existing_rows) + len(new_raws)

            with _LIVE_LOCK:
                job.update({
                    "status": "tagging",
                    "domain": domain_name,
                    "title": clean_title,
                    "qid": fetched["qid"],
                    "question_url": fetched["q_url"],
                    "done": len(existing_rows),
                    "total": total_target,
                    "pct": round(len(existing_rows) / max(1, total_target) * 100),
                    "is_complete": fetched["is_end"],
                    "next_offset": fetched["next_offset"],
                    "total_hint": fetched["total_hint"] or job.get("total_hint", 0),
                    "related_questions": fetched["related_questions"],
                    "label_source": lbl_source,
                    "message": f"已获取 {total_target} 条真实回答（本次新增 {len(new_raws)} 条），正在并行结构化透视…",
                    "updated_ts": time.time(),
                })

            tagged_rows = list(existing_rows)
            meta_base = {
                "cache_key": cache_key,
                "qid": fetched["qid"],
                "question_url": fetched["q_url"],
                "title": clean_title,
                "is_complete": fetched["is_end"],
                "next_offset": fetched["next_offset"],
                "total_hint": fetched["total_hint"] or job.get("total_hint", 0),
                "related_questions": fetched["related_questions"],
                "from_cache": False,
                "time_ago": "刚刚",
            }
            if tagged_rows:
                _store_live_topic(domain_name, list(tagged_rows), spec, lbl_source, meta=meta_base)

            if new_raws:
                last_checkpoint = len(tagged_rows)
                if use_llm:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        futs = [ex.submit(tag_one, rec) for rec in new_raws]
                        for fut in as_completed(futs):
                            tagged_rows.append(fut.result())
                            done_cnt = len(tagged_rows)
                            if (done_cnt <= 5) or (done_cnt % 4 == 0) or (done_cnt == total_target):
                                _store_live_topic(domain_name, list(tagged_rows), spec, lbl_source, meta=meta_base)
                                with _LIVE_LOCK:
                                    job.update({
                                        "done": done_cnt,
                                        "total": total_target,
                                        "pct": round(done_cnt / max(1, total_target) * 100),
                                        "message": f"实时结构化透视中：{done_cnt} / {total_target} 条…",
                                        "updated_ts": time.time(),
                                    })
                            # 每新增 50 条做一次中途持久化，防长任务中断丢进度
                            if done_cnt - last_checkpoint >= 50:
                                last_checkpoint = done_cnt
                                _persist_live_topic(
                                    cache_key, domain_name, clean_title, fetched["qid"], fetched["q_url"],
                                    list(tagged_rows), spec, lbl_source,
                                    is_complete=False, next_offset=fetched["next_offset"],
                                    total_hint=meta_base["total_hint"],
                                )
                else:
                    for rec in new_raws:
                        tagged_rows.append(tag_one(rec))
                        done_cnt = len(tagged_rows)
                        if (done_cnt % 5 == 0) or (done_cnt == total_target):
                            _store_live_topic(domain_name, list(tagged_rows), spec, lbl_source, meta=meta_base)
                            with _LIVE_LOCK:
                                job.update({
                                    "done": done_cnt,
                                    "total": total_target,
                                    "pct": round(done_cnt / max(1, total_target) * 100),
                                    "updated_ts": time.time(),
                                })

            _store_live_topic(domain_name, list(tagged_rows), spec, lbl_source, meta=meta_base)
            persisted = _persist_live_topic(
                cache_key, domain_name, clean_title, fetched["qid"], fetched["q_url"],
                list(tagged_rows), spec, lbl_source,
                is_complete=fetched["is_end"], next_offset=fetched["next_offset"],
                total_hint=meta_base["total_hint"],
            )
            with _LIVE_LOCK:
                job.update({
                    "status": "done",
                    "done": len(tagged_rows),
                    "total": len(tagged_rows),
                    "pct": 100,
                    "persisted": persisted,
                    "message": (
                        f"透视完成，共 {len(tagged_rows)} 条（已存入社区共享库，后续访问 0 费用秒开）"
                        if persisted
                        else f"透视完成，共 {len(tagged_rows)} 条"
                    ),
                    "updated_ts": time.time(),
                })
        except Exception as e:
            with _LIVE_LOCK:
                job.update({
                    "status": "error",
                    "error": str(e),
                    "message": str(e),
                    "updated_ts": time.time(),
                })
        finally:
            with _LIVE_LOCK:
                if _ACTIVE_JOB_BY_KEY.get(cache_key) == job_id:
                    _ACTIVE_JOB_BY_KEY.pop(cache_key, None)

    threading.Thread(target=_worker, daemon=True).start()
    return {
        "status": "fetching",
        "job_id": job_id,
        "cache_hit": False,
        "cache_key": cache_key,
        "title": raw_in,
        "message": "已启动异步透视任务…",
    }


def get_live_job_status(
    job_id: str,
    last_done: int = -1,
    session_id: str = "",
    hide_pure_emotion: bool = True,
) -> dict:
    with _LIVE_LOCK:
        job = dict(_LIVE_JOBS.get(job_id) or {})
    if not job:
        return {"status": "not_found", "error": "任务不存在或已过期，请重新发起透视。"}

    dom = job.get("domain", "")
    done = int(job.get("done") or 0)
    status = job.get("status", "fetching")
    need_snap = bool(dom and done > 0 and (done > last_done or status == "done"))
    if need_snap:
        job["snapshot"] = analyze_data(
            domain=dom,
            hide_pure_emotion=hide_pure_emotion,
            session_id=session_id,
        )
    return job


def analyze_live_question(url_or_query: str, limit: int = 35) -> dict:
    """同步版通用实时透视（向后兼容 POST /api/analyze_live_url，自动命中并写入持久化缓存）。"""
    cache_key, _ = cache_store.normalize_cache_key(url_or_query)
    cached_rec = cache_store.get_by_key(cache_key)
    if cached_rec and cached_rec.get("rows"):
        dom = _hydrate_from_cached_record(cached_rec, bump_view=True)
        if dom:
            return {
                "domain": dom,
                "question_id": cached_rec.get("qid", ""),
                "question_url": cached_rec.get("question_url", ""),
                "title": cached_rec.get("title", ""),
                "count": len(cached_rec["rows"]),
                "enriched_count": len(cached_rec["rows"]),
                "label_source": cached_rec.get("label_source", "社区共享缓存"),
                "cache_hit": True,
            }

    fetched = _fetch_live_raw_records(url_or_query, limit=limit)
    domain_name = fetched["domain_name"]
    clean_title = fetched["clean_title"]
    raw_records = fetched["raw_records"]
    spec = _infer_live_stance_spec(clean_title)
    use_llm, workers, lbl_source, tag_one = _resolve_live_tagger(clean_title)

    if use_llm:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            tagged_rows = list(ex.map(tag_one, raw_records))
    else:
        tagged_rows = [tag_one(r) for r in raw_records]

    meta_base = {
        "cache_key": cache_key,
        "qid": fetched["qid"],
        "question_url": fetched["q_url"],
        "title": clean_title,
        "is_complete": fetched["is_end"],
        "next_offset": fetched["next_offset"],
        "total_hint": fetched["total_hint"],
        "related_questions": fetched["related_questions"],
        "from_cache": False,
    }
    _store_live_topic(domain_name, tagged_rows, spec, lbl_source, meta=meta_base)
    _persist_live_topic(
        cache_key, domain_name, clean_title, fetched["qid"], fetched["q_url"],
        tagged_rows, spec, lbl_source,
        is_complete=fetched["is_end"], next_offset=fetched["next_offset"],
        total_hint=fetched["total_hint"],
    )
    return {
        "domain": domain_name,
        "question_id": fetched["qid"],
        "question_url": fetched["q_url"],
        "title": clean_title,
        "count": len(tagged_rows),
        "enriched_count": fetched["search_enriched_cnt"],
        "label_source": lbl_source,
        "cache_hit": False,
    }


def stream_live_question(
    url_or_query: str,
    limit: int = 30,
    session_id: str = "",
    hide_pure_emotion: bool = True,
):
    """
    SSE 流式渐进透视生成器（兼容旧入口，优先命中社区持久化缓存，新透视自动落库）。
    """
    try:
        cache_key, _ = cache_store.normalize_cache_key(url_or_query)
        cached_rec = cache_store.get_by_key(cache_key)
        if cached_rec and cached_rec.get("rows"):
            dom = _hydrate_from_cached_record(cached_rec, bump_view=True)
            if dom:
                snap = analyze_data(domain=dom, hide_pure_emotion=hide_pure_emotion, session_id=session_id)
                yield {
                    "event": "progress",
                    "domain": dom,
                    "title": cached_rec.get("title", ""),
                    "done": len(cached_rec["rows"]),
                    "total": len(cached_rec["rows"]),
                    "pct": 100,
                    "question_url": cached_rec.get("question_url", ""),
                    "label_source": cached_rec.get("label_source", "社区共享缓存"),
                    "cache_hit": True,
                    "snapshot": snap,
                }
                yield {
                    "event": "done",
                    "domain": dom,
                    "title": cached_rec.get("title", ""),
                    "count": len(cached_rec["rows"]),
                    "question_url": cached_rec.get("question_url", ""),
                    "label_source": cached_rec.get("label_source", "社区共享缓存"),
                    "cache_hit": True,
                }
                return

        yield {"event": "status", "phase": "fetching", "message": "正在连接知乎开放平台拉取实时回答…"}
        fetched = _fetch_live_raw_records(url_or_query, limit=limit)
        domain_name = fetched["domain_name"]
        clean_title = fetched["clean_title"]
        raw_records = fetched["raw_records"]
        total = len(raw_records)
        spec = _infer_live_stance_spec(clean_title)
        use_llm, workers, lbl_source, tag_one = _resolve_live_tagger(clean_title)
        meta_base = {
            "cache_key": cache_key,
            "qid": fetched["qid"],
            "question_url": fetched["q_url"],
            "title": clean_title,
            "is_complete": fetched["is_end"],
            "next_offset": fetched["next_offset"],
            "total_hint": fetched["total_hint"],
            "related_questions": fetched["related_questions"],
            "from_cache": False,
        }

        yield {
            "event": "fetched",
            "domain": domain_name,
            "title": clean_title,
            "total": total,
            "question_url": fetched["q_url"],
            "label_source": lbl_source,
            "message": f"已拉取 {total} 条真实回答，正在流式结构化透视…",
        }

        tagged_rows: list[dict] = []
        first_paint = min(5, total)
        step_size = 3 if use_llm else 5

        def emit_progress():
            _store_live_topic(domain_name, list(tagged_rows), spec, lbl_source, meta=meta_base)
            snap = analyze_data(
                domain=domain_name,
                hide_pure_emotion=hide_pure_emotion,
                session_id=session_id,
            )
            return {
                "event": "progress",
                "domain": domain_name,
                "title": clean_title,
                "done": len(tagged_rows),
                "total": total,
                "pct": round(len(tagged_rows) / max(1, total) * 100),
                "question_url": fetched["q_url"],
                "label_source": lbl_source,
                "snapshot": snap,
            }

        if use_llm:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(tag_one, rec) for rec in raw_records]
                last_emitted = 0
                for fut in as_completed(futs):
                    tagged_rows.append(fut.result())
                    done = len(tagged_rows)
                    if (done == first_paint) or (done - last_emitted >= step_size) or (done == total):
                        last_emitted = done
                        yield emit_progress()
        else:
            for i in range(0, total, step_size):
                batch = raw_records[i : i + step_size]
                for rec in batch:
                    tagged_rows.append(tag_one(rec))
                yield emit_progress()
                if len(tagged_rows) < total:
                    time.sleep(0.08)

        _persist_live_topic(
            cache_key, domain_name, clean_title, fetched["qid"], fetched["q_url"],
            list(tagged_rows), spec, lbl_source,
            is_complete=fetched["is_end"], next_offset=fetched["next_offset"],
            total_hint=fetched["total_hint"],
        )
        yield {
            "event": "done",
            "domain": domain_name,
            "title": clean_title,
            "count": len(tagged_rows),
            "question_url": fetched["q_url"],
            "label_source": lbl_source,
        }
    except Exception as e:
        yield {"event": "error", "detail": str(e)}
