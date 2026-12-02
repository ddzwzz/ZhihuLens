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
        top_title = titles_by_domain[k].most_common(1)[0][0] if titles_by_domain[k] else (topics_by_domain[k][0] if topics_by_domain[k] else k)
        domains_list.append({
            "name": k,
            "count": v,
            "is_single": is_single,
            "question_title": top_title,
            "label_source": STUDENT_LABELED_DOMAINS.get(k, "Teacher 大模型标注"),
            "topics": topics_by_domain[k],
        })

    # 优先将有体量的单问题全景排在最前（>=15条），其次多领域全景，最后才放极少量试水样本
    domains_list.sort(
        key=lambda d: (
            2 if (d["is_single"] and d["count"] >= 15) else (1 if d["count"] >= 10 else 0),
            d["count"],
        ),
        reverse=True,
    )

    return {
        "total_samples": len(rows),
        "domains": domains_list,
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
    hide_pure_emotion: bool = False,
    exclude_marketing: bool = False,
    exclude_ai_slop: bool = False,
    max_emotion: int = 5,
    min_density: int = 1,
    only_comment_signal: bool = False,
) -> dict:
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

    # 小话题全景概览摘要
    top_aspects = [g["aspect"] for g in merged_claims[:4]]
    top_roles = [f"{r.split('/')[0]}({c}人)" for r, c in role_dist.most_common(3)]
    warn_cnt = sum(1 for a in comment_alerts if a["credibility"] == "提示核查/降权")
    good_cnt = sum(1 for a in comment_alerts if a["credibility"] == "增强可信")
    overall_b = to_bar("全量回答总对抗", overall_bar)
    topic_digest = {
        "headline": f"围绕「{stance_spec['target']}」共统计 {len(stats_rows)} 条：{stance_spec['pro_short']} {overall_b['pro_pct']}% · {stance_spec['mid_short']} {overall_b['mid_pct']}% · {stance_spec['con_short']} {overall_b['con_pct']}%",
        "who_speaks": "主力发声群体：" + ("、".join(top_roles) if top_roles else "暂无"),
        "core_focus": "高频讨论切面：" + (" / ".join(top_aspects) if top_aspects else "暂无"),
        "comment_pulse": f"评论区交叉验证：{good_cnt} 条获同经历印证，{warn_cnt} 条触发打脸/降权预警",
    }

    return {
        "total_in_scope": len(base_scope),
        "total_stats": len(stats_rows),
        "total_matched": len(reading_rows),
        "stance_spec": stance_spec,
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
            "overall": overall_b,
            "stance_breakdown": stance_breakdown,
            "by_role": role_confrontation,
            "by_length": length_confrontation,
            "contrast_radar": contrast_radar,
        },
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
            "answer": "当前知识库中未检索到完全匹配该人物特征的回答。建议放宽「过滤营销号 / 情绪上限」或尝试更通用的特征词（如：车主、被裁、家长、学生、从业者）。",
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
