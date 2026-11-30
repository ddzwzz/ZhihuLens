#!/usr/bin/env python3
"""
定向群体查询与观点简并原型：
专门回答「……的人对于这个问题的回答是什么？」
支持：
- 按领域/关键词筛选人物画像（persona_label、searchable_tags、topic_facets、demographics_and_context）
- 一键过滤营销号/水文（--exclude-marketing）
- 一键过滤高情绪低干货回答（--max-emotion / --min-density）
- 输出带「群体画像摘要 + 立场分布 + 简并核心论点 + 评论区避坑/印证增量 + 原文溯源」的结构化结果
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def build_persona_haystack(tags: dict) -> str:
    ap = tags["author_profile"]
    pqi = tags["persona_query_index"]
    facets = " ".join(f"{x['axis']} {x['value']}" for x in ap.get("topic_facets", []))
    parts = [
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


def main():
    parser = argparse.ArgumentParser(description="Query Zhihu answers by fine-grained respondent persona")
    parser.add_argument("--data", default="data/gold_annotated.jsonl")
    parser.add_argument("--domain", default="", help="过滤领域，如：消费决策 / 职场规划 / 科技AI / 学业就业")
    parser.add_argument("--persona", default="", help="空格分隔的人物特征关键词，如：'真实车主 家充' 或 '被裁'")
    parser.add_argument("--exclude-marketing", action="store_true", help="过滤营销号/软文引流嫌疑")
    parser.add_argument("--max-emotion", type=int, default=5, help="情绪浓度上限 1-5")
    parser.add_argument("--min-density", type=int, default=1, help="信息干货度下限 1-5")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.data).open(encoding="utf-8") if line.strip()]
    keywords = [k.strip().lower() for k in args.persona.split() if k.strip()]

    matched = []
    for row in rows:
        raw, tags = row["raw"], row["tags"]
        if args.domain and args.domain not in raw["domain"]:
            continue
        ap = tags["author_profile"]
        ca = tags["content_analysis"]
        if args.exclude_marketing and (
            ap["role_type"] == "自媒体/测评/营销号"
            or ap["interest_bias"] == "利益相关/软文引流嫌疑"
        ):
            continue
        if ca["emotion_level"] > args.max_emotion or ca["info_density"] < args.min_density:
            continue
        haystack = build_persona_haystack(tags)
        if keywords:
            score = sum(1 for k in keywords if k in haystack)
            if score == 0:
                continue
        else:
            score = 1
        matched.append((score, row))

    matched.sort(key=lambda x: (x[0], x[1]["tags"]["content_analysis"]["info_density"]), reverse=True)

    print("=" * 72)
    print(f"群体检索条件 | 领域: {args.domain or '全部'} | 人群特征: {args.persona or '不限'} | "
          f"过滤营销号: {args.exclude_marketing} | 情绪<={args.max_emotion} | 干货>={args.min_density}")
    print(f"命中回答数: {len(matched)}")
    print("=" * 72)

    if not matched:
        print("（无匹配回答，可放宽人群特征或情绪/干货阈值）")
        return

    stances = Counter(r["tags"]["content_analysis"]["stance"] for _, r in matched)
    print("\n【立场分布】", " | ".join(f"{k}: {v}人" for k, v in stances.most_common()))

    claims_by_aspect = defaultdict(list)
    deltas = []
    print("\n【命中答主画像与一句话结论】")
    for idx, (_, row) in enumerate(matched, 1):
        raw, tags = row["raw"], row["tags"]
        ap = tags["author_profile"]
        ca = tags["content_analysis"]
        cc = tags["comment_crosscheck"]
        pqi = tags["persona_query_index"]
        print(f"\n{idx}. [{pqi['persona_label']}] ({raw['author_name']} | 立场:{ca['stance']} | 情绪:{ca['emotion_level']}/5 | 干货:{ca['info_density']}/5)")
        print(f"   - 正交画像: 角色={ap['role_type']} | 背景={ap['domain_fit']} | 倾向={ap['interest_bias']} | 深度={ap['experience_depth']}")
        if ca["conditions"]:
            print(f"   - 成立前提: {'；'.join(ca['conditions'])}")
        print(f"   - 核心结论: {ca['one_line_summary']}")
        if cc["comment_delta"]:
            print(f"   - 评论区交叉验证 [{cc['comment_signal']} / {cc['credibility_adjustment']}]: {'；'.join(cc['comment_delta'])}")
            deltas.extend(cc["comment_delta"])
        print(f"   - 原文溯源: {raw['url']}")
        for c in ca["atomic_claims"]:
            claims_by_aspect[c["aspect"]].append(f"[{c['polarity']}] {c['claim']}（{raw['author_name']}）")

    print("\n【按切面简并后的核心论点】")
    for aspect, items in claims_by_aspect.items():
        print(f"- {aspect}:")
        for it in items:
            print(f"    * {it}")

    if deltas:
        print("\n【评论区高价值补充/避坑汇总】")
        for d in deltas:
            print(f"- {d}")


if __name__ == "__main__":
    main()
