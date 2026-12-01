#!/usr/bin/env python3
"""
构造 ZhihuLens Student v0.3 高质量均衡 SFT 训练集（data/train_sft_v03.jsonl）：

三大核心数据工程升级（针对 v0.2 评测短板定向优化）：
1. 【Evidence-First 键重排（零额外 Token 隐式推理）】
   JSON 对象本身无序（100% 兼容 schema/tag_schema.json），但对自回归小模型而言，键顺序决定条件概率方向：
   - author_profile：先输出 persona_evidence & demographics_and_context，再输出 role_type / domain_fit / interest_bias / experience_depth；
   - content_analysis：先输出 one_line_summary / conditions / atomic_claims，再输出 stance / evidence_type / content_authenticity / emotion_level / info_density；
   - comment_crosscheck：先输出 comment_delta，再输出 comment_signal / vote_comment_ratio_hint / credibility_adjustment。
   让小模型在不开慢速 <think> 的前提下，先抽证据、再做分类判定！

2. 【领域均衡分层采样（防止两大单题 732 条短回答淹没 8 领域长文与评论特征）】
   - 保留全部 581 条多领域深挖样本，并对「含真实评论增量」或「含认证/硬核实测」的高价值样本做 2x 上采样；
   - 对 499 条 `AI淘汰程序员` 与 233 条 `14万戒指争议` 做分层抽样（100% 保留稀有角色与高干货样本，适度下采样重复旁观者短评），既学到真实全量短回答泛化能力，又避免模型退化为盲猜「暂无评论 / 无背景泛谈 / 旁观者」。

3. 【零泄露 & 极性纠偏】
   - 严格校验与 formal_eval_chatml.jsonl（34 条）零 sample_id 重叠；
   - 对 `14万戒指争议` 样本自动纠偏隐式宾语漂移，避免训练集本身出现矛盾立场信号。
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))
from build_gold_dataset import SYSTEM_PROMPT, format_user_input, validate_annotation  # noqa: E402
import engine as web_engine  # noqa: E402


def reorder_evidence_first(tags: dict) -> dict:
    """严格保持字段值与 Schema 100% 不变，仅按「先证据/摘要 -> 后分类判定」重排 JSON 键顺序。"""
    ap = tags["author_profile"]
    ca = tags["content_analysis"]
    cc = tags["comment_crosscheck"]
    pqi = tags["persona_query_index"]

    ap_ordered = {
        "persona_evidence": ap["persona_evidence"],
        "demographics_and_context": ap["demographics_and_context"],
        "topic_facets": ap["topic_facets"],
        "role_type": ap["role_type"],
        "domain_fit": ap["domain_fit"],
        "interest_bias": ap["interest_bias"],
        "experience_depth": ap["experience_depth"],
    }
    ca_ordered = {
        "one_line_summary": ca["one_line_summary"],
        "conditions": ca["conditions"],
        "atomic_claims": ca["atomic_claims"],
        "stance": ca["stance"],
        "evidence_type": ca["evidence_type"],
        "content_authenticity": ca["content_authenticity"],
        "emotion_level": ca["emotion_level"],
        "info_density": ca["info_density"],
    }
    cc_ordered = {
        "comment_delta": cc["comment_delta"],
        "comment_signal": cc["comment_signal"],
        "vote_comment_ratio_hint": cc["vote_comment_ratio_hint"],
        "credibility_adjustment": cc["credibility_adjustment"],
    }
    pqi_ordered = {
        "persona_label": pqi["persona_label"],
        "searchable_tags": pqi["searchable_tags"],
    }
    return {
        "author_profile": ap_ordered,
        "content_analysis": ca_ordered,
        "comment_crosscheck": cc_ordered,
        "persona_query_index": pqi_ordered,
    }


def make_sft_record(raw: dict, tags: dict, split_tag: str) -> dict:
    ordered_tags = reorder_evidence_first(tags)
    return {
        "sample_id": raw["sample_id"],
        "domain": raw["domain"],
        "split_tag": split_tag,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_input(raw)},
            {"role": "assistant", "content": json.dumps(ordered_tags, ensure_ascii=False)},
        ],
    }


def main():
    rng = random.Random(20261201)
    schema = json.loads(Path("schema/tag_schema.json").read_text(encoding="utf-8"))

    # 加载纯净 Teacher 样本 ID（仅来自 train_sft_chatml.jsonl，100% 不含学生产物与评测集）
    pure_sft = [json.loads(l) for l in Path("data/train_sft_chatml.jsonl").open(encoding="utf-8") if l.strip()]
    pure_sids = {r["sample_id"] for r in pure_sft}

    eval_ids = set()
    for ep in [Path("data/eval_set_chatml.jsonl"), Path("data/formal_eval_chatml.jsonl")]:
        if ep.exists():
            for l in ep.open(encoding="utf-8"):
                if l.strip():
                    eval_ids.add(json.loads(l)["sample_id"])

    assert not (pure_sids & eval_ids), "检测到训练集与评测集存在 sample_id 重叠！"

    # 从 merged_annotated.jsonl 还原原始 raw + tags
    merged_rows = [
        json.loads(l)
        for l in Path("data/merged_annotated.jsonl").open(encoding="utf-8")
        if l.strip()
    ]
    teacher_rows = [r for r in merged_rows if r["raw"]["sample_id"] in pure_sids]
    print(f"[INFO] Loaded {len(teacher_rows)} pure Teacher records (0 student, 0 eval overlap).")

    multi_rows = []
    ai_prog_rows = []
    hot_ring_rows = []

    for r in teacher_rows:
        dom = r["raw"]["domain"]
        if dom == "超级单题·AI淘汰程序员":
            ai_prog_rows.append(r)
        elif dom == "热榜全景·14万戒指争议":
            # 纠偏开放争议题隐式宾语漂移，保持训练信号一致性
            fixed = json.loads(json.dumps(r))
            fixed["tags"]["content_analysis"]["stance"] = web_engine.resolve_canonical_stance(r)
            hot_ring_rows.append(fixed)
        else:
            multi_rows.append(r)

    final_records = []

    # 1. 多领域高质量样本（581条）：全量保留 1x + 对「含评论信号 / 含专业或跨界认证 / 含硬核实测」的高价值样本额外上采样 1x
    upsampled_multi = 0
    for r in multi_rows:
        final_records.append(make_sft_record(r["raw"], r["tags"], "multi_base"))
        ap = r["tags"]["author_profile"]
        cc = r["tags"]["comment_crosscheck"]
        has_rich_signal = (
            cc["comment_signal"] != "暂无评论"
            or ap["domain_fit"] in ("本领域专业认证", "跨领域认证", "无认证但有硬核实测")
            or ap["role_type"] in ("专业人士/学术研究者", "行业从业者/内部人士")
        )
        if has_rich_signal:
            final_records.append(make_sft_record(r["raw"], r["tags"], "multi_rich_up"))
            upsampled_multi += 1

    # 2. AI淘汰程序员（499条）：100% 保留非旁观者角色与高干货(>=3)样本，其余旁观者短评抽样 80 条（总计 ~280 条）
    ai_keep, ai_bystander_low = [], []
    for r in ai_prog_rows:
        ap = r["tags"]["author_profile"]
        ca = r["tags"]["content_analysis"]
        if ap["role_type"] != "旁观者/吃瓜路人" or ca["info_density"] >= 3 or r["tags"]["comment_crosscheck"]["comment_signal"] != "暂无评论":
            ai_keep.append(r)
        else:
            ai_bystander_low.append(r)
    rng.shuffle(ai_bystander_low)
    ai_selected = ai_keep + ai_bystander_low[:80]
    for r in ai_selected:
        final_records.append(make_sft_record(r["raw"], r["tags"], "single_ai_prog"))

    # 3. 14万戒指争议（233条）：100% 保留高干货(>=3)与非旁观者角色，其余旁观者短评抽样 45 条（总计 ~140 条）
    ring_keep, ring_bystander_low = [], []
    for r in hot_ring_rows:
        ap = r["tags"]["author_profile"]
        ca = r["tags"]["content_analysis"]
        if ap["role_type"] not in ("旁观者/吃瓜路人", "身份不明") or ca["info_density"] >= 3 or r["tags"]["comment_crosscheck"]["comment_signal"] != "暂无评论":
            ring_keep.append(r)
        else:
            ring_bystander_low.append(r)
    rng.shuffle(ring_bystander_low)
    ring_selected = ring_keep + ring_bystander_low[:45]
    for r in ring_selected:
        final_records.append(make_sft_record(r["raw"], r["tags"], "single_hot_ring"))

    # 打乱顺序并逐条 Schema 校验
    rng.shuffle(final_records)
    for rec in final_records:
        tags_obj = json.loads(rec["messages"][2]["content"])
        validate_annotation(tags_obj, schema, rec["sample_id"])
        assert rec["sample_id"] not in eval_ids

    out_path = Path("data/train_sft_v03.jsonl")
    with out_path.open("w", encoding="utf-8") as f:
        for rec in final_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 输出均衡分布报告
    roles, fits, comms, stances, splits = Counter(), Counter(), Counter(), Counter(), Counter()
    for rec in final_records:
        t = json.loads(rec["messages"][2]["content"])
        splits[rec["split_tag"]] += 1
        roles[t["author_profile"]["role_type"]] += 1
        fits[t["author_profile"]["domain_fit"]] += 1
        comms[t["comment_crosscheck"]["comment_signal"]] += 1
        stances[t["content_analysis"]["stance"]] += 1

    print(f"\n[OK] Built v0.3 Balanced Evidence-First SFT -> {out_path} ({len(final_records)} rows, 0 errors, 0 eval leakage)")
    print(f"  组成分布: {dict(splits)} (多领域高价值上采样 {upsampled_multi} 条)")
    print(f"  非「暂无评论」占比: {round((len(final_records) - comms['暂无评论']) / len(final_records) * 100, 1)}%")
    print(f"  非「无背景泛谈」占比: {round((len(final_records) - fits['无背景泛谈']) / len(final_records) * 100, 1)}%")
    print(f"  角色分布: {dict(roles.most_common())}")
    print(f"  背景分布: {dict(fits.most_common())}")
    print(f"  立场分布: {dict(stances.most_common())}")


if __name__ == "__main__":
    main()
