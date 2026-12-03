#!/usr/bin/env python3
"""
构造 ZhihuLens Student v0.4 通用泛化均衡 SFT 训练集（data/train_sft_v04.jsonl）：

相比 v0.3（1,313 池 → 1,600 强上采样）的四大核心升级：
1. 【全量接入 Wave 7 富信息 825 条 v1.2 数据 → 2,138 纯净 Teacher 池】
   新增 6 大高价值硬核领域（家居装修 159 / 医疗健康 158 / 金融保险 158 / 数码硬件 155 / 汽车智驾 155 / 职场考编 40），
   覆盖 17 个话题/领域；「本领域专业认证 227」「跨领域认证 235」「硬核实测 118」「四类实质评论各 100+」全面丰满。
2. 【v1.2 stance_target + Evidence-First 隐式推理键序】
   保留非空 stance_target 置于 content_analysis 首位，先输出 persona_evidence / one_line_summary / atomic_claims / comment_delta，
   再输出分类标签，实现零额外 Token 隐式推理，同时 100% 兼容 schema/tag_schema.json v1.2 与 34 条正式盲测集。
3. 【克制温和采样，大幅减少重复记忆，最大化通用泛化能力】
   - 多领域样本（1,406 条）：100% 全量保留 1x，仅对极稀有高难尾类（专业人士 / 硬核实测 / 质疑打脸 / 正反争议）轻度上采样 1x；
   - 两大单题短评（AI淘汰程序员 499 / 14万戒指争议 233）：100% 保留非旁观者、高干货与有评论样本，对低干货旁观者短评分层抽样，
     兼顾「长文富信息」与「原生态短评」双形态，避免退化为盲猜多数类。
4. 【零泄露与极性一致硬校验】
   - 严格断言与 formal_eval_chatml.jsonl（34 条）和 eval_set_chatml.jsonl 0 sample_id 重叠、0 prompt 重叠；
   - 对 14 万戒指争议自动执行锚定宾语极性纠偏，消除训练噪声。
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


def reorder_evidence_first_v12(tags: dict) -> dict:
    """保持 Schema v1.2 100% 兼容，按「先锚定宾语/证据摘要 -> 后分类判定」重排 JSON 键顺序。"""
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
    ca_ordered = {}
    if ca.get("stance_target"):
        ca_ordered["stance_target"] = ca["stance_target"]
    ca_ordered.update({
        "one_line_summary": ca["one_line_summary"],
        "conditions": ca["conditions"],
        "atomic_claims": ca["atomic_claims"],
        "stance": ca["stance"],
        "evidence_type": ca["evidence_type"],
        "content_authenticity": ca["content_authenticity"],
        "emotion_level": ca["emotion_level"],
        "info_density": ca["info_density"],
    })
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
    ordered_tags = reorder_evidence_first_v12(tags)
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
    rng = random.Random(20261203)
    schema = json.loads(Path("schema/tag_schema.json").read_text(encoding="utf-8"))

    # 1. 加载纯净 Teacher SFT 样本 ID（100% 不含学生推理产物与评测集）
    pure_sft = [json.loads(l) for l in Path("data/train_sft_chatml.jsonl").open(encoding="utf-8") if l.strip()]
    pure_sids = {r["sample_id"] for r in pure_sft}

    eval_ids = set()
    eval_prompt_prefixes = set()
    for ep in [Path("data/eval_set_chatml.jsonl"), Path("data/formal_eval_chatml.jsonl")]:
        if ep.exists():
            for l in ep.open(encoding="utf-8"):
                if l.strip():
                    eo = json.loads(l)
                    if eo.get("sample_id"):
                        eval_ids.add(eo["sample_id"])
                    eval_prompt_prefixes.add(eo["messages"][1]["content"][:120])

    assert not (pure_sids & eval_ids), "检测到训练集与评测集存在 sample_id 重叠！"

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
            fixed = json.loads(json.dumps(r))
            fixed["tags"]["content_analysis"]["stance"] = web_engine.resolve_canonical_stance(r)
            hot_ring_rows.append(fixed)
        else:
            multi_rows.append(r)

    final_records = []

    # 2. 多领域高质量样本（1,406 条）：100% 保留 1x；仅对极高难稀有尾类做克制的 1x 上采样（避免过拟合重复样本）
    upsampled_rare = 0
    for r in multi_rows:
        final_records.append(make_sft_record(r["raw"], r["tags"], "multi_base"))
        ap = r["tags"]["author_profile"]
        cc = r["tags"]["comment_crosscheck"]
        is_hard_tail = (
            ap["role_type"] == "专业人士/学术研究者"
            or ap["domain_fit"] == "无认证但有硬核实测"
            or cc["comment_signal"] in ("质疑打脸/明显反驳", "正反争议分化")
        )
        if is_hard_tail:
            final_records.append(make_sft_record(r["raw"], r["tags"], "multi_rare_up"))
            upsampled_rare += 1

    # 3. 超级单题·AI淘汰程序员（499 条）：保留全部非旁观者 / 高干货 / 有评论样本 + 80 条旁观者短评
    ai_keep, ai_bystander_low = [], []
    for r in ai_prog_rows:
        ap = r["tags"]["author_profile"]
        ca = r["tags"]["content_analysis"]
        if (
            ap["role_type"] != "旁观者/吃瓜路人"
            or ca["info_density"] >= 3
            or r["tags"]["comment_crosscheck"]["comment_signal"] != "暂无评论"
        ):
            ai_keep.append(r)
        else:
            ai_bystander_low.append(r)
    rng.shuffle(ai_bystander_low)
    for r in ai_keep + ai_bystander_low[:80]:
        final_records.append(make_sft_record(r["raw"], r["tags"], "single_ai_prog"))

    # 4. 热榜全景·14万戒指争议（233 条）：保留全部非旁观者 / 高干货 / 有评论样本 + 45 条旁观者短评
    ring_keep, ring_bystander_low = [], []
    for r in hot_ring_rows:
        ap = r["tags"]["author_profile"]
        ca = r["tags"]["content_analysis"]
        if (
            ap["role_type"] not in ("旁观者/吃瓜路人", "身份不明")
            or ca["info_density"] >= 3
            or r["tags"]["comment_crosscheck"]["comment_signal"] != "暂无评论"
        ):
            ring_keep.append(r)
        else:
            ring_bystander_low.append(r)
    rng.shuffle(ring_bystander_low)
    for r in ring_keep + ring_bystander_low[:45]:
        final_records.append(make_sft_record(r["raw"], r["tags"], "single_hot_ring"))

    # 5. 打乱并做全量 Schema v1.2 + 零泄露硬校验
    rng.shuffle(final_records)
    for rec in final_records:
        tags_obj = json.loads(rec["messages"][2]["content"])
        validate_annotation(tags_obj, schema, rec["sample_id"])
        assert rec["sample_id"] not in eval_ids
        assert rec["messages"][1]["content"][:120] not in eval_prompt_prefixes

    out_path = Path("data/train_sft_v04.jsonl")
    with out_path.open("w", encoding="utf-8") as f:
        for rec in final_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    roles, fits, comms, stances, splits = Counter(), Counter(), Counter(), Counter(), Counter()
    with_target = 0
    unique_sids = set()
    for rec in final_records:
        unique_sids.add(rec["sample_id"])
        t = json.loads(rec["messages"][2]["content"])
        splits[rec["split_tag"]] += 1
        roles[t["author_profile"]["role_type"]] += 1
        fits[t["author_profile"]["domain_fit"]] += 1
        comms[t["comment_crosscheck"]["comment_signal"]] += 1
        stances[t["content_analysis"]["stance"]] += 1
        if t["content_analysis"].get("stance_target"):
            with_target += 1

    print(f"\n[OK] Built v0.4 Universal Balanced Evidence-First SFT -> {out_path}")
    print(f"  总样本: {len(final_records)} 条 (去重唯一样本 {len(unique_sids)} 条, 轻度稀有尾类上采样 {upsampled_rare} 条, 0 报错, 0 盲测泄露)")
    print(f"  组成分布: {dict(splits)}")
    print(f"  含 v1.2 stance_target: {with_target} 条 ({with_target / len(final_records) * 100:.1f}%)")
    print(f"  非「暂无评论」占比: {(len(final_records) - comms['暂无评论']) / len(final_records) * 100:.1f}%")
    print(f"  非「无背景泛谈」占比: {(len(final_records) - fits['无背景泛谈']) / len(final_records) * 100:.1f}%")
    print(f"  角色分布: {dict(roles.most_common())}")
    print(f"  背景分布: {dict(fits.most_common())}")
    print(f"  评论分布: {dict(comms.most_common())}")
    print(f"  立场分布: {dict(stances.most_common())}")


if __name__ == "__main__":
    main()
