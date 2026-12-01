#!/usr/bin/env python3
"""
一键质检 + 合并脚本：
扫描 data/labeled/chunk_*.jsonl（及 data/gold_annotated.jsonl），
严格按 schema/tag_schema.json 逐条校验，将不合格/缺失样本写入 data/retry_failed.jsonl，
并将所有合格样本去重合并为：
  1. data/merged_annotated.jsonl   —— 全量结构化标注（供群体查询/Web Demo）
  2. data/train_sft_chatml.jsonl   —— 标准 ChatML SFT 训练集（严格排除 eval_set 防泄露）
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from build_gold_dataset import SYSTEM_PROMPT, format_user_input, validate_annotation


def main():
    parser = argparse.ArgumentParser(description="Validate and merge labeled chunks into SFT dataset")
    parser.add_argument("--raw-pool", default="data/raw_pool_v1.jsonl")
    parser.add_argument("--labeled-dir", default="data/labeled")
    parser.add_argument("--gold-file", default="data/gold_annotated.jsonl")
    parser.add_argument("--eval-file", default="data/eval_set_chatml.jsonl")
    parser.add_argument("--schema", default="schema/tag_schema.json")
    parser.add_argument("--out-annotated", default="data/merged_annotated.jsonl")
    parser.add_argument("--out-sft", default="data/train_sft_chatml.jsonl")
    parser.add_argument("--out-retry", default="data/retry_failed.jsonl")
    args = parser.parse_args()

    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))

    # 加载全量原始样本池（兼容 raw_pool_v1 / raw_deep_pool / 所有 single_topic_*.jsonl / raw_samples）
    raw_map = {}
    pool_files = [
        Path("data/raw_samples.jsonl"),
        Path(args.raw_pool),
        Path("data/raw_deep_pool.jsonl"),
        *sorted(Path("data").glob("single_topic_*.jsonl")),
    ]
    for p in pool_files:
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    raw_map[rec["sample_id"]] = rec

    eval_ids = set()
    for ep in [Path(args.eval_file), Path("data/formal_eval_chatml.jsonl")]:
        if ep.exists():
            for line in ep.open(encoding="utf-8"):
                if line.strip():
                    eval_ids.add(json.loads(line)["sample_id"])

    merged = {}
    errors = []

    # 1. 先载入黄金标注（优先级最高）
    gold_path = Path(args.gold_file)
    if gold_path.exists():
        for line in gold_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            sid = obj["raw"]["sample_id"]
            validate_annotation(obj["tags"], schema, sid)
            merged[sid] = {"raw": obj["raw"], "tags": obj["tags"], "source": "gold"}

    # 2. 再扫描看山工作台产出的 data/labeled/*.jsonl（严格跳过 eval_chunk_* 防止评测集泄露）
    #    注意：*student*.jsonl 为学生模型推理产物，仅并入 Demo 展示用的 merged_annotated.jsonl，绝不混入 Teacher SFT 训练集！
    labeled_dir = Path(args.labeled_dir)
    chunks_dir = Path("data/chunks")
    labeled_files = [
        p for p in (sorted(labeled_dir.glob("*.jsonl")) if labeled_dir.exists() else [])
        if not p.name.startswith("eval_chunk_")
    ]
    alignment_warnings = []
    student_skipped = 0

    for lf in labeled_files:
        is_student = "student" in lf.name.lower()
        file_sids = []
        for lineno, line in enumerate(lf.open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                sid = obj.get("sample_id")
                tags = obj.get("tags")
                if not sid or not isinstance(tags, dict):
                    raise ValueError("missing sample_id or tags dict")
                if sid not in raw_map:
                    raise ValueError(f"sample_id {sid} not found in raw pool")
                validate_annotation(tags, schema, sid)
                file_sids.append(sid)
                if sid not in merged:
                    merged[sid] = {
                        "raw": raw_map[sid],
                        "tags": tags,
                        "source": lf.name,
                        "is_student": is_student,
                    }
            except Exception as e:
                if is_student:
                    student_skipped += 1
                else:
                    errors.append({"file": lf.name, "line": lineno, "error": str(e), "raw_line": line[:200]})

        # 硬校验：若存在同名输入分片，校验行数相等且 sample_id 严格同序
        chunk_file = chunks_dir / lf.name
        if not is_student and chunk_file.exists():
            chunk_sids = [
                json.loads(l)["sample_id"]
                for l in chunk_file.open(encoding="utf-8")
                if l.strip()
            ]
            if file_sids != chunk_sids:
                alignment_warnings.append(
                    f"{lf.name}: labeled={len(file_sids)} vs chunk={len(chunk_sids)} (id sequence mismatch)"
                )

    # 3. 写出全量合并标注 & ChatML SFT 训练集（严格排除 eval_ids 与 student 推理产物）
    out_ann = Path(args.out_annotated)
    out_sft = Path(args.out_sft)
    out_ann.parent.mkdir(parents=True, exist_ok=True)

    sft_rows = []
    student_in_merged = 0
    domain_dist = Counter()
    role_dist = Counter()
    comment_dist = Counter()

    with out_ann.open("w", encoding="utf-8") as f_ann:
        for sid, item in merged.items():
            f_ann.write(json.dumps({"raw": item["raw"], "tags": item["tags"]}, ensure_ascii=False) + "\n")
            if item.get("is_student"):
                student_in_merged += 1
                continue
            if sid in eval_ids:
                continue
            domain_dist[item["raw"]["domain"]] += 1
            role_dist[item["tags"]["author_profile"]["role_type"]] += 1
            comment_dist[item["tags"]["comment_crosscheck"]["comment_signal"]] += 1
            sft_rows.append({
                "sample_id": sid,
                "domain": item["raw"]["domain"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_user_input(item["raw"])},
                    {"role": "assistant", "content": json.dumps(item["tags"], ensure_ascii=False)},
                ],
            })

    with out_sft.open("w", encoding="utf-8") as f_sft:
        for row in sft_rows:
            f_sft.write(json.dumps(row, ensure_ascii=False) + "\n")

    retry_path = Path(args.out_retry)
    if errors:
        retry_path.write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in errors) + "\n",
            encoding="utf-8",
        )
    elif retry_path.exists():
        retry_path.unlink()

    print(f"=== 质检合并报告 ===")
    print(f"扫描标注文件数: {len(labeled_files)}")
    print(f"合并有效标注数: {len(merged)} (排除评测集 {len(merged) - len(sft_rows) - student_in_merged} 条，排除学生推理产物 {student_in_merged} 条)")
    print(f"最终纯净 Teacher SFT 训练集: {len(sft_rows)} 条 -> {out_sft}")
    print(f"Teacher 质检失败条数: {len(errors)}" + (f" (详情见 {args.out_retry})" if errors else ""))
    if student_skipped:
        print(f"学生产物跳过条数(不计入 Teacher 失败): {student_skipped}")
    print(f"分片同序硬校验告警: {len(alignment_warnings)}")
    for w in alignment_warnings:
        print(f"  [WARN] {w}")
    print(f"\n领域分布: {dict(domain_dist)}")
    print(f"角色分布: {dict(role_dist)}")
    print(f"评论信号: {dict(comment_dist)}")


if __name__ == "__main__":
    main()
