#!/usr/bin/env python3
"""
校验并合并独立评测集分片（data/labeled/eval_chunk_01.jsonl & eval_chunk_02.jsonl），
强制执行行数对齐 + sample_id 同序对齐 + Schema v1.1 严格校验，
与原有 4 条黄金评测集合并输出 data/formal_eval_chatml.jsonl（共 34 条独立评测集，严禁混入训练集）。
"""
import json
import sys
from pathlib import Path

from build_gold_dataset import SYSTEM_PROMPT, format_user_input, validate_annotation


def main():
    schema = json.loads(Path("schema/tag_schema.json").read_text(encoding="utf-8"))
    raw_pool = {
        json.loads(l)["sample_id"]: json.loads(l)
        for l in Path("data/raw_eval_pool.jsonl").open(encoding="utf-8")
        if l.strip()
    }

    eval_rows = []
    # 先保留原有 4 条黄金评测集
    base_eval = Path("data/eval_set_chatml.jsonl")
    seen_ids = set()
    if base_eval.exists():
        for line in base_eval.open(encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                eval_rows.append(obj)
                seen_ids.add(obj["sample_id"])

    errors = []
    for idx in (1, 2):
        chunk_path = Path(f"data/chunks/eval_chunk_{idx:02d}.jsonl")
        labeled_path = Path(f"data/labeled/eval_chunk_{idx:02d}.jsonl")
        if not labeled_path.exists():
            print(f"[WAIT] {labeled_path} 尚未生成", file=sys.stderr)
            continue

        expected_ids = [json.loads(l)["sample_id"] for l in chunk_path.open(encoding="utf-8") if l.strip()]
        labeled_lines = [l for l in labeled_path.open(encoding="utf-8") if l.strip()]

        if len(labeled_lines) != len(expected_ids):
            errors.append(f"{labeled_path.name}: 行数不匹配 (expected {len(expected_ids)}, got {len(labeled_lines)})")

        actual_ids = []
        for lineno, line in enumerate(labeled_lines, 1):
            try:
                obj = json.loads(line)
                sid = obj["sample_id"]
                tags = obj["tags"]
                actual_ids.append(sid)
                if sid not in raw_pool:
                    raise ValueError(f"{sid} not in raw_eval_pool.jsonl")
                validate_annotation(tags, schema, sid)
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    rec = raw_pool[sid]
                    eval_rows.append({
                        "sample_id": sid,
                        "domain": rec["domain"],
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": format_user_input(rec)},
                            {"role": "assistant", "content": json.dumps(tags, ensure_ascii=False)},
                        ],
                    })
            except Exception as e:
                errors.append(f"{labeled_path.name}:L{lineno}: {e}")

        if len(actual_ids) == len(expected_ids) and actual_ids != expected_ids:
            errors.append(f"{labeled_path.name}: sample_id 顺序与输入分片不一致")

    if errors:
        print("=== 独立评测集校验失败 ===", file=sys.stderr)
        for err in errors:
            print("  -", err, file=sys.stderr)
        sys.exit(1)

    out_path = Path("data/formal_eval_chatml.jsonl")
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] 独立评测集校验通过（0 报错）-> {out_path}（共 {len(eval_rows)} 条）")


if __name__ == "__main__":
    main()
