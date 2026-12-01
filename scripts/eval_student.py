#!/usr/bin/env python3
"""
ZhihuLens Student 小模型科学评测脚本（支持公平 Full-Schema Baseline 对比）：
计算：
1. JSON 合法率 & 严格 Schema 合规率
2. 7 大正交核心字段准确率（strict 全合规口径 & per-field 单字段独立口径）：
   role_type / domain_fit / interest_bias / experience_depth / stance / content_authenticity / comment_signal
3. 情绪/干货评分 MAE
4. 平均单条推理延迟 & 平均输入 Prompt 字符数（直观量化 LoRA 权重内化 Schema 带来的 Token 成本节省）

用法示例：
  # 评测 LoRA Student（短 Prompt）
  python scripts/eval_student.py --eval-file data/formal_eval_chatml.jsonl --base-url http://127.0.0.1:8000/v1 --model qwen3-8b-zhihu-v03

  # 评测公平基座 Baseline（注入完整 150 行 JSON Schema）
  python scripts/eval_student.py --eval-file data/formal_eval_chatml.jsonl --full-schema-prompt --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-8B
"""
import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from build_gold_dataset import validate_annotation

CORE_FIELDS = [
    ("role_type", ("author_profile", "role_type")),
    ("domain_fit", ("author_profile", "domain_fit")),
    ("interest_bias", ("author_profile", "interest_bias")),
    ("experience_depth", ("author_profile", "experience_depth")),
    ("stance", ("content_analysis", "stance")),
    ("content_authenticity", ("content_analysis", "content_authenticity")),
    ("comment_signal", ("comment_crosscheck", "comment_signal")),
]


def build_full_schema_system_prompt(base_system: str, schema_text: str) -> str:
    return (
        f"{base_system}\n\n"
        "以下是必须严格遵守的完整 JSON Schema 与全部合法枚举值，请只输出符合该 Schema 的纯 JSON，不要输出任何额外说明：\n"
        f"```json\n{schema_text}\n```"
    )


def call_model(base_url: str, api_key: str, model: str, messages: list[dict], timeout: int = 120) -> tuple[str, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1400,
        "messages": messages,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    return data["choices"][0]["message"]["content"], elapsed


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Student or Full-Schema Baseline on Zhihu eval set")
    parser.add_argument("--eval-file", default="data/formal_eval_chatml.jsonl")
    parser.add_argument("--schema", default="schema/tag_schema.json")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--full-schema-prompt", action="store_true", help="注入完整 JSON Schema 到 System Prompt 作为公平基座 Baseline")
    parser.add_argument("--out-report", default="", help="可选：保存完整 JSON 评测与错误明细报告")
    args = parser.parse_args()

    schema_text = Path(args.schema).read_text(encoding="utf-8")
    schema = json.loads(schema_text)
    eval_rows = [json.loads(l) for l in Path(args.eval_file).open(encoding="utf-8") if l.strip()]

    json_ok = 0
    schema_ok = 0
    strict_hits = {k: 0 for k, _ in CORE_FIELDS}
    field_hits = {k: 0 for k, _ in CORE_FIELDS}
    emotion_err, density_err, latencies, prompt_chars = [], [], [], []
    mismatches = []

    for row in eval_rows:
        gold = json.loads(row["messages"][2]["content"])
        prompt_msgs = [dict(m) for m in row["messages"][:2]]
        if args.full_schema_prompt:
            prompt_msgs[0]["content"] = build_full_schema_system_prompt(prompt_msgs[0]["content"], schema_text)
        prompt_chars.append(sum(len(m["content"]) for m in prompt_msgs))

        out, dt = call_model(args.base_url, args.api_key, args.model, prompt_msgs)
        latencies.append(dt)
        try:
            pred = extract_json(out)
            json_ok += 1
        except Exception as e:
            print(f"[JSON_ERR] {row['sample_id']}: {e}")
            mismatches.append({"sample_id": row["sample_id"], "error": f"json: {e}"})
            continue

        row_diffs = {}
        for k, path in CORE_FIELDS:
            pv = pred.get(path[0], {}).get(path[1])
            gv = gold[path[0]][path[1]]
            if pv == gv:
                field_hits[k] += 1
            else:
                row_diffs[k] = {"pred": pv, "gold": gv}

        try:
            validate_annotation(pred, schema, row["sample_id"])
            schema_ok += 1
            for k, path in CORE_FIELDS:
                if pred.get(path[0], {}).get(path[1]) == gold[path[0]][path[1]]:
                    strict_hits[k] += 1
        except Exception as e:
            print(f"[SCHEMA_ERR] {row['sample_id']}: {e}")
            row_diffs["_schema_err"] = str(e)

        if row_diffs:
            mismatches.append({"sample_id": row["sample_id"], "diffs": row_diffs})

        try:
            emotion_err.append(abs(pred["content_analysis"]["emotion_level"] - gold["content_analysis"]["emotion_level"]))
            density_err.append(abs(pred["content_analysis"]["info_density"] - gold["content_analysis"]["info_density"]))
        except Exception:
            pass

    n = len(eval_rows)
    mode_tag = "Full-Schema Prompt (Fair Base)" if args.full_schema_prompt else "Short Prompt (LoRA Student)"
    report = {
        "model": args.model,
        "mode": mode_tag,
        "N": n,
        "avg_prompt_chars": round(sum(prompt_chars) / n, 1),
        "json_rate": round(json_ok / n * 100, 1),
        "schema_rate": round(schema_ok / n * 100, 1),
        "strict": {k: round(v / n * 100, 1) for k, v in strict_hits.items()},
        "per_field": {k: round(v / n * 100, 1) for k, v in field_hits.items()},
        "emotion_mae": round(sum(emotion_err) / len(emotion_err), 2) if emotion_err else None,
        "density_mae": round(sum(density_err) / len(density_err), 2) if density_err else None,
        "avg_sec": round(sum(latencies) / n, 2),
        "mismatches": mismatches,
    }

    print(f"\n=== Eval Report ({args.model} | {mode_tag}, N={n}) ===")
    print(f"平均输入字符数: {report['avg_prompt_chars']} chars")
    print(f"JSON 合法率:    {json_ok}/{n} ({report['json_rate']}%)")
    print(f"Schema 合规率:  {schema_ok}/{n} ({report['schema_rate']}%)")
    for k, _ in CORE_FIELDS:
        print(f"  - {k:20s}: strict {report['strict'][k]:5.1f}% | per-field {report['per_field'][k]:5.1f}%")
    if report["emotion_mae"] is not None:
        print(f"情绪分 MAE:     {report['emotion_mae']}")
    if report["density_mae"] is not None:
        print(f"干货分 MAE:     {report['density_mae']}")
    print(f"平均延迟:       {report['avg_sec']}s / 条")

    if args.out_report:
        Path(args.out_report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Saved detailed report -> {args.out_report}")


if __name__ == "__main__":
    main()
