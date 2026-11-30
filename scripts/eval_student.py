#!/usr/bin/env python3
"""
Student 小模型 vs Teacher 固定评测集自动评估脚本：
计算：
1. JSON 合法率 & Schema 枚举合规率
2. 五大正交核心字段准确率（role_type / domain_fit / interest_bias / stance / comment_signal）
3. 情绪/干货评分 MAE
4. 平均单条推理延迟（便于直接放进黑客松计划书与决赛 PPT 对比表）

用法示例（本地 vLLM / Ollama / 云端 API 均可）：
  python scripts/eval_student.py --base-url http://127.0.0.1:8000/v1 --api-key EMPTY --model qwen2.5-3b-zhihu-lora
"""
import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from build_gold_dataset import validate_annotation


def call_model(base_url: str, api_key: str, model: str, messages: list[dict], timeout: int = 90) -> tuple[str, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "temperature": 0.0,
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
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Student model on fixed Zhihu gold eval set")
    parser.add_argument("--eval-file", default="data/eval_set_chatml.jsonl")
    parser.add_argument("--schema", default="schema/tag_schema.json")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    eval_rows = [json.loads(l) for l in Path(args.eval_file).open(encoding="utf-8") if l.strip()]

    json_ok = 0
    schema_ok = 0
    field_hits = {k: 0 for k in ["role_type", "domain_fit", "interest_bias", "stance", "comment_signal"]}
    emotion_err, density_err, latencies = [], [], []

    for row in eval_rows:
        gold = json.loads(row["messages"][2]["content"])
        prompt_msgs = row["messages"][:2]
        out, dt = call_model(args.base_url, args.api_key, args.model, prompt_msgs)
        latencies.append(dt)
        try:
            pred = extract_json(out)
            json_ok += 1
        except Exception as e:
            print(f"[JSON_ERR] {row['sample_id']}: {e}")
            continue
        try:
            validate_annotation(pred, schema, row["sample_id"])
            schema_ok += 1
        except Exception as e:
            print(f"[SCHEMA_ERR] {row['sample_id']}: {e}")

        for k, path in [
            ("role_type", ("author_profile", "role_type")),
            ("domain_fit", ("author_profile", "domain_fit")),
            ("interest_bias", ("author_profile", "interest_bias")),
            ("stance", ("content_analysis", "stance")),
            ("comment_signal", ("comment_crosscheck", "comment_signal")),
        ]:
            if pred.get(path[0], {}).get(path[1]) == gold[path[0]][path[1]]:
                field_hits[k] += 1

        try:
            emotion_err.append(abs(pred["content_analysis"]["emotion_level"] - gold["content_analysis"]["emotion_level"]))
            density_err.append(abs(pred["content_analysis"]["info_density"] - gold["content_analysis"]["info_density"]))
        except Exception:
            pass

    n = len(eval_rows)
    print(f"\n=== Eval Report ({args.model}, N={n}) ===")
    print(f"JSON 合法率:   {json_ok}/{n} ({json_ok/n:.1%})")
    print(f"Schema 合规率: {schema_ok}/{n} ({schema_ok/n:.1%})")
    for k, v in field_hits.items():
        print(f"  - {k:15s}: {v}/{n} ({v/n:.1%})")
    if emotion_err:
        print(f"情绪分 MAE:    {sum(emotion_err)/len(emotion_err):.2f}")
    if density_err:
        print(f"干货分 MAE:    {sum(density_err)/len(density_err):.2f}")
    print(f"平均延迟:      {sum(latencies)/len(latencies):.2f}s / 条")


if __name__ == "__main__":
    main()
