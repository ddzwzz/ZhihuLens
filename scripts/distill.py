#!/usr/bin/env python3
"""
通用大模型批量蒸馏脚本（兼容 DeepSeek / Qwen / 看山工作台 / Gemini 等 OpenAI 兼容接口）。
使用与黄金种子集完全一致的 System Prompt 与 Schema 校验逻辑，支持并发与断点续传。

用法示例：
  set OPENAI_API_KEY=your_key
  set OPENAI_BASE_URL=https://api.deepseek.com/v1
  python scripts/distill.py --model deepseek-chat --in data/raw_samples.jsonl --out data/distilled_sft_chatml.jsonl
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from build_gold_dataset import SYSTEM_PROMPT, format_user_input, validate_annotation


def extract_json_block(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


def call_openai_compatible(base_url: str, api_key: str, model: str, user_prompt: str, timeout: int = 90) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def process_one(rec: dict, schema: dict, base_url: str, api_key: str, model: str):
    user_prompt = format_user_input(rec)
    raw_out = call_openai_compatible(base_url, api_key, model, user_prompt)
    parsed = extract_json_block(raw_out)
    validate_annotation(parsed, schema, rec["sample_id"])
    return {
        "sample_id": rec["sample_id"],
        "domain": rec["domain"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Batch distill Zhihu tagging SFT dataset from any LLM API")
    parser.add_argument("--in", dest="inp", default="data/raw_samples.jsonl")
    parser.add_argument("--out", default="data/distilled_sft_chatml.jsonl")
    parser.add_argument("--schema", default="schema/tag_schema.json")
    parser.add_argument("--model", required=True, help="e.g. deepseek-chat / qwen-plus / gpt-4o-mini")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="0 means all")
    args = parser.parse_args()

    if not args.api_key:
        print("[ERROR] Please set OPENAI_API_KEY or pass --api-key", file=sys.stderr)
        sys.exit(1)

    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["sample_id"])

    todo = []
    with Path(args.inp).open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["sample_id"] not in done_ids:
                todo.append(rec)
    if args.limit > 0:
        todo = todo[: args.limit]

    print(f"[INFO] Pending={len(todo)}, already_done={len(done_ids)}, model={args.model}")
    ok, fail = 0, 0
    with out_path.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(process_one, rec, schema, args.base_url, args.api_key, args.model): rec["sample_id"]
                for rec in todo
            }
            for fut in concurrent.futures.as_completed(futs):
                sid = futs[fut]
                try:
                    item = fut.result()
                    fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                    fout.flush()
                    ok += 1
                    print(f"[OK] {sid} ({ok}/{len(todo)})")
                except Exception as e:
                    fail += 1
                    print(f"[FAIL] {sid}: {e}", file=sys.stderr)

    print(f"[DONE] ok={ok}, fail={fail}, saved -> {out_path}")


if __name__ == "__main__":
    main()
