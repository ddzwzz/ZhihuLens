#!/usr/bin/env python3
"""
抓取 30 条与现有训练集完全无重叠的新话题知乎样本，
切分为 data/chunks/eval_chunk_01.jsonl (15条) 与 eval_chunk_02.jsonl (15条)，
专门作为小模型微调前后的正式独立评测集（零数据泄露）。
"""
import json
import os
import sys
from pathlib import Path

from fetch_samples import DEFAULT_CLI, fetch_zhihu_search, normalize_item

EVAL_TOPICS = [
    ("消费决策", "投影仪 电视 怎么选 真实体验"),
    ("职场规划", "远程办公 居家办公 真实感受 效率"),
    ("科技AI", "AI 绘画 设计师 失业 真实影响"),
    ("健康生活", "健身房 办卡 后悔 真实体验"),
]


def load_existing_ids() -> set[str]:
    ids = set()
    for p in [Path("data/raw_samples.jsonl"), Path("data/raw_pool_v1.jsonl")]:
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    ids.add(json.loads(line)["sample_id"])
    return ids


def main():
    cli = os.environ.get("ZHIHU_CLI_PATH", DEFAULT_CLI)
    existing = load_existing_ids()
    records = []
    seen = set(existing)

    for domain, query in EVAL_TOPICS:
        print(f"[EVAL-FETCH] [{domain}] {query}", file=sys.stderr)
        for item in fetch_zhihu_search(cli, query, 10):
            rec = normalize_item(item, domain, query)
            if not rec["content_text"] or rec["sample_id"] in seen:
                continue
            seen.add(rec["sample_id"])
            records.append(rec)

    # 精选前 30 条（优先保留带评论/简介/认证的丰富样本）
    records.sort(
        key=lambda r: (
            int(bool(r["top_comments"])) * 2
            + int(bool(r["author_badge_text"]))
            + int(bool(r["author_headline"]))
        ),
        reverse=True,
    )
    selected = records[:30]

    Path("data/raw_eval_pool.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n",
        encoding="utf-8",
    )

    chunks_dir = Path("data/chunks")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for idx, start in enumerate([0, 15], 1):
        batch = selected[start : start + 15]
        p = chunks_dir / f"eval_chunk_{idx:02d}.jsonl"
        p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in batch) + "\n",
            encoding="utf-8",
        )

    with_c = sum(1 for r in selected if r["top_comments"])
    with_b = sum(1 for r in selected if r["author_badge_text"])
    with_h = sum(1 for r in selected if r["author_headline"])
    print(
        f"[OK] Saved {len(selected)} independent eval samples -> eval_chunk_01.jsonl (15) & eval_chunk_02.jsonl (15) "
        f"(comments={with_c}, badge={with_b}, headline={with_h})"
    )


if __name__ == "__main__":
    main()
