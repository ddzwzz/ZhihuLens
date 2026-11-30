#!/usr/bin/env python3
"""
从知乎开放平台 CLI (zhihu-cli) 跨多场景抓取真实问答样本（含作者简介、认证、赞评数、精选评论），
清洗并去重后保存为标准 JSONL，供 Teacher 标注、批量蒸馏与小模型 SFT 训练使用。
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_CLI = r"C:\Users\23534\AppData\Local\ZhihuCLI\current\zhihu-cli.exe"

DEFAULT_TOPICS = [
    ("消费决策", "新能源车 值得买吗"),
    ("职场规划", "程序员 35岁 危机 真实经历"),
    ("科技AI", "AI 编程 会取代 程序员吗"),
    ("学业就业", "读研 还是 直接工作 后悔"),
]


def ts_to_iso(ts):
    if not ts or not isinstance(ts, (int, float)) or ts <= 0:
        return ""
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
    except Exception:
        return ""


def fetch_zhihu_search(cli_path: str, query: str, count: int = 10) -> list[dict]:
    cmd = [cli_path, "search", "zhihu", "--query", query, "--count", str(count)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0:
        print(f"[WARN] query={query!r} failed: {proc.stderr.strip()}", file=sys.stderr)
        return []
    payload = json.loads(proc.stdout)
    if payload.get("Code") != 0:
        print(f"[WARN] query={query!r} API error: {payload.get('Message')}", file=sys.stderr)
        return []
    return payload.get("Data", {}).get("Items", []) or []


def normalize_item(item: dict, domain: str, query: str) -> dict:
    comments = [
        c.get("Content", "").strip()
        for c in (item.get("CommentInfoList") or [])
        if isinstance(c, dict) and c.get("Content", "").strip()
    ]
    return {
        "sample_id": f"{item.get('ContentType', 'Unknown')}_{item.get('ContentID', '')}",
        "domain": domain,
        "query": query,
        "title": (item.get("Title") or "").strip(),
        "content_type": item.get("ContentType") or "",
        "url": item.get("Url") or "",
        "author_name": (item.get("AuthorName") or "").strip(),
        "author_headline": (item.get("Headline") or "").strip(),
        "author_badge_text": (item.get("AuthorBadgeText") or "").strip(),
        "authority_level": str(item.get("AuthorityLevel") or ""),
        "vote_up_count": int(item.get("VoteUpCount") or 0),
        "comment_count": int(item.get("CommentCount") or 0),
        "create_date": ts_to_iso(item.get("CreateTime")),
        "edit_date": ts_to_iso(item.get("EditTime")),
        "content_text": (item.get("ContentText") or "").strip(),
        "top_comments": comments,
    }


def main():
    parser = argparse.ArgumentParser(description="Fetch multi-domain Zhihu samples via zhihu-cli")
    parser.add_argument("--cli", default=os.environ.get("ZHIHU_CLI_PATH", DEFAULT_CLI))
    parser.add_argument("--count", type=int, default=10, help="Results per query (max 10)")
    parser.add_argument("--out", default="data/raw_samples.jsonl")
    parser.add_argument("--query", action="append", help="Custom query (repeatable)")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    topics = [("自定义", q) for q in args.query] if args.query else DEFAULT_TOPICS
    seen_ids = set()
    records = []

    for domain, query in topics:
        print(f"[FETCH] [{domain}] {query} ...", file=sys.stderr)
        items = fetch_zhihu_search(args.cli, query, args.count)
        for item in items:
            rec = normalize_item(item, domain, query)
            if not rec["content_text"] or rec["sample_id"] in seen_ids:
                continue
            seen_ids.add(rec["sample_id"])
            records.append(rec)

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with_comments = sum(1 for r in records if r["top_comments"])
    with_badge = sum(1 for r in records if r["author_badge_text"])
    with_headline = sum(1 for r in records if r["author_headline"])
    print(
        f"[OK] Saved {len(records)} unique samples -> {out_path} "
        f"(with_comments={with_comments}, with_badge={with_badge}, with_headline={with_headline})"
    )


if __name__ == "__main__":
    main()
