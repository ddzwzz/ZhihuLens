#!/usr/bin/env python3
"""
通用「单知乎问题全量翻页抓取」脚本：
1. 持续调用 `zhihu-cli question answers --limit 50` 翻页直到 Paging.IsEnd=true（或达到 --max-pages 上限），
   拉取该单个问题下的全部回答（包含短回答、中篇、长回答）；
2. 调用 `zhihu-cli search zhihu` 对同问题补充高赞回答的作者简介（Headline）、认证（AuthorBadgeText）与精选评论（CommentInfoList）；
3. 严格过滤仅保留属于该 Question ID 的回答，输出全量池并按每批 20 条切分到 data/chunks/<prefix>_XX.jsonl。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from fetch_samples import DEFAULT_CLI, fetch_zhihu_search, normalize_item


def extract_qid(url: str) -> str:
    m = re.search(r"/question/(\d+)", url)
    if not m:
        raise ValueError(f"无法从 URL 提取 question id: {url}")
    return m.group(1)


def main():
    parser = argparse.ArgumentParser(description="Fetch ALL answers & comments of a single Zhihu question")
    parser.add_argument("--url", required=True, help="Zhihu question URL")
    parser.add_argument("--title", required=True, help="Question title")
    parser.add_argument("--domain", required=True, help="Domain/tab label in Web Demo")
    parser.add_argument("--prefix", required=True, help="Chunk filename prefix, e.g. hot_ring")
    parser.add_argument("--max-pages", type=int, default=12, help="Max 50-item pages (12*50=600 answers)")
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--search-query", action="append", help="Extra zhihu_search queries to enrich comments/headlines")
    args = parser.parse_args()

    cli = os.environ.get("ZHIHU_CLI_PATH", DEFAULT_CLI)
    qid = extract_qid(args.url)
    clean_q_url = f"https://www.zhihu.com/question/{qid}"
    records: dict[str, dict] = {}

    # 1. 先用多路 search zhihu 拉取带简介 + 认证 + 精选评论的同题高赞回答（严格按 qid 过滤！）
    short_kw = re.sub(r"[，。？！、：；「」《》]", " ", args.title).strip()
    queries = args.search_query if args.search_query else [short_kw[:24]]
    for q in queries:
        for it in fetch_zhihu_search(cli, q, 10):
            url = it.get("Url") or ""
            if f"/question/{qid}/" not in url:
                continue
            rec = normalize_item(it, args.domain, args.title)
            rec["title"] = args.title
            token = url.split("/answer/")[-1].split("?")[0] if "/answer/" in url else rec["sample_id"]
            if rec["content_text"]:
                # 若已有同 token 记录，保留带评论/简介更丰富的版本
                old = records.get(token)
                if not old or len(rec["top_comments"]) > len(old["top_comments"]):
                    records[token] = rec
        time.sleep(0.5)

    # 2. 用 question answers 持续翻页拉取该问题下全部回答（带 0.8s 防 QPS 限流间隔）
    offset = 0
    for page in range(1, args.max_pages + 1):
        if page > 1:
            time.sleep(0.8)
        cmd = [cli, "question", "answers", "--question-url", clean_q_url, "--offset", str(offset), "--limit", "50"]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
        if proc.returncode != 0:
            print(f"[WARN] page {page} failed: {proc.stderr.strip()}", file=sys.stderr)
            break
        payload = json.loads(proc.stdout)
        if payload.get("Code") != 0:
            print(f"[WARN] page {page} API error: {payload.get('Message')}", file=sys.stderr)
            break
        data = payload.get("Data") or {}
        batch = data.get("Items") or []
        paging = data.get("Paging") or {}
        print(f"[PAGE {page:02d}] got={len(batch)}, is_end={paging.get('IsEnd')}, totals={paging.get('Totals')}, next={paging.get('NextOffset')}", file=sys.stderr)

        for it in batch:
            token = str(it.get("ContentToken") or "").strip()
            summary = (it.get("Summary") or "").strip()
            if not token or not summary or token in records:
                continue
            records[token] = {
                "sample_id": f"Q{qid}_Ans_{token}",
                "domain": args.domain,
                "query": args.title,
                "title": args.title,
                "content_type": it.get("ContentType") or "Answer",
                "url": it.get("Url") or f"{clean_q_url}/answer/{token}",
                "author_name": f"知乎答主_{token[-4:]}",
                "author_headline": "",
                "author_badge_text": "",
                "authority_level": "",
                "vote_up_count": 0,
                "comment_count": 0,
                "create_date": "",
                "edit_date": "",
                "content_text": summary,
                "top_comments": [],
            }

        if paging.get("IsEnd", True) or paging.get("NextOffset") is None:
            break
        offset = paging["NextOffset"]

    all_recs = list(records.values())
    short_cnt = sum(1 for r in all_recs if len(r["content_text"]) < 350)
    mid_cnt = sum(1 for r in all_recs if 350 <= len(r["content_text"]) <= 900)
    long_cnt = sum(1 for r in all_recs if len(r["content_text"]) > 900)
    with_c = sum(1 for r in all_recs if r["top_comments"])

    pool_path = Path(f"data/single_topic_{args.prefix}.jsonl")
    pool_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_recs) + "\n", encoding="utf-8")

    chunks_dir = Path("data/chunks")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in chunks_dir.glob(f"{args.prefix}_*.jsonl"):
        old.unlink()

    n_chunks = 0
    for i in range(0, len(all_recs), args.chunk_size):
        n_chunks += 1
        batch = all_recs[i : i + args.chunk_size]
        (chunks_dir / f"{args.prefix}_{n_chunks:02d}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in batch) + "\n", encoding="utf-8"
        )

    print(
        f"[OK] Question {qid} FULL FETCH: {len(all_recs)} strict single-question answers -> {pool_path}\n"
        f"     short(<350字)={short_cnt}, mid(350-900字)={mid_cnt}, long(>900字)={long_cnt}, with_comments={with_c}\n"
        f"     Chunks: {args.prefix}_01.jsonl .. {args.prefix}_{n_chunks:02d}.jsonl ({n_chunks} chunks)"
    )


if __name__ == "__main__":
    main()
