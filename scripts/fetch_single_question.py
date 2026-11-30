#!/usr/bin/env python3
"""
针对单个具体知乎母问题，组合调用：
1. `zhihu-cli question answers --limit 50`（多页翻页）：拉取同一问题下 100+ 条全量回答（含大量偏短回答/情绪短评！）
2. `zhihu-cli search zhihu`（同题多切面）：补充该问题下高赞回答的作者简介、认证与精选评论（CommentInfoList）

输出：
- data/single_topic_ev_regret.jsonl
- data/chunks/ev_regret_01.jsonl ~ ev_regret_XX.jsonl（每批 20 条，供看山工作台或自训小模型全量整理）
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from fetch_samples import DEFAULT_CLI, fetch_zhihu_search, normalize_item

QUESTION_URL = "https://www.zhihu.com/question/397751632"
QUESTION_TITLE = "为什么有越来越多的人后悔买新能源汽车了? - 知乎"
DOMAIN_LABEL = "单题全景·后悔买电车"


def fetch_question_answers(cli: str, question_url: str, target_count: int = 120) -> list[dict]:
    items = []
    offset = 0
    pages = 0
    while len(items) < target_count and pages < 4:
        pages += 1
        cmd = [
            cli, "question", "answers",
            "--question-url", question_url,
            "--offset", str(offset),
            "--limit", "50",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
        if proc.returncode != 0:
            print(f"[WARN] question answers page {pages} failed: {proc.stderr.strip()}", file=sys.stderr)
            break
        payload = json.loads(proc.stdout)
        if payload.get("Code") != 0:
            print(f"[WARN] API error: {payload.get('Message')}", file=sys.stderr)
            break
        data = payload.get("Data") or {}
        batch = data.get("Items") or []
        print(f"[PAGE {pages}] got {len(batch)} answers (offset={offset})", file=sys.stderr)
        items.extend(batch)
        paging = data.get("Paging") or {}
        if paging.get("IsEnd", True):
            break
        next_off = paging.get("NextOffset")
        if next_off is None:
            break
        offset = next_off
    return items


def main():
    cli = os.environ.get("ZHIHU_CLI_PATH", DEFAULT_CLI)
    records = {}

    # 1. 先用 search zhihu 拉取带作者简介 + 精选评论的同题核心回答
    for q in [
        "为什么有越来越多的人后悔买新能源汽车了",
        "后悔买新能源汽车 真实经历 吐槽",
        "买新能源车 后悔 充电 保险 衰减",
    ]:
        for it in fetch_zhihu_search(cli, q, 10):
            rec = normalize_item(it, DOMAIN_LABEL, QUESTION_TITLE)
            if not rec["content_text"]:
                continue
            # 优先保留含评论或简介的富字段版本
            token = rec["url"].split("/answer/")[-1].split("?")[0] if "/answer/" in rec["url"] else rec["sample_id"]
            records[token] = rec

    # 2. 再用 question answers 翻页拉取该问题下 100+ 条全量回答（含大量偏短回答）
    qa_items = fetch_question_answers(cli, QUESTION_URL, target_count=120)
    for it in qa_items:
        token = str(it.get("ContentToken") or "").strip()
        summary = (it.get("Summary") or "").strip()
        if not token or not summary:
            continue
        if token in records:
            # 已有带简介和评论的富版本，不覆盖
            continue
        records[token] = {
            "sample_id": f"Q397751632_Ans_{token}",
            "domain": DOMAIN_LABEL,
            "query": QUESTION_TITLE,
            "title": QUESTION_TITLE,
            "content_type": it.get("ContentType") or "Answer",
            "url": it.get("Url") or f"{QUESTION_URL}/answer/{token}",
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

    all_recs = list(records.values())
    short_cnt = sum(1 for r in all_recs if len(r["content_text"]) < 350)
    mid_cnt = sum(1 for r in all_recs if 350 <= len(r["content_text"]) <= 900)
    long_cnt = sum(1 for r in all_recs if len(r["content_text"]) > 900)
    with_c = sum(1 for r in all_recs if r["top_comments"])

    out_pool = Path("data/single_topic_ev_regret.jsonl")
    out_pool.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_recs) + "\n",
        encoding="utf-8",
    )

    chunks_dir = Path("data/chunks")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in chunks_dir.glob("ev_regret_*.jsonl"):
        old.unlink()

    chunk_size = 20
    n_chunks = 0
    for i in range(0, len(all_recs), chunk_size):
        n_chunks += 1
        batch = all_recs[i : i + chunk_size]
        (chunks_dir / f"ev_regret_{n_chunks:02d}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in batch) + "\n",
            encoding="utf-8",
        )

    print(
        f"[OK] Single-topic pool ready: {len(all_recs)} answers -> {out_pool}\n"
        f"     short(<350字)={short_cnt}, mid(350-900字)={mid_cnt}, long(>900字)={long_cnt}, with_comments={with_c}\n"
        f"     Generated {n_chunks} chunks: ev_regret_01.jsonl .. ev_regret_{n_chunks:02d}.jsonl"
    )


if __name__ == "__main__":
    main()
