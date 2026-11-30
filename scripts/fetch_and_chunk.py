#!/usr/bin/env python3
"""
跨 8 大知乎高频场景批量抓取 200+ 条真实问答/文章样本（含作者简介、认证、赞评数、精选评论），
自动去重、排除固定评测集 sample_id（防数据泄露），并按固定批大小切分到 data/chunks/，
供看山工作台批量 Teacher 标注使用。
"""
import argparse
import json
import os
import sys
from pathlib import Path

from fetch_samples import DEFAULT_CLI, fetch_zhihu_search, normalize_item

MULTI_DOMAIN_TOPICS = [
    # 1. 消费决策（最容易出现营销号/真实车主/评论打脸）
    ("消费决策", "新能源车 值得买吗"),
    ("消费决策", "扫地机器人 智商税 真实体验"),
    ("消费决策", "苹果 华为 手机 怎么选 真实感受"),
    # 2. 职场规划
    ("职场规划", "程序员 35岁 危机 真实经历"),
    ("职场规划", "裸辞 后悔 真实体验"),
    ("职场规划", "体制内 公务员 真实感受 辞职"),
    # 3. 科技与AI
    ("科技AI", "AI 编程 会取代 程序员吗"),
    ("科技AI", "大模型 本地部署 值得吗 显卡"),
    ("科技AI", "人形机器人 落地 泡沫"),
    # 4. 学业与就业
    ("学业就业", "读研 还是 直接工作 后悔"),
    ("学业就业", "读博 后悔 真实经历 劝退"),
    ("学业就业", "留学 性价比 回国 就业"),
    # 5. 房产与理财
    ("房产理财", "现在 买房 还是 租房 划算"),
    ("房产理财", "提前还房贷 划算吗 真实经历"),
    ("房产理财", "普通人 理财 买黄金 还是 基金"),
    # 6. 生活与健康
    ("健康生活", "近视手术 后悔 真实体验"),
    ("健康生活", "长期熬夜 体检 真实经历"),
    ("健康生活", "养猫 后悔 真实开销"),
    # 7. 情感与家庭
    ("情感家庭", "结婚 后悔 还是 值得 真实感受"),
    ("情感家庭", "丁克 中年 后悔 真实经历"),
    # 8. 行业与社会争议
    ("行业争议", "预制菜 到底 能不能吃 行业内幕"),
    ("行业争议", "延迟退休 普通人 影响 算账"),
    ("行业争议", "网约车 司机 真实收入 还能干吗"),
    ("行业争议", "餐饮 创业 失败 真实经历"),
]


def load_excluded_ids(eval_path: Path, already_labeled_path: Path | None = None) -> set[str]:
    excluded = set()
    if eval_path.exists():
        for line in eval_path.open(encoding="utf-8"):
            if line.strip():
                excluded.add(json.loads(line)["sample_id"])
    if already_labeled_path and already_labeled_path.exists():
        for line in already_labeled_path.open(encoding="utf-8"):
            if line.strip():
                obj = json.loads(line)
                sid = obj.get("sample_id") or obj.get("raw", {}).get("sample_id")
                if sid:
                    excluded.add(sid)
    return excluded


def main():
    parser = argparse.ArgumentParser(description="Batch fetch multi-domain Zhihu samples and split into chunks")
    parser.add_argument("--cli", default=os.environ.get("ZHIHU_CLI_PATH", DEFAULT_CLI))
    parser.add_argument("--count", type=int, default=10, help="Results per query (max 10)")
    parser.add_argument("--chunk-size", type=int, default=15, help="Samples per chunk file")
    parser.add_argument("--raw-out", default="data/raw_pool_v1.jsonl")
    parser.add_argument("--chunks-dir", default="data/chunks")
    parser.add_argument("--eval-file", default="data/eval_set_chatml.jsonl")
    args = parser.parse_args()

    raw_out = Path(args.raw_out)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    chunks_dir = Path(args.chunks_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    eval_ids = load_excluded_ids(Path(args.eval_file))
    seen_ids = set()
    all_records = []

    for idx, (domain, query) in enumerate(MULTI_DOMAIN_TOPICS, 1):
        print(f"[{idx:02d}/{len(MULTI_DOMAIN_TOPICS)}] [{domain}] {query}", file=sys.stderr)
        items = fetch_zhihu_search(args.cli, query, args.count)
        for item in items:
            rec = normalize_item(item, domain, query)
            if not rec["content_text"] or rec["sample_id"] in seen_ids:
                continue
            seen_ids.add(rec["sample_id"])
            all_records.append(rec)

    with raw_out.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 切分训练集候选池（严格排除评测集 sample_id）
    train_candidates = [r for r in all_records if r["sample_id"] not in eval_ids]

    # 清理旧分片
    for old in chunks_dir.glob("chunk_*.jsonl"):
        old.unlink()

    chunk_files = []
    for i in range(0, len(train_candidates), args.chunk_size):
        chunk_idx = i // args.chunk_size + 1
        chunk_path = chunks_dir / f"chunk_{chunk_idx:02d}.jsonl"
        batch = train_candidates[i : i + args.chunk_size]
        with chunk_path.open("w", encoding="utf-8") as cf:
            for rec in batch:
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        chunk_files.append((chunk_path.name, len(batch)))

    with_comments = sum(1 for r in train_candidates if r["top_comments"])
    with_badge = sum(1 for r in train_candidates if r["author_badge_text"])
    with_headline = sum(1 for r in train_candidates if r["author_headline"])
    print(
        f"[OK] Total unique={len(all_records)}, excluded_eval={len(all_records)-len(train_candidates)}, "
        f"train_pool={len(train_candidates)} (comments={with_comments}, badge={with_badge}, headline={with_headline})"
    )
    print(f"[OK] Generated {len(chunk_files)} chunks in {chunks_dir}: {chunk_files[0][0]} .. {chunk_files[-1][0]}")


if __name__ == "__main__":
    main()
