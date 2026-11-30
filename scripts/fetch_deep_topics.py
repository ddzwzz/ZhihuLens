#!/usr/bin/env python3
"""
深挖 4 大王牌知乎话题（共 36 路多切面检索），刻意【不去除任何噪音】（保留营销号、情绪宣泄、
短评、参数搬运、维权吐槽等原生态分布），仅做 sample_id 去重与严格排除已有训练集/评测集，
输出到 data/raw_deep_pool.jsonl 并按每批 15 条切分为 data/chunks/deep_chunk_XX.jsonl。
"""
import json
import os
import sys
from pathlib import Path

from fetch_samples import DEFAULT_CLI, fetch_zhihu_search, normalize_item

DEEP_TOPICS = [
    # 1. 新能源车（10路深挖）
    ("消费决策", "买电车 后悔 吐槽"),
    ("消费决策", "电车 冬天 续航 虚标 真实"),
    ("消费决策", "新能源车 保险 涨价 贵"),
    ("消费决策", "油车 转 电车 真实感受"),
    ("消费决策", "电车 锁电 电池衰减 维权"),
    ("消费决策", "10万以内 电车 推荐 避坑"),
    ("消费决策", "增程 混动 智商税 还是 真香"),
    ("消费决策", "小米 SU7 比亚迪 特斯拉 怎么选"),
    ("消费决策", "电车 二手 贬值 亏多少"),
    ("消费决策", "老小区 没充电桩 买电车 后悔"),
    # 2. 程序员35岁 & AI编程（10路深挖）
    ("职场规划", "35岁 程序员 被裁 真实出路"),
    ("职场规划", "大厂 裁员 N+1 真实经历"),
    ("科技AI", "AI编程 裁员 初级程序员 影响"),
    ("职场规划", "软件外包 驻场 程序员 陷阱"),
    ("职场规划", "程序员 转行 干什么 真实"),
    ("学业就业", "2026 计算机专业 还值得报吗"),
    ("职场规划", "大龄程序员 面试 被拒 真实"),
    ("职场规划", "独立开发 出海 真实收入 踩坑"),
    ("职场规划", "程序员 回老家 降薪 后悔"),
    ("科技AI", "AI写代码 返工 屎山 吐槽"),
    # 3. 买房/租房/提前还贷（8路深挖）
    ("房产理财", "高位买房 亏惨 断供 真实经历"),
    ("房产理财", "现在 抄底买房 还是 继续观望"),
    ("房产理财", "租房 一辈子 真实体验 利弊"),
    ("房产理财", "提前还房贷 划算吗 吐槽"),
    ("房产理财", "老破小 学区房 贬值 真实"),
    ("房产理财", "掏空六个钱包 买房 后悔"),
    ("房产理财", "卖房 亏本 真实经历"),
    ("房产理财", "房产中介 忽悠 买房 套路 避坑"),
    # 4. 读研/读博/就业（8路深挖）
    ("学业就业", "双非 考研 值得吗 后悔"),
    ("学业就业", "读博 延毕 退学 真实经历"),
    ("学业就业", "本科 直接工作 读研 差距"),
    ("职场规划", "考公 上岸 真实感受 后悔"),
    ("学业就业", "留学 水硕 回国 找不到工作"),
    ("学业就业", "文科 就业 出路 真实经历"),
    ("学业就业", "考研 培训班 智商税 避坑"),
    ("学业就业", "非全日制 研究生 含金量 认可度"),
]


def load_all_existing_ids() -> set[str]:
    ids = set()
    for p in [
        Path("data/raw_samples.jsonl"),
        Path("data/raw_pool_v1.jsonl"),
        Path("data/raw_eval_pool.jsonl"),
        Path("data/eval_set_chatml.jsonl"),
        Path("data/formal_eval_chatml.jsonl"),
    ]:
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    ids.add(json.loads(line)["sample_id"])
    return ids


def main():
    cli = os.environ.get("ZHIHU_CLI_PATH", DEFAULT_CLI)
    seen = load_all_existing_ids()
    records = []

    for idx, (domain, query) in enumerate(DEEP_TOPICS, 1):
        print(f"[{idx:02d}/{len(DEEP_TOPICS)}] [{domain}] {query}", file=sys.stderr)
        for item in fetch_zhihu_search(cli, query, 10):
            rec = normalize_item(item, domain, query)
            # 刻意不去除任何噪音（保留短文、高情绪、营销号），仅跳过完全空文本和重复ID
            if not rec["content_text"] or rec["sample_id"] in seen:
                continue
            seen.add(rec["sample_id"])
            records.append(rec)

    raw_out = Path("data/raw_deep_pool.jsonl")
    raw_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    chunks_dir = Path("data/chunks")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in chunks_dir.glob("deep_chunk_*.jsonl"):
        old.unlink()

    chunk_size = 15
    chunk_count = 0
    for i in range(0, len(records), chunk_size):
        chunk_count += 1
        batch = records[i : i + chunk_size]
        p = chunks_dir / f"deep_chunk_{chunk_count:02d}.jsonl"
        p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in batch) + "\n",
            encoding="utf-8",
        )

    with_c = sum(1 for r in records if r["top_comments"])
    with_b = sum(1 for r in records if r["author_badge_text"])
    with_h = sum(1 for r in records if r["author_headline"])
    print(
        f"[OK] Deep-fetched {len(records)} NEW raw samples (noise preserved, 0 overlap with train/eval) "
        f"(comments={with_c}, badge={with_b}, headline={with_h})"
    )
    print(f"[OK] Generated {chunk_count} chunks: deep_chunk_01.jsonl .. deep_chunk_{chunk_count:02d}.jsonl")


if __name__ == "__main__":
    main()
