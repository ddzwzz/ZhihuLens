# 看山工作台批量 Teacher 标注操作指南

所有待标注分片均已自动去重并剔除评测集，存放在 `data/chunks/chunk_01.jsonl` ~ `chunk_XX.jsonl`（每批 15 条）。

---

## 方式 A：单批稳妥标注（每次复制发给看山工作台，改一下编号即可）

```text
请严格阅读本项目的 schema/tag_schema.json（v1.1）和 prompts/teacher_prompt.md，
完整读取 data/chunks/chunk_01.jsonl 中的全部样本（共 15 条），
逐条进行正交精细打标，结果按 JSONL 格式（每行一个 {"sample_id": "...", "tags": {...}}）写入 data/labeled/chunk_01.jsonl。

严格要求：
1. 必须覆盖该文件全部 15 条样本，不得遗漏或截断；
2. 所有枚举字段必须严格匹配 schema/tag_schema.json v1.1 的 enum 定义（叙事/经历类文章 stance 优先用「客观陈述/经历分享」）；
3. 每条必须结合 author_headline、author_badge_text、top_comments 做交叉验证，严禁脑补未提及的个人背景；
4. 写完后请自检 JSONL 每行是否可被 json.loads 正常解析且行数等于输入行数。
```

---

## 方式 B：连续多批自动跑（如果看山工作台支持长程 Agent 任务）

```text
请严格遵循 schema/tag_schema.json（v1.1）和 prompts/teacher_prompt.md，
依次处理 data/chunks/chunk_01.jsonl 到 chunk_05.jsonl（共 5 个文件，每个文件 15 条样本）。
每个文件处理完后，将其标注结果（每行一个 {"sample_id": "...", "tags": {...}}）写入对应的 data/labeled/chunk_XX.jsonl，
并运行 python scripts/merge_and_validate.py 确认 0 报错后再继续下一个文件。
```

---

## 标完后一键质检与合并

在终端（或告诉我一声）运行：

```bash
python scripts/merge_and_validate.py
```

脚本会自动：
1. 按 `schema/tag_schema.json` 逐条做枚举与结构校验；
2. 报告任何格式错误到 `data/retry_failed.jsonl`；
3. 自动合并黄金集 + 所有合格分片，排除评测集防泄露，输出可直接用于 LLaMA-Factory 微调的 `data/train_sft_chatml.jsonl`！
