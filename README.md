# ZhihuLens · 知乎认知重构引擎

> 知乎黑客松 S3「AI × 知识与探索」参赛项目  
> **核心理念**：用正交精细打标、评论区交叉反杀与长回答观点简并，帮用户在纷繁的知乎问答中 3 秒看清**「什么样的人，在说什么样的话」**。

## 目录结构

```text
├── schema/tag_schema.json               # 回答者×观点×评论正交打标 Schema (v1.1)
├── prompts/teacher_prompt.md            # Teacher 蒸馏与 Student 推理统一规范
├── data/
│   ├── merged_annotated.jsonl           # 240 条覆盖 8 大领域的真实标注库
│   ├── train_sft_chatml.jsonl           # 236 条 ChatML SFT 训练集（零泄露）
│   ├── eval_set_chatml.jsonl            # 黄金评测集（4 条）
│   └── chunks/                          # 原始采集分片与独立评测集分片
├── scripts/
│   ├── fetch_and_chunk.py               # 调用 zhihu-cli 跨领域批量采集并分片
│   ├── merge_and_validate.py            # 全量 Schema 校验与 SFT 训练集一键合并
│   ├── distill.py                       # 通用 OpenAI 兼容 API 批量蒸馏脚本
│   ├── eval_student.py                  # 微调前后自动评测对比脚本
│   └── query_persona.py                 # 命令行版「……的人怎么看」定向群体查询
├── configs/
│   ├── lora_qwen_llamafactory.yaml      # LLaMA-Factory Qwen2.5-7B LoRA 微调配置
│   └── dataset_info.json                # LLaMA-Factory 数据集注册配置
├── notebooks/
│   └── train_qwen3_unsloth.ipynb        # Google Colab / Kaggle 一键 Unsloth 微调与评测
├── web/
│   ├── engine.py                        # 纯 Python 标准库核心分析与定向问答引擎
│   ├── server_local.py                  # 本机零依赖一键启动 Web Demo
│   ├── app.py                           # FastAPI 生产版后端（供 Docker / Azure）
│   └── static/index.html                # 交互式前端 UI（矩阵/去噪/预警/定向提问）
├── Dockerfile                           # Azure Container Apps 一键容器部署
└── .env.example                         # 环境变量模板（密钥仅通过环境变量注入）
```

## 快速上手（队友协同指南）

### 1. 本机零依赖预览 Web Demo
```bash
python web/server_local.py
# 浏览器打开 http://127.0.0.1:8000
```

### 2. 训练垂类打标小模型（LoRA SFT）
- **云端 GPU（LLaMA-Factory）**：直接使用 `data/train_sft_chatml.jsonl` 与 `configs/lora_qwen_llamafactory.yaml`。
- **Colab / Kaggle GPU**：上传 `notebooks/train_qwen3_unsloth.ipynb` + `train_sft_chatml.jsonl` + `tag_schema.json` + 评测集即可一键跑通并输出微调前后对比表。

### 3. 部署到 Azure Container Apps
将本仓库直接绑定到 Azure Container Apps（自动识别根目录 `Dockerfile`，端口 `8000`），在 Azure 环境变量中按 `.env.example` 配置 `ZHIHU_ACCESS_SECRET` 及可选的 `LLM_*` 参数即可获得公网 HTTPS 访问链接。

## 后续功能规划（Roadmap）
- [ ] **知乎 OAuth 登录 + 「我关注的人怎么看」视角**（100% 官方 API 合规，兼顾黑客松人气奖加分）：接入 `hackathon-oauth` 后，合法读取当前授权用户的关注列表（`followees`）与收藏夹，在问题分析页与「……的人怎么看」中优先高亮/筛选用户关注的答主观点。
- [ ] **自训垂类小模型接入**：挂载微调后的 Qwen3 LoRA 推理端点，并在前端增加「自训垂类模型 vs 通用大模型」实时切换与评测对比面板。
