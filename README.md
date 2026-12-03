# ZhihuLens · 知乎认知透视镜

> **知乎黑客松 S3｜湾区共创季「AI × 知识与探索」参赛作品**  
> **核心理念**：不把 500 个回答压缩成 1 段千篇一律的“标准答案”，而是用**自研 8B 正交精标小模型 + 评论区互证引擎**，把纷繁长短讨论还原为一张带**回答者身份、成立前提、时间演化与原文溯源**的「认知地形图」——帮读者 10 秒看清**「什么处境的人，在什么前提下，说了什么话」**，再精准跳转最契合自己的知乎原回答精读。

---

## 核心产品能力（全栈实装，深浅双色编辑部体验）

1. **「阅读折叠纯情绪 × 全景统计 100% 保真」双层信息架构**
   - 仅从阅读卡片折叠「高情绪 ≥4 且低干货 ≤2」的纯情绪短评，完整保留「带情绪但有干货」的真知灼见，同时将 100% 样本原样计入全景光谱与指标，绝不丢弃沉默或激昂的大多数。
2. **显式「立场锚定宾语」与交互式丝滑光谱（双口径对照）**
   - 每个问题显式锚定统一命题宾语，彻底消除开放争议题极性漂移；支持一键切换 **「全量发声口径 ↔ 高赞加权口径」**，同时看见高共鸣代表观点与全样本分布温差，悬停查看细分构成、点击直筛证据池。
3. **群体认知反差发现 × 双群体并排对比 PK × 时间趋势演化**
   - 自动检出样本量充足的不同身份群体间的最大立场反差，支持一键展开双栏并排论点对照；在具多年度时间戳的话题下自动浮现 **「时间趋势」** 视图追踪长期共识漂移。
4. **知乎开放平台全栈联动：通用即搜即析（SSE 流式渐进透视）× 知乎 OAuth 关注圈对比**
   - 顶栏支持直接**输入任意搜索关键词或粘贴任意知乎问题链接**，通过官方 API 实时拉取并以 **SSE 流式渐进渲染**动态绘制光谱与证据池（无重型磁盘存储负担，内存轻 LRU 上限可控）；
   - 按知乎黑客松标准实现服务端 **OAuth 2.0 授权登录与关注列表（`followees`）接口**，置顶「我关注的答主」光谱条与全站大盘对比（未配置 OAuth 凭据前诚实标注「OAuth 预览态」）。
5. **条件匹配导航器 & 定向群体追问 & 评论互证**
   - 勾选 1–3 个自身硬条件（身份/场景/细分特征），即刻匹配「与我处境一致的人」的立场与代表结论；右栏自动提取知乎评论区独有的**同经历交叉印证**与**盲区补充/质疑提醒**，每条结论点击直达右侧全文抽屉并一键跳转知乎原文。

---

## 自训垂类小模型战绩：ZhihuLens Student v0.4（Qwen3-8B LoRA）

依托 **Schema v1.2 显式宾语 + Evidence-First 隐式推理键序（先抽证据/摘要/前提，再判分类）+ Assistant-Only Loss Masking + LoRA (`r=32, alpha=64`) + NEFTune**，在 **2,362 条**跨 17 领域均衡训练集（源自 **2,138 条**纯净 Teacher 池）上于单卡 NVIDIA L4 完成 2 轮微调。

在 **34 道零正文泄露独立盲测集**（[data-audit.json](eval_reports/v04/data-audit.json) 完整 SHA-256 核验 `sample_id / user_prompt / answer_body` 均 0 重叠）上，对比**「给原基座喂满 3,078 Tokens 完整 Schema 的 Fair Baseline」**：

| 评测指标 (`N = 34` 正式盲测) | **Fair Base**<br>*(Qwen3-8B + 完整 Schema)* | **v0.1**<br>*(236 条)* | **v0.2**<br>*(582 条)* | **v0.4（最新交付）**<br>*(2,362 条 v1.2)* | **vs Fair Base** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **平均输入 Prompt Tokens** | `3,077.8` | ~776 | ~776 | **`775.8`** | **节省 74.8%** |
| **完整 JSON Schema 严格合规率** | `82.4%` | — | — | **`100.0%`** | **`+17.6%`** |
| **`stance`（核心立场）** | `44.1%` | `52.9%` | `47.1%` | **`82.4%`** | **`+38.3%`** |
| **`experience_depth`（经验深度）** | `35.3%` | — | — | **`82.4%`** | **`+47.1%`** |
| **`comment_signal`（评论互证）** | `38.2%` | `67.6%` | `79.4%` | **`82.4%`** | **`+44.2%`** |
| **`role_type`（回答者身份）** | `35.3%` | `58.8%` | `73.5%` | **`76.5%`** | **`+41.2%`** |
| **`domain_fit`（背景相关性）** | `29.4%` | `47.1%` | `52.9%` | **`76.5%`** | **`+47.1%`** |
| **`content_authenticity`（真实度）** | `58.8%` | — | — | **`73.5%`** | **`+14.7%`** |
| **`interest_bias`（利益动机）** | `61.8%` | `52.9%` | `61.8%` | **`67.6%`** | **`+5.8%`** |
| **7 维核心字段宏平均** | `43.3%` | — | — | **`77.3%`** | **`+34.0%`** |
| **Emotion / Density MAE (1–5分)** | `0.62 / 0.68` | — | — | **`0.29 / 0.47`** | **误差降 53% / 31%** |

- 完整可复现审计与评测文件归档于 [`eval_reports/v04/`](eval_reports/v04/)（含 SHA-256 哈希、环境包版本与逐题差异样本）。
- 一键复现与微调 Notebook：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ddzwzz/ZhihuLens/blob/main/notebooks/train_qwen3_colab_v04.ipynb)

---

## 目录结构

```text
├── schema/tag_schema.json                     # 正交精细标注 Schema (v1.2，含显式 stance_target)
├── prompts/teacher_prompt.md                  # Teacher 蒸馏与 Student 推理统一规范
├── data/
│   ├── merged_annotated.jsonl                 # 2,228 条覆盖 17 个话题/领域的全量结构化库
│   ├── train_sft_chatml.jsonl                 # 2,138 条纯净 Teacher SFT 池（自动隔离评测与学生产物）
│   ├── train_sft_v04.jsonl                    # 2,362 条 v0.4 通用均衡 Evidence-First 训练集
│   ├── formal_eval_chatml.jsonl               # 34 条零正文泄露正式盲测集
│   └── labeled/                               # 各波次分片标注（含 Wave 1–7）
├── eval_reports/v04/                          # v0.4 可复现盲测报告、公平基线与数据泄露审计
├── notebooks/
│   ├── train_qwen3_colab_v04.ipynb            # Colab 一键微调、盲测与可选实时推理 API 隧道
│   └── train_qwen3_kaggle_v04.ipynb           # Kaggle Free T4 x2 原生 PEFT 零冲突微调版
├── scripts/
│   ├── merge_and_validate.py                  # 全量 Schema 校验、分片同序硬校验与 SFT 合并
│   ├── build_v04_dataset.py                   # 构建 v0.4 均衡 Evidence-First 数据集
│   ├── precheck.py                            # v1.2 前置质检工具（枚举/宾语/短分面校验）
│   └── eval_student.py                        # 公平基线与微调小模型盲测评测脚本
├── web/
│   ├── engine.py                              # 纯 Python 标准库核心引擎（光谱/PK/OAuth/SSE 实时透视）
│   ├── server_local.py                        # 零依赖本机一键启动服务（支持 SSE 与 HttpOnly OAuth 会话）
│   ├── app.py                                 # FastAPI 生产版入口（支持 Docker / 云容器部署）
│   └── static/index.html                      # 瓷白蓝调 / 护眼午夜深色双主题交互式前端
├── Dockerfile                                 # 生产容器一键部署
└── .env.example                               # 环境变量模板（严禁提交任何真实密钥）
```

---

## 快速上手

### 1. 本机零依赖启动 Web Demo（无需安装任何第三方库）
```bash
python web/server_local.py 8088
# 浏览器打开 http://127.0.0.1:8088
```

### 2. 配置知乎开放平台 API、OAuth 登录与自训 v0.4 小模型实时接入
复制 `.env.example` 为 `.env`（或注入云平台环境变量）：
- `ZHIHU_ACCESS_SECRET`：启用任意关键词搜索 / 粘贴任意知乎链接实时透视；
- `ZHIHU_OAUTH_APP_ID` / `ZHIHU_OAUTH_APP_KEY` / `ZHIHU_OAUTH_REDIRECT_URI`：开启真实知乎 OAuth 登录与「我关注的答主」视角对照；
- `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`：接入你部署的 **ZhihuLens Qwen3-8B LoRA v0.4**（如 vLLM / Colab 推理隧道）或任意 OpenAI 兼容模型；当 `LLM_MODEL` 含 `zhihulens` / `v04` 时自动使用与训练集 100% 同分布的 775 Token 短 Prompt。

### 3. 云端生产部署（FastAPI + Docker）
仓库根目录自带 `Dockerfile`（运行 `web/app.py`，监听端口 `8000`），可直接部署至 Azure Container Apps / Railway / Render / 任意云服务器获得公网 HTTPS 体验链接。
