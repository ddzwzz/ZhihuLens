#!/usr/bin/env python3
"""
生成 ZhihuLens Student v0.4（2,362 条通用泛化均衡 v1.2 数据集）双平台一键微调、盲测与实时部署 Notebook：
1. notebooks/train_qwen3_colab_v04.ipynb  —— Google Colab (自动适配 T4 / L4 / A100，含一键 OpenAI 兼容实时推理 API 单元)
2. notebooks/train_qwen3_kaggle_v04.ipynb —— Kaggle Free T4 x2 (30GB VRAM，原生 transformers+peft 零冲突)
"""
import ast
import json
from pathlib import Path


def make_nb(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def md(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(src: str) -> dict:
    clean_lines = [l for l in src.splitlines() if not l.lstrip().startswith("!")]
    ast.parse("\n".join(clean_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in src.splitlines()],
    }


def build_colab_v04() -> dict:
    cells = [
        md([
            "# ZhihuLens Student v0.4 — 通用知乎透视小模型一键微调、盲测与实时 API 部署\n",
            "\n",
            "本 Notebook 基于全新 **2,362 条通用均衡 Evidence-First v1.2 数据集**（`data/train_sft_v04.jsonl`，源自 **2,138 条纯净 Teacher 全量池**，覆盖 **17 个高活跃知乎话题/领域**，含 Wave 7 825 条富信息样本），旨在训练可对**任意用户搜索的知乎问题实时结构化整理**的通用小模型：\n",
            "1. **全维度分布彻底纠偏**：`本领域专业认证 284`、`跨领域认证 294`、`无认证硬核实测 236`、`四类实质评论各 149–233`，七大立场与核心角色高度均衡。\n",
            "2. **v1.2 宾语锚定 + Evidence-First 隐式推理**：先输出 `stance_target` / `persona_evidence` / `one_line_summary` / `atomic_claims` / `comment_delta`，再输出枚举判定，**零额外 Token 实现隐式思维链**。\n",
            "3. **Assistant-Only Loss Masking + LoRA `r=32, alpha=64` + NEFTune**：只对结构化 JSON 回复反传梯度，自动适配 **A100 / L4 / T4** 显存，1 行即可切换 `Qwen3-8B` / `Qwen3-14B`。\n",
            "4. **公平盲测 + 一键实时推理 API**：在 34 道零重叠未见新题上输出 **Fair Base vs v0.1 → v0.2 → v0.4** 进化表；并在最后一个可选单元提供 **一键 OpenAI 兼容实时推理隧道**，复制 3 行配置到本机 `.env` 即可在 Web Demo 里搜索任意知乎问题实时调用你刚训好的 v0.4 小模型！\n",
        ]),
        code("""# 1. 挂载 Google Drive（断点实时防丢，未授权时自动降级到本地 /content）并安装 Unsloth
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_DIR = '/content/drive/MyDrive/ZhihuLens_LoRA_v04'
except Exception as e:
    print(f'[WARN] 未挂载 Drive ({e})，将保存在本地 /content/ZhihuLens_LoRA_v04')
    DRIVE_DIR = '/content/ZhihuLens_LoRA_v04'

os.makedirs(DRIVE_DIR, exist_ok=True)
print(f'[OK] Checkpoint & output dir -> {DRIVE_DIR}')

!nvidia-smi
!pip install -q unsloth"""),
        code("""# 2. 自动从 GitHub 拉取最新 v0.4 通用均衡训练集 + 34 条正式盲测集 + Schema v1.2
import glob, json, os, re, time
from pathlib import Path
import torch

BASE_RAW = 'https://raw.githubusercontent.com/ddzwzz/ZhihuLens/main'
FILES = [
    ('train_sft_v04.jsonl', f'{BASE_RAW}/data/train_sft_v04.jsonl'),
    ('formal_eval_chatml.jsonl', f'{BASE_RAW}/data/formal_eval_chatml.jsonl'),
    ('tag_schema.json', f'{BASE_RAW}/schema/tag_schema.json'),
]
for fname, url in FILES:
    if Path(fname).exists():
        Path(fname).unlink()
    os.system(f'wget -q -O {fname} {url}')
    if not Path(fname).exists() or Path(fname).stat().st_size < 100:
        raise FileNotFoundError(f'自动下载 {fname} 失败，请检查网络或手动上传至 /content/')

# 根据 GPU 显存自动选择最佳安全配置（A100 / L4 可取消注释一行切到 Qwen3-14B 旗舰版！）
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
MODEL_NAME = 'unsloth/Qwen3-8B-unsloth-bnb-4bit'
# 如使用 Colab Pro L4 (24GB) 或 A100 (40/80GB)，强烈建议可尝试 14B 旗舰版：
# MODEL_NAME = 'unsloth/Qwen3-14B-unsloth-bnb-4bit'

if VRAM_GB >= 36.0:
    MAX_SEQ_LENGTH = 3584
    PER_DEVICE_BS = 4
    GRAD_ACCUM = 4
    LEARNING_RATE = 1.5e-4
    EVAL_BATCH_SIZE = 8
elif VRAM_GB >= 20.0:
    MAX_SEQ_LENGTH = 3072
    PER_DEVICE_BS = 2
    GRAD_ACCUM = 4
    LEARNING_RATE = 1.2e-4
    EVAL_BATCH_SIZE = 4
else:
    MAX_SEQ_LENGTH = 2816
    PER_DEVICE_BS = 1
    GRAD_ACCUM = 8
    LEARNING_RATE = 1.2e-4
    EVAL_BATCH_SIZE = 4

RUN_FAIR_BASELINE = True  # 设为 True 可顺便测一次「完整 Schema Prompt 的零样本原模型」做公平对比（结果自动缓存到 Drive）

TAG = 'qwen3_14b_v04' if '14B' in MODEL_NAME else 'qwen3_8b_v04'
OUTPUT_DIR = f'{DRIVE_DIR}/{TAG}_lora'
BASELINE_PATH = f'{DRIVE_DIR}/{TAG}_fair_baseline.json'
REPORT_PATH = f'{DRIVE_DIR}/{TAG}_eval_report.json'

train_rows = [json.loads(l) for l in Path('train_sft_v04.jsonl').open(encoding='utf-8') if l.strip()]
eval_rows = [json.loads(l) for l in Path('formal_eval_chatml.jsonl').open(encoding='utf-8') if l.strip()]
schema_text = Path('tag_schema.json').read_text(encoding='utf-8')
schema = json.loads(schema_text)
print(f'[OK] GPU VRAM={VRAM_GB:.1f}GB | Model={MODEL_NAME} | Train={len(train_rows)} | Eval={len(eval_rows)}')
print(f'[OK] MAX_SEQ_LENGTH={MAX_SEQ_LENGTH} | BS={PER_DEVICE_BS} x {GRAD_ACCUM} (Eff={PER_DEVICE_BS*GRAD_ACCUM}) | LR={LEARNING_RATE}')"""),
        code("""# 3. 加载 4-bit 基座模型与 Tokenizer，并定义统一批量评测函数
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

CORE_FIELDS = [
    ('role_type', ('author_profile', 'role_type')),
    ('domain_fit', ('author_profile', 'domain_fit')),
    ('interest_bias', ('author_profile', 'interest_bias')),
    ('experience_depth', ('author_profile', 'experience_depth')),
    ('stance', ('content_analysis', 'stance')),
    ('content_authenticity', ('content_analysis', 'content_authenticity')),
    ('comment_signal', ('comment_crosscheck', 'comment_signal')),
]

def validate_tags(ann: dict):
    for key in schema['required']:
        assert key in ann, f'missing {key}'
    ap_props = schema['properties']['author_profile']['properties']
    for f in ['role_type', 'domain_fit', 'interest_bias', 'experience_depth']:
        assert ann['author_profile'][f] in ap_props[f]['enum'], f'bad {f}'
    ca_props = schema['properties']['content_analysis']['properties']
    for f in ['stance', 'content_authenticity']:
        assert ann['content_analysis'][f] in ca_props[f]['enum'], f'bad {f}'
    cc_props = schema['properties']['comment_crosscheck']['properties']
    for f in ['comment_signal', 'vote_comment_ratio_hint', 'credibility_adjustment']:
        assert ann['comment_crosscheck'][f] in cc_props[f]['enum'], f'bad {f}'

def extract_json(text: str) -> dict:
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    m = re.search(r'```(?:json)?\\s*(\\{.*\\})\\s*```', text, flags=re.S)
    if m:
        text = m.group(1)
    return json.loads(text)

def run_batched_eval(eval_model, label: str, full_schema_prompt: bool = False, batch_size: int = EVAL_BATCH_SIZE):
    FastLanguageModel.for_inference(eval_model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = 'left'

    prompts, prompt_tok_counts = [], []
    for row in eval_rows:
        msgs = [dict(m) for m in row['messages'][:2]]
        if full_schema_prompt:
            msgs[0]['content'] += (
                '\\n\\n以下是必须严格遵守的完整 JSON Schema 与全部合法枚举值，请只输出符合该 Schema 的纯 JSON：\\n```json\\n'
                + schema_text + '\\n```'
            )
        p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts.append(p)
        prompt_tok_counts.append(len(tokenizer.encode(p, add_special_tokens=False)))

    outputs = []
    t0 = time.perf_counter()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=MAX_SEQ_LENGTH).to('cuda')
        with torch.no_grad():
            gen = eval_model.generate(
                **enc,
                max_new_tokens=1400,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        in_len = enc['input_ids'].shape[1]
        for j in range(len(batch)):
            outputs.append(tokenizer.decode(gen[j][in_len:], skip_special_tokens=True))
    total_sec = time.perf_counter() - t0
    tokenizer.padding_side = orig_side

    json_ok = schema_ok = 0
    strict_hits = {k: 0 for k, _ in CORE_FIELDS}
    field_hits = {k: 0 for k, _ in CORE_FIELDS}
    emo_errs, den_errs, bad_cases = [], [], []

    for row, gen_text in zip(eval_rows, outputs):
        gold = json.loads(row['messages'][2]['content'])
        try:
            pred = extract_json(gen_text)
            json_ok += 1
        except Exception as e:
            bad_cases.append({'sample_id': row['sample_id'], 'err': f'json: {e}'})
            continue

        diffs = {}
        for k, path in CORE_FIELDS:
            pv, gv = pred.get(path[0], {}).get(path[1]), gold[path[0]][path[1]]
            if pv == gv:
                field_hits[k] += 1
            else:
                diffs[k] = {'pred': pv, 'gold': gv}
        try:
            validate_tags(pred)
            schema_ok += 1
            for k, path in CORE_FIELDS:
                if pred.get(path[0], {}).get(path[1]) == gold[path[0]][path[1]]:
                    strict_hits[k] += 1
        except Exception as e:
            diffs['_schema_err'] = str(e)
        if diffs:
            bad_cases.append({'sample_id': row['sample_id'], 'diffs': diffs})
        try:
            emo_errs.append(abs(pred['content_analysis']['emotion_level'] - gold['content_analysis']['emotion_level']))
            den_errs.append(abs(pred['content_analysis']['info_density'] - gold['content_analysis']['info_density']))
        except Exception:
            pass

    n = len(eval_rows)
    res = {
        'label': label,
        'N': n,
        'avg_prompt_tokens': round(sum(prompt_tok_counts) / n, 1),
        'json_rate': round(json_ok / n * 100, 1),
        'schema_rate': round(schema_ok / n * 100, 1),
        'strict': {k: round(v / n * 100, 1) for k, v in strict_hits.items()},
        'per_field': {k: round(v / n * 100, 1) for k, v in field_hits.items()},
        'emotion_mae': round(sum(emo_errs) / len(emo_errs), 2) if emo_errs else None,
        'density_mae': round(sum(den_errs) / len(den_errs), 2) if den_errs else None,
        'avg_sec': round(total_sec / n, 2),
        'bad_cases_count': len(bad_cases),
        'bad_cases_sample': bad_cases[:10],
    }
    print(json.dumps({k: v for k, v in res.items() if k != 'bad_cases_sample'}, ensure_ascii=False, indent=2))
    return res

print('[OK] Base model and batched evaluator ready.')"""),
        code("""# 4. 【微调前公平基线】测一次「带完整 Schema 的零样本原模型」（已缓存到 Drive 则自动跳过）
fair_baseline = None
if Path(BASELINE_PATH).exists():
    fair_baseline = json.loads(Path(BASELINE_PATH).read_text(encoding='utf-8'))
    print('[CACHE] Loaded existing Fair Full-Schema Baseline:', fair_baseline['schema_rate'], '% schema')
elif RUN_FAIR_BASELINE:
    print(f'[RUN] Evaluating Fair Full-Schema Base Model (N=34, batch={EVAL_BATCH_SIZE})...')
    fair_baseline = run_batched_eval(model, label=f'Fair Base ({TAG}, Full-Schema Prompt)', full_schema_prompt=True)
    Path(BASELINE_PATH).write_text(json.dumps(fair_baseline, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[OK] Saved fair baseline -> {BASELINE_PATH}')"""),
        code("""# 5. 注入 LoRA (r=32, alpha=64) + Assistant-Only Loss Masking（只训练 JSON 输出，支持断点续训）
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

FastLanguageModel.for_training(model)
model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    lora_alpha=64,
    lora_dropout=0,
    bias='none',
    use_gradient_checkpointing='unsloth',
    random_state=42,
)

texts = [
    tokenizer.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    for r in train_rows
]
resp_marker = '<|im_start|>assistant\\n'
if '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' in texts[0]:
    resp_marker = '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'
assert resp_marker in texts[0], '未在训练文本中找到 assistant 起始标记！'
print('[INFO] Detected exact response_part marker:', repr(resp_marker))

train_ds = Dataset.from_dict({'text': texts})

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_ds,
    args=SFTConfig(
        dataset_text_field='text',
        max_length=MAX_SEQ_LENGTH,
        per_device_train_batch_size=PER_DEVICE_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_ratio=0.06,
        num_train_epochs=2,
        learning_rate=LEARNING_RATE,
        weight_decay=0.02,
        neftune_noise_alpha=5.0,
        logging_steps=10,
        save_strategy='steps',
        save_steps=50,
        save_total_limit=2,
        optim='adamw_8bit',
        lr_scheduler_type='cosine',
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        output_dir=OUTPUT_DIR,
        report_to='none',
    ),
)

trainer = train_on_responses_only(
    trainer,
    instruction_part='<|im_start|>user\\n',
    response_part=resp_marker,
)
sample_labels = trainer.train_dataset[0]['labels']
active_cnt = sum(1 for x in sample_labels if x != -100)
total_cnt = len(sample_labels)
print(f'[VERIFY] Loss Masking active tokens: {active_cnt}/{total_cnt} ({active_cnt/total_cnt:.1%})')
assert 0 < active_cnt < total_cnt * 0.85, 'Assistant-only masking 比例异常，请检查 resp_marker！'

ckpts = sorted(glob.glob(f'{OUTPUT_DIR}/checkpoint-*'))
print('已有断点:', ckpts)
train_stats = trainer.train(resume_from_checkpoint=bool(ckpts))
print(train_stats)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f'[OK] v0.4 LoRA weights saved permanently -> {OUTPUT_DIR}')"""),
        code("""# 6. 盲测 v0.4 并输出黑客松决赛级「四方科学对比表」（Fair Base vs v0.1 vs v0.2 vs v0.4）
v04 = run_batched_eval(model, label=f'Student v0.4 ({TAG}, 2362 Universal v1.2 Evidence-First)', full_schema_prompt=False)

v01 = {'schema_rate': 85.3, 'role_type': 58.8, 'domain_fit': 47.1, 'interest_bias': 52.9, 'stance': 52.9, 'comment_signal': 67.6}
v02 = {'schema_rate': 100.0, 'role_type': 73.5, 'domain_fit': 52.9, 'interest_bias': 61.8, 'stance': 47.1, 'comment_signal': 79.4}

Path(REPORT_PATH).write_text(
    json.dumps({'model': MODEL_NAME, 'fair_baseline': fair_baseline, 'v01': v01, 'v02': v02, 'v04': v04}, ensure_ascii=False, indent=2),
    encoding='utf-8',
)

print('\\n================ ZhihuLens 小模型进化与公平对比表 (N=34 未见新题) ================')
if fair_baseline:
    tok_save = round((1 - v04['avg_prompt_tokens'] / max(1, fair_baseline['avg_prompt_tokens'])) * 100, 1)
    print(f"平均输入 Prompt Tokens | Fair Base (Full Schema): {fair_baseline['avg_prompt_tokens']}  -->  v0.4 (Short Prompt): {v04['avg_prompt_tokens']}  (节省 {tok_save}%)")
    print(f"schema_rate            | Fair Base: {fair_baseline['schema_rate']:5.1f}% | v0.1: {v01['schema_rate']:5.1f}% | v0.2: {v02['schema_rate']:5.1f}% | v0.4: {v04['schema_rate']:5.1f}%")
else:
    print(f"schema_rate            | v0.1: {v01['schema_rate']:5.1f}% | v0.2: {v02['schema_rate']:5.1f}% | v0.4: {v04['schema_rate']:5.1f}%")

for k in ['role_type', 'domain_fit', 'interest_bias', 'stance', 'comment_signal']:
    fb_str = f"{fair_baseline['strict'][k]:5.1f}%" if fair_baseline else '  N/A '
    print(f"{k:22s} | Fair Base: {fb_str} | v0.1: {v01[k]:5.1f}% | v0.2: {v02[k]:5.1f}% | v0.4: {v04['strict'][k]:5.1f}% (vs v0.2: {v04['strict'][k]-v02[k]:+.1f}%)")

print(f"experience_depth       | v0.4: {v04['strict']['experience_depth']}% | content_authenticity: {v04['strict']['content_authenticity']}%")
print(f"Emotion MAE: {v04['emotion_mae']} | Density MAE: {v04['density_mae']} | Avg Latency: {v04['avg_sec']}s/条")
print(f'[OK] Full report saved -> {REPORT_PATH}')"""),
        md([
            "## 7. 【可选 · 一键直连 Web Demo】把刚训好的 v0.4 小模型暴露为 OpenAI 兼容实时推理接口\n",
            "\n",
            "训练并评测完毕后，如果你想立刻在本机 ZhihuLens Web Demo 中**搜索任意知乎问题 / 粘贴任意链接并用自己刚训好的 v0.4 小模型实时结构化整理**：\n",
            "1. 将下方 `START_LIVE_API = False` 改为 `True` 并单独运行该单元；\n",
            "2. 把控制台输出的 3 行 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` 复制到本地终端环境变量或 `.env` 后重启 `web/server_local.py` 即可！\n",
        ]),
        code("""# 7. 【可选】一键启动 v0.4 OpenAI 兼容实时推理服务 + Cloudflare 免费临时公网隧道
START_LIVE_API = False  # 需要直连本机 Web Demo 实测时改为 True 后运行本单元

if START_LIVE_API:
    !pip install -q fastapi uvicorn
    !wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
    !chmod +x /usr/local/bin/cloudflared

    import threading, subprocess, time, re
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    FastLanguageModel.for_inference(model)
    infer_lock = threading.Lock()
    api_app = FastAPI(title='ZhihuLens Student v0.4 OpenAI-Compatible API')

    class ChatReq(BaseModel):
        model: str = TAG
        messages: list[dict]
        temperature: float = 0.0
        max_tokens: int = 1200

    @api_app.post('/v1/chat/completions')
    def chat_completions(req: ChatReq):
        prompt = tokenizer.apply_chat_template(
            req.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        with infer_lock:
            enc = tokenizer([prompt], return_tensors='pt', truncation=True, max_length=MAX_SEQ_LENGTH).to('cuda')
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=min(req.max_tokens, 1400),
                    do_sample=(req.temperature > 0.05),
                    temperature=max(req.temperature, 0.1) if req.temperature > 0.05 else None,
                    pad_token_id=tokenizer.pad_token_id,
                )
            text = tokenizer.decode(gen[0][enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        return {
            'id': 'chatcmpl-zhihulens-v04',
            'object': 'chat.completion',
            'model': TAG,
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}],
        }

    threading.Thread(target=lambda: uvicorn.run(api_app, host='127.0.0.1', port=8099, log_level='warning'), daemon=True).start()
    time.sleep(2)
    proc = subprocess.Popen(
        ['/usr/local/bin/cloudflared', 'tunnel', '--url', 'http://127.0.0.1:8099'],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    public_url = ''
    for line in proc.stdout:
        m = re.search(r'https://[a-zA-Z0-9-]+\\.trycloudflare\\.com', line)
        if m:
            public_url = m.group(0)
            print('\\n================= 已就绪！复制到本机环境变量即可直连 Web Demo =================')
            print(f'LLM_BASE_URL={public_url}/v1')
            print('LLM_API_KEY=zhihulens-v04')
            print(f'LLM_MODEL=zhihulens-{TAG}')
            print('================================================================================\\n')
            break
    if public_url:
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
else:
    print('[SKIP] 实时推理隧道默认关闭（不影响一键 Run all 训练与评测）；需要直连 Web Demo 时将 START_LIVE_API 改为 True 后单跑本单元。')"""),
    ]
    return make_nb(cells)


def build_kaggle_v04() -> dict:
    cells = [
        md([
            "# ZhihuLens Student v0.4 — Kaggle Free T4 x2 (30GB) 原生 PyTorch+PEFT 零冲突版\n",
            "\n",
            "专为 **Kaggle Free GPU `T4 x2`（总显存 30GB，单次会话 12 小时）** 设计：\n",
            "- 全量拉取最新 **2,362 条通用均衡 Evidence-First v1.2 训练集**（`data/train_sft_v04.jsonl`，覆盖 17 个知乎领域/话题）；\n",
            "- 纯原生 `transformers + peft + accelerate` 零依赖冲突 + 精确 Token 级 Assistant-Only Loss Masking；\n",
            "- 已预置双卡并行与 FP32 LoRA 防 GradScaler 报错补丁，训练完自动在 34 道盲测集输出 **v0.1 → v0.2 → v0.4** 进化对比表。\n",
            "> **运行前请确认**：Kaggle 右侧 Settings 中 **Accelerator = GPU T4 x2** 且 **Internet = ON**。\n",
        ]),
        code("""# 1. 检查双 T4 GPU 并拉取最新 v0.4 通用均衡训练集与 34 条正式盲测集
import json, os, re, time
from pathlib import Path
import torch

!nvidia-smi
!pip install -q -U peft accelerate datasets

BASE_RAW = 'https://raw.githubusercontent.com/ddzwzz/ZhihuLens/main'
for fname, path in [
    ('train_sft_v04.jsonl', 'data/train_sft_v04.jsonl'),
    ('formal_eval_chatml.jsonl', 'data/formal_eval_chatml.jsonl'),
    ('tag_schema.json', 'schema/tag_schema.json'),
]:
    os.system(f'wget -q -O {fname} {BASE_RAW}/{path}')
    assert Path(fname).exists() and Path(fname).stat().st_size > 100, f'下载 {fname} 失败，请确认 Kaggle Internet 已开启！'

MODEL_NAME = 'Qwen/Qwen3-8B'
MAX_SEQ_LENGTH = 2816
OUTPUT_DIR = '/kaggle/working/zhihu_qwen3_8b_v04_lora'
REPORT_PATH = '/kaggle/working/eval_report_v04_kaggle.json'

train_rows = [json.loads(l) for l in Path('train_sft_v04.jsonl').open(encoding='utf-8') if l.strip()]
eval_rows = [json.loads(l) for l in Path('formal_eval_chatml.jsonl').open(encoding='utf-8') if l.strip()]
schema_text = Path('tag_schema.json').read_text(encoding='utf-8')
schema = json.loads(schema_text)
print(f'[OK] GPUs={torch.cuda.device_count()} | Train={len(train_rows)} | Eval={len(eval_rows)}')"""),
        code("""# 2. 原生 FP16 跨双 T4 加载 Qwen3-8B，并手工构造 100% 精确的 Assistant-Only Loss 数据集
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map='auto',
)
model.config.use_cache = False
model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.is_parallelizable = True
model.model_parallel = True

lora_cfg = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    lora_dropout=0.05,
    bias='none',
    task_type='CAUSAL_LM',
)
model = get_peft_model(model, lora_cfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.to(torch.float32)
model.print_trainable_parameters()

class AssistantOnlySFTDataset(Dataset):
    def __init__(self, rows):
        self.samples = []
        eos_id = tokenizer.eos_token_id
        for r in rows:
            prompt_str = tokenizer.apply_chat_template(
                r['messages'][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            ans_str = r['messages'][2]['content']
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            ans_ids = tokenizer.encode(ans_str, add_special_tokens=False) + [eos_id]
            max_prompt = MAX_SEQ_LENGTH - len(ans_ids)
            if max_prompt < 256:
                continue
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[:max_prompt]
            input_ids = prompt_ids + ans_ids
            labels = [-100] * len(prompt_ids) + ans_ids
            self.samples.append({
                'input_ids': input_ids,
                'attention_mask': [1] * len(input_ids),
                'labels': labels,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_fn(features):
    max_len = max(len(f['input_ids']) for f in features)
    pad_id = tokenizer.pad_token_id
    input_ids, attention_mask, labels = [], [], []
    for f in features:
        pad_n = max_len - len(f['input_ids'])
        input_ids.append(f['input_ids'] + [pad_id] * pad_n)
        attention_mask.append(f['attention_mask'] + [0] * pad_n)
        labels.append(f['labels'] + [-100] * pad_n)
    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
        'labels': torch.tensor(labels, dtype=torch.long),
    }

train_ds = AssistantOnlySFTDataset(train_rows)
s0 = train_ds[0]
act = sum(1 for x in s0['labels'] if x != -100)
print(f'[VERIFY] Prepared {len(train_ds)} samples | sample[0] active JSON tokens={act}/{len(s0["labels"])} ({act/len(s0["labels"]):.1%})')"""),
        code("""# 3. 启动 LoRA v0.4 训练（2,362 条 × 2 epochs ≈ 590 步，双 T4 约 75-95 分钟）
train_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=2,
    learning_rate=1.2e-4,
    warmup_ratio=0.06,
    weight_decay=0.02,
    neftune_noise_alpha=5.0,
    lr_scheduler_type='cosine',
    fp16=True,
    logging_steps=10,
    save_strategy='steps',
    save_steps=100,
    save_total_limit=2,
    report_to='none',
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=train_args,
    train_dataset=train_ds,
    data_collator=collate_fn,
)
stats = trainer.train()
print(stats)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f'[OK] v0.4 LoRA saved -> {OUTPUT_DIR}')"""),
        code("""# 4. 批量 4x 评测 34 条正式盲测集，并输出 v0.1 → v0.2 → v0.4 进化对比表
model.eval()
model.config.use_cache = True
tokenizer.padding_side = 'left'

CORE_FIELDS = [
    ('role_type', ('author_profile', 'role_type')),
    ('domain_fit', ('author_profile', 'domain_fit')),
    ('interest_bias', ('author_profile', 'interest_bias')),
    ('experience_depth', ('author_profile', 'experience_depth')),
    ('stance', ('content_analysis', 'stance')),
    ('content_authenticity', ('content_analysis', 'content_authenticity')),
    ('comment_signal', ('comment_crosscheck', 'comment_signal')),
]

def validate_tags(ann: dict):
    for key in schema['required']:
        assert key in ann
    ap_props = schema['properties']['author_profile']['properties']
    for f in ['role_type', 'domain_fit', 'interest_bias', 'experience_depth']:
        assert ann['author_profile'][f] in ap_props[f]['enum']
    ca_props = schema['properties']['content_analysis']['properties']
    for f in ['stance', 'content_authenticity']:
        assert ann['content_analysis'][f] in ca_props[f]['enum']
    cc_props = schema['properties']['comment_crosscheck']['properties']
    for f in ['comment_signal', 'vote_comment_ratio_hint', 'credibility_adjustment']:
        assert ann['comment_crosscheck'][f] in cc_props[f]['enum']

def extract_json(text: str) -> dict:
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    m = re.search(r'```(?:json)?\\s*(\\{.*\\})\\s*```', text, flags=re.S)
    if m:
        text = m.group(1)
    return json.loads(text)

prompts = [
    tokenizer.apply_chat_template(r['messages'][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    for r in eval_rows
]

outputs = []
t0 = time.perf_counter()
BATCH_SIZE = 4
for i in range(0, len(prompts), BATCH_SIZE):
    batch = prompts[i:i + BATCH_SIZE]
    enc = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=MAX_SEQ_LENGTH).to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=1400, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    in_len = enc['input_ids'].shape[1]
    for j in range(len(batch)):
        outputs.append(tokenizer.decode(gen[j][in_len:], skip_special_tokens=True))
elapsed = time.perf_counter() - t0

json_ok = schema_ok = 0
strict_hits = {k: 0 for k, _ in CORE_FIELDS}
field_hits = {k: 0 for k, _ in CORE_FIELDS}
emo_errs, den_errs = [], []
for row, out in zip(eval_rows, outputs):
    gold = json.loads(row['messages'][2]['content'])
    try:
        pred = extract_json(out)
        json_ok += 1
        for k, p in CORE_FIELDS:
            if pred.get(p[0], {}).get(p[1]) == gold[p[0]][p[1]]:
                field_hits[k] += 1
        validate_tags(pred)
        schema_ok += 1
        for k, p in CORE_FIELDS:
            if pred.get(p[0], {}).get(p[1]) == gold[p[0]][p[1]]:
                strict_hits[k] += 1
        emo_errs.append(abs(pred['content_analysis']['emotion_level'] - gold['content_analysis']['emotion_level']))
        den_errs.append(abs(pred['content_analysis']['info_density'] - gold['content_analysis']['info_density']))
    except Exception:
        pass

n = len(eval_rows)
v04 = {
    'label': 'Student v0.4 (Kaggle T4x2, 2362 Universal v1.2 Evidence-First)',
    'N': n,
    'json_rate': round(json_ok / n * 100, 1),
    'schema_rate': round(schema_ok / n * 100, 1),
    'strict': {k: round(v / n * 100, 1) for k, v in strict_hits.items()},
    'per_field': {k: round(v / n * 100, 1) for k, v in field_hits.items()},
    'emotion_mae': round(sum(emo_errs) / len(emo_errs), 2) if emo_errs else None,
    'density_mae': round(sum(den_errs) / len(den_errs), 2) if den_errs else None,
    'avg_sec': round(elapsed / n, 2),
}
v01 = {'schema_rate': 85.3, 'role_type': 58.8, 'domain_fit': 47.1, 'interest_bias': 52.9, 'stance': 52.9, 'comment_signal': 67.6}
v02 = {'schema_rate': 100.0, 'role_type': 73.5, 'domain_fit': 52.9, 'interest_bias': 61.8, 'stance': 47.1, 'comment_signal': 79.4}
Path(REPORT_PATH).write_text(json.dumps({'v01': v01, 'v02': v02, 'v04': v04}, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(v04, ensure_ascii=False, indent=2))
print('\\n=== v0.1 (236) -> v0.2 (582) -> v0.4 (2362 Universal v1.2 Evidence-First) ===')
for k in ['role_type', 'domain_fit', 'interest_bias', 'stance', 'comment_signal']:
    print(f"{k:16s} | v0.1: {v01[k]:5.1f}% -> v0.2: {v02[k]:5.1f}% -> v0.4: {v04['strict'][k]:5.1f}% (vs v0.2: {v04['strict'][k]-v02[k]:+.1f}%)")"""),
    ]
    return make_nb(cells)


def main():
    out_dir = Path("notebooks")
    out_dir.mkdir(parents=True, exist_ok=True)
    c_path = out_dir / "train_qwen3_colab_v04.ipynb"
    k_path = out_dir / "train_qwen3_kaggle_v04.ipynb"
    c_path.write_text(json.dumps(build_colab_v04(), ensure_ascii=False, indent=2), encoding="utf-8")
    k_path.write_text(json.dumps(build_kaggle_v04(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Generated & AST-verified -> {c_path}")
    print(f"[OK] Generated & AST-verified -> {k_path}")


if __name__ == "__main__":
    main()
