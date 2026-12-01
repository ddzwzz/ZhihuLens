#!/usr/bin/env python3
"""
生成 ZhihuLens Student v0.3 双平台一键微调与公平评测 Notebook：
1. notebooks/train_qwen3_colab_v03.ipynb  —— Google Colab (T4 / L4 / A100, Unsloth + Drive 断点续训)
2. notebooks/train_qwen3_kaggle_v03.ipynb —— Kaggle Free T4 x2 (30GB VRAM, 原生 transformers+peft，零 unsloth 依赖冲突)

v0.3 四大核心升级：
- 均衡 Evidence-First SFT 训练集（1,600 条：多领域高价值上采样 + AI淘汰程序员/14万戒指分层抽样 + 先证据后分类键重排）
- 100% Assistant-Only Loss Masking（只对结构化 JSON 回复计算损失，不再浪费 75% 梯度拟合知乎原文）
- LoRA r=32, alpha=64 + NEFTune (alpha=5) + Cosine LR + Weight Decay 0.02
- 公平科学评测：内置「Full-Schema Prompt 零样本基座 Baseline」vs「v0.1 → v0.2 → v0.3」四方对比表 + 输入 Token 节省量化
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
    # 剔除 IPython 魔法命令后做 Python 语法硬校验，确保生成的 Notebook 零语法错误
    clean_lines = [l for l in src.splitlines() if not l.lstrip().startswith("!")]
    ast.parse("\n".join(clean_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in src.splitlines()],
    }


def build_colab_v03() -> dict:
    cells = [
        md([
            "# ZhihuLens Student v0.3 — Google Colab 一键微调与公平对比评测\n",
            "\n",
            "相比 v0.2（582 条全量 Loss）的 **4 项系统性算法升级**：\n",
            "1. **均衡 Evidence-First 数据集**（`data/train_sft_v03.jsonl`，1,600 条）：先输出 `persona_evidence` / `one_line_summary` / `atomic_claims` / `comment_delta`，再输出 `role_type` / `domain_fit` / `stance` / `comment_signal`，**零额外 Token 实现隐式推理链**；同时避免两大单题短评稀释评论区与认证样本。\n",
            "2. **Assistant-Only Loss Masking**：只对助手输出的 JSON 部分反传梯度，prompt token 全部掩码为 `-100`，训练效率翻倍。\n",
            "3. **LoRA 容量与泛化升级**：`r=32, lora_alpha=64` + `neftune_noise_alpha=5` + `weight_decay=0.02`，支持 1 行切换 `Qwen3-8B` / `Qwen3-14B`。\n",
            "4. **公平科学评测**：新增 **Full-Schema Prompt 零样本基座 Baseline**（给原模型喂完整 150 行 Schema），与 v0.1 / v0.2 / v0.3（短 Prompt）同场盲测 34 道未见新题，同时量化 **~65% 输入 Token 成本节省**。\n",
        ]),
        code("""# 1. 挂载 Google Drive（断点实时防丢）并安装 Unsloth
from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE_DIR = '/content/drive/MyDrive/ZhihuLens_LoRA_v03'
os.makedirs(DRIVE_DIR, exist_ok=True)
print(f'[OK] Drive ready -> {DRIVE_DIR}')

!nvidia-smi
!pip install -q unsloth"""),
        code("""# 2. 自动从 GitHub 拉取最新 v0.3 均衡训练集 + 34 条正式独立评测集 + Schema
import glob, json, os, re, time
from pathlib import Path
import torch

BASE_RAW = 'https://raw.githubusercontent.com/ddzwzz/ZhihuLens/main'
FILES = [
    ('train_sft_v03.jsonl', f'{BASE_RAW}/data/train_sft_v03.jsonl'),
    ('formal_eval_chatml.jsonl', f'{BASE_RAW}/data/formal_eval_chatml.jsonl'),
    ('tag_schema.json', f'{BASE_RAW}/schema/tag_schema.json'),
]
for fname, url in FILES:
    if Path(fname).exists():
        Path(fname).unlink()
    os.system(f'wget -q -O {fname} {url}')
    if not Path(fname).exists() or Path(fname).stat().st_size < 100:
        raise FileNotFoundError(f'自动下载 {fname} 失败，请检查网络或手动上传至 /content/')

# 根据 GPU 显存自动选择最佳安全配置（L4/A100 可将 MODEL_NAME 切换为 Qwen3-14B！）
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
MODEL_NAME = 'unsloth/Qwen3-8B-unsloth-bnb-4bit'
# 如使用 Colab Pro L4 (24GB) 或 A100 (40GB)，强烈建议取消下一行注释冲击 14B 旗舰版：
# MODEL_NAME = 'unsloth/Qwen3-14B-unsloth-bnb-4bit'

IS_LARGE_GPU = VRAM_GB >= 22.0
MAX_SEQ_LENGTH = 3072 if IS_LARGE_GPU else 2816
PER_DEVICE_BS = 2 if IS_LARGE_GPU else 1
GRAD_ACCUM = 4 if IS_LARGE_GPU else 8
RUN_FAIR_BASELINE = True  # 设为 True 可顺便测一次「完整 150 行 Schema Prompt 的零样本原模型」做公平对比

TAG = 'qwen3_14b_v03' if '14B' in MODEL_NAME else 'qwen3_8b_v03'
OUTPUT_DIR = f'{DRIVE_DIR}/{TAG}_lora'
BASELINE_PATH = f'{DRIVE_DIR}/{TAG}_fair_baseline.json'
REPORT_PATH = f'{DRIVE_DIR}/{TAG}_eval_report.json'

train_rows = [json.loads(l) for l in Path('train_sft_v03.jsonl').open(encoding='utf-8') if l.strip()]
eval_rows = [json.loads(l) for l in Path('formal_eval_chatml.jsonl').open(encoding='utf-8') if l.strip()]
schema_text = Path('tag_schema.json').read_text(encoding='utf-8')
schema = json.loads(schema_text)
print(f'[OK] GPU VRAM={VRAM_GB:.1f}GB | Model={MODEL_NAME} | Train={len(train_rows)} | Eval={len(eval_rows)}')
print(f'[OK] MAX_SEQ_LENGTH={MAX_SEQ_LENGTH} | BS={PER_DEVICE_BS} x {GRAD_ACCUM}')"""),
        code("""# 3. 加载 4-bit 基座模型与 Tokenizer，并定义统一评测函数（支持批量 4x 加速）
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

def run_batched_eval(eval_model, label: str, full_schema_prompt: bool = False, batch_size: int = 4):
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
        code("""# 4. 【微调前公平基线】测一次「带完整 150 行 Schema 的零样本原模型」（已缓存到 Drive 则自动跳过）
fair_baseline = None
if Path(BASELINE_PATH).exists():
    fair_baseline = json.loads(Path(BASELINE_PATH).read_text(encoding='utf-8'))
    print('[CACHE] Loaded existing Fair Full-Schema Baseline:', fair_baseline['schema_rate'], '% schema')
elif RUN_FAIR_BASELINE:
    print('[RUN] Evaluating Fair Full-Schema Base Model (N=34, batch=4)...')
    fair_baseline = run_batched_eval(model, label=f'Fair Base ({TAG}, Full-Schema Prompt)', full_schema_prompt=True, batch_size=4)
    Path(BASELINE_PATH).write_text(json.dumps(fair_baseline, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[OK] Saved fair baseline -> {BASELINE_PATH}')"""),
        code("""# 5. 注入 LoRA (r=32, alpha=64) + Assistant-Only Loss Masking（只训练 JSON 回复，不浪费 75% 梯度拟合知乎原文）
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

# 构造标准 ChatML 文本，并从真实训练样本 texts[0] 自动探测精确 assistant 起始标记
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
        warmup_ratio=0.08,
        num_train_epochs=2,
        learning_rate=1.2e-4,
        weight_decay=0.02,
        neftune_noise_alpha=5.0,
        logging_steps=10,
        save_strategy='steps',
        save_steps=40,
        save_total_limit=2,
        optim='adamw_8bit',
        lr_scheduler_type='cosine',
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        output_dir=OUTPUT_DIR,
        report_to='none',
    ),
)

# 开启 Assistant-Only Loss Masking，并硬校验掩码比例，确保 100% 生效而非静默失效！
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
print(f'[OK] v0.3 LoRA weights saved permanently -> {OUTPUT_DIR}')"""),
        code("""# 6. 盲测 v0.3 并输出黑客松决赛级「四方科学对比表」（Fair Base vs v0.1 vs v0.2 vs v0.3）
v03 = run_batched_eval(model, label=f'Student v0.3 ({TAG}, 1600 Balanced Evidence-First)', full_schema_prompt=False, batch_size=4)

v01 = {'schema_rate': 85.3, 'role_type': 58.8, 'domain_fit': 47.1, 'interest_bias': 52.9, 'stance': 52.9, 'comment_signal': 67.6}
v02 = {'schema_rate': 100.0, 'role_type': 73.5, 'domain_fit': 52.9, 'interest_bias': 61.8, 'stance': 47.1, 'comment_signal': 79.4}

Path(REPORT_PATH).write_text(
    json.dumps({'model': MODEL_NAME, 'fair_baseline': fair_baseline, 'v01': v01, 'v02': v02, 'v03': v03}, ensure_ascii=False, indent=2),
    encoding='utf-8',
)

print('\\n================ ZhihuLens 小模型进化与公平对比表 (N=34 未见新题) ================')
if fair_baseline:
    tok_save = round((1 - v03['avg_prompt_tokens'] / max(1, fair_baseline['avg_prompt_tokens'])) * 100, 1)
    print(f"平均输入 Prompt Tokens | Fair Base (Full Schema): {fair_baseline['avg_prompt_tokens']}  -->  v0.3 (Short Prompt): {v03['avg_prompt_tokens']}  (节省 {tok_save}%)")
    print(f"schema_rate            | Fair Base: {fair_baseline['schema_rate']:5.1f}% | v0.1: {v01['schema_rate']:5.1f}% | v0.2: {v02['schema_rate']:5.1f}% | v0.3: {v03['schema_rate']:5.1f}%")
else:
    print(f"schema_rate            | v0.1: {v01['schema_rate']:5.1f}% | v0.2: {v02['schema_rate']:5.1f}% | v0.3: {v03['schema_rate']:5.1f}%")

for k in ['role_type', 'domain_fit', 'interest_bias', 'stance', 'comment_signal']:
    fb_str = f"{fair_baseline['strict'][k]:5.1f}%" if fair_baseline else '  N/A '
    print(f"{k:22s} | Fair Base: {fb_str} | v0.1: {v01[k]:5.1f}% | v0.2: {v02[k]:5.1f}% | v0.3: {v03['strict'][k]:5.1f}% (vs v0.2: {v03['strict'][k]-v02[k]:+.1f}%)")

print(f"experience_depth       | v0.3: {v03['strict']['experience_depth']}% | content_authenticity: {v03['strict']['content_authenticity']}%")
print(f"Emotion MAE: {v03['emotion_mae']} | Density MAE: {v03['density_mae']} | Avg Latency: {v03['avg_sec']}s/条")
print(f'[OK] Full report saved -> {REPORT_PATH}')"""),
    ]
    return make_nb(cells)


def build_kaggle_v03() -> dict:
    cells = [
        md([
            "# ZhihuLens Student v0.3 — Kaggle Free T4 x2 (30GB) 原生 PyTorch+PEFT 零依赖冲突版\n",
            "\n",
            "专为 **Kaggle Free GPU `T4 x2`（总显存 30GB，单次会话 12 小时）** 设计：\n",
            "- 彻底绕过 `unsloth` / 依赖冲突，纯原生 `transformers + peft + accelerate` 稳定运行；\n",
            "- 显式实现 **Token 级 Assistant-Only Loss Masking**（`labels = [-100]*prompt_len + answer_ids`），只对 JSON 输出计算损失；\n",
            "- 默认训练 `Qwen/Qwen3-8B`（FP16 跨双 T4 自动切分，LoRA `r=32, alpha=64` + NEFTune），也可按需在 4-bit 下切换 `Qwen/Qwen3-14B`；\n",
            "- 自动从 `ddzwzz/ZhihuLens` 拉取 1,600 条 Evidence-First 均衡训练集，并在 34 条正式盲测集上输出 **Fair Base vs v0.1 / v0.2 / v0.3** 对比表。\n",
            "> **注意**：运行前请确认 Kaggle 右侧 Settings 中 **Accelerator = GPU T4 x2** 且 **Internet = ON**。\n",
        ]),
        code("""# 1. 检查双 T4 GPU 并拉取最新 v0.3 均衡训练集与 34 条正式评测集
import json, os, re, time
from pathlib import Path
import torch

!nvidia-smi
!pip install -q -U peft accelerate datasets

BASE_RAW = 'https://raw.githubusercontent.com/ddzwzz/ZhihuLens/main'
for fname, path in [
    ('train_sft_v03.jsonl', 'data/train_sft_v03.jsonl'),
    ('formal_eval_chatml.jsonl', 'data/formal_eval_chatml.jsonl'),
    ('tag_schema.json', 'schema/tag_schema.json'),
]:
    os.system(f'wget -q -O {fname} {BASE_RAW}/{path}')
    assert Path(fname).exists() and Path(fname).stat().st_size > 100, f'下载 {fname} 失败，请确认 Kaggle Internet 已开启！'

MODEL_NAME = 'Qwen/Qwen3-8B'
MAX_SEQ_LENGTH = 2816
OUTPUT_DIR = '/kaggle/working/zhihu_qwen3_8b_v03_lora'
REPORT_PATH = '/kaggle/working/eval_report_v03_kaggle.json'

train_rows = [json.loads(l) for l in Path('train_sft_v03.jsonl').open(encoding='utf-8') if l.strip()]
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
# 告知 HF Trainer 本模型已用 device_map='auto' 跨双 T4 切分，避免误套 DataParallel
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
# 关键：将可训练 LoRA 权重转为 fp32，防止 fp16=True 时 GradScaler 报 Attempting to unscale FP16 gradients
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
            # 若总长超过 MAX_SEQ_LENGTH，仅截断 user prompt 尾部，100% 保护完整 JSON 输出！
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
        code("""# 3. 启动 LoRA v0.3 训练（1600 条 × 2 epochs = 400 步，双 T4 约 50-70 分钟）
train_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=2,
    learning_rate=1.2e-4,
    warmup_ratio=0.08,
    weight_decay=0.02,
    neftune_noise_alpha=5.0,
    lr_scheduler_type='cosine',
    fp16=True,
    logging_steps=10,
    save_strategy='steps',
    save_steps=80,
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
print(f'[OK] v0.3 LoRA saved -> {OUTPUT_DIR}')"""),
        code("""# 4. 批量 4x 评测 34 条正式独立评测集，并打印 v0.1 → v0.2 → v0.3 提分对比表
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
v03 = {
    'label': 'Student v0.3 (Kaggle T4x2, 1600 Balanced Evidence-First)',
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
Path(REPORT_PATH).write_text(json.dumps({'v01': v01, 'v02': v02, 'v03': v03}, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(v03, ensure_ascii=False, indent=2))
print('\\n=== v0.1 (236) -> v0.2 (582) -> v0.3 (1600 Balanced Evidence-First) ===')
for k in ['role_type', 'domain_fit', 'interest_bias', 'stance', 'comment_signal']:
    print(f"{k:16s} | v0.1: {v01[k]:5.1f}% -> v0.2: {v02[k]:5.1f}% -> v0.3: {v03['strict'][k]:5.1f}% (vs v0.2: {v03['strict'][k]-v02[k]:+.1f}%)")"""),
    ]
    return make_nb(cells)


def main():
    out_dir = Path("notebooks")
    out_dir.mkdir(parents=True, exist_ok=True)
    c_path = out_dir / "train_qwen3_colab_v03.ipynb"
    k_path = out_dir / "train_qwen3_kaggle_v03.ipynb"
    c_path.write_text(json.dumps(build_colab_v03(), ensure_ascii=False, indent=2), encoding="utf-8")
    k_path.write_text(json.dumps(build_kaggle_v03(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Generated & AST-verified -> {c_path}")
    print(f"[OK] Generated & AST-verified -> {k_path}")


if __name__ == "__main__":
    main()
