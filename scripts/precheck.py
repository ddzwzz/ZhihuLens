#!/usr/bin/env python3
"""
前置快速质检脚本（适配 Schema v1.2：支持 stance_target、未知键检测、短切片告警及分片同序校验）：
  python scripts/precheck.py data/labeled/w7_01.jsonl
"""
import json
import sys
from pathlib import Path

schema = json.loads(Path("schema/tag_schema.json").read_text(encoding="utf-8"))
P = schema["properties"]
errs = []
warns = []

p = Path(sys.argv[1])
lines = [l for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]
sids = []

for i, l in enumerate(lines, 1):
    try:
        r = json.loads(l)
    except Exception as e:
        errs.append((i, "JSON", str(e)))
        continue
    t = r.get("tags", {})
    sid = r.get("sample_id")
    sids.append(sid)
    if not sid:
        errs.append((i, "missing", "sample_id"))
    for blk in schema["required"]:
        if blk not in t:
            errs.append((i, "missing", blk))
            continue
        for k in P[blk]["required"]:
            if k not in t[blk]:
                errs.append((i, "missing", f"{blk}.{k}"))
    for blk, spec in P.items():
        if blk not in t or not isinstance(t[blk], dict):
            continue
        for k, v in t[blk].items():
            if k not in spec["properties"]:
                errs.append((i, f"unknown.{blk}.{k}", str(v)[:40]))
                continue
            ks = spec["properties"][k]
            if "enum" in ks and v not in ks["enum"]:
                errs.append((i, f"{blk}.{k}", v))
            if ks.get("type") == "integer" and (not isinstance(v, int) or not (ks["minimum"] <= v <= ks["maximum"])):
                errs.append((i, k, v))
    ac = t.get("content_analysis", {}).get("atomic_claims", [])
    if not (1 <= len(ac) <= 5):
        errs.append((i, "claims", len(ac)))
    for c in ac:
        if set(c) != {"aspect", "claim", "polarity"} or c["polarity"] not in ["正面", "中性/条件", "负面"]:
            errs.append((i, "claim", c))
    for ev in t.get("content_analysis", {}).get("evidence_type", []):
        if ev not in P["content_analysis"]["properties"]["evidence_type"]["items"]["enum"]:
            errs.append((i, "evidence", ev))
    for f in t.get("author_profile", {}).get("topic_facets", []):
        if not isinstance(f, dict) or set(f) != {"axis", "value"} or not isinstance(f.get("value"), str):
            errs.append((i, "facet", f))
        elif len(f["value"]) > 12:
            warns.append((i, "long_facet_value", f["value"]))
    if p.name.startswith(("w7_", "w8_", "prog35_")):
        st_tgt = t.get("content_analysis", {}).get("stance_target", "")
        if not isinstance(st_tgt, str) or not st_tgt.strip():
            errs.append((i, "missing_v1.2", "content_analysis.stance_target"))

# 若存在同名输入分片，校验行数与 sample_id 严格同序
chunk_path = Path("data/chunks") / p.name
if chunk_path.exists():
    chunk_sids = [json.loads(l)["sample_id"] for l in chunk_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if sids != chunk_sids:
        errs.append((0, "align", f"labeled={len(sids)} vs chunk={len(chunk_sids)} (id/order mismatch)"))

print(f"{p.name}: {len(lines)} lines, errors={len(errs)}, long_facet_warns={len(warns)}")
for e in errs[:12]:
    print("  [ERR]", e)
for w in warns[:5]:
    print("  [WARN]", w)
if errs:
    sys.exit(1)
