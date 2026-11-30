import json,sys
from pathlib import Path
schema=json.loads(Path("schema/tag_schema.json").read_text(encoding="utf-8"))
P=schema["properties"]; errs=[]
p=Path(sys.argv[1]); lines=[l for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]
for i,l in enumerate(lines,1):
    try: r=json.loads(l)
    except Exception as e:
        errs.append((i,"JSON",str(e))); continue
    t=r.get("tags",{}); sid=r.get("sample_id")
    for blk in schema["required"]:
        if blk not in t: errs.append((i,"missing",blk)); continue
        for k in P[blk]["required"]:
            if k not in t[blk]: errs.append((i,"missing",f"{blk}.{k}"))
    for blk,spec in P.items():
        for k,v in t.get(blk,{}).items():
            ks=spec["properties"][k]
            if "enum" in ks and v not in ks["enum"]: errs.append((i,f"{blk}.{k}",v))
            if ks.get("type")=="integer" and not (ks["minimum"]<=v<=ks["maximum"]): errs.append((i,k,v))
    ac=t.get("content_analysis",{}).get("atomic_claims",[])
    if not 1<=len(ac)<=5: errs.append((i,"claims",len(ac)))
    for c in ac:
        if set(c)!={"aspect","claim","polarity"} or c["polarity"] not in ["正面","中性/条件","负面"]: errs.append((i,"claim",c))
    for ev in t.get("content_analysis",{}).get("evidence_type",[]):
        if ev not in P["content_analysis"]["properties"]["evidence_type"]["items"]["enum"]: errs.append((i,"evidence",ev))
    for f in t.get("author_profile",{}).get("topic_facets",[]):
        if set(f)!={"axis","value"}: errs.append((i,"facet",f))
print(f"{p.name}: {len(lines)} lines, errors={len(errs)}")
for e in errs[:10]: print("  ",e)
