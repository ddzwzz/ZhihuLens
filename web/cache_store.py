#!/usr/bin/env python3
"""
ZhihuLens 持久化社区透视缓存存储层（零第三方依赖，纯 Python 标准库）：
- 云端优先：当配置 CLOUDBASE_APIKEY 时，直连 CloudBase 内置 PostgreSQL PostgREST
  (`https://{env_id}.api.tcloudbasegateway.com/v1/rdb/rest/zhihulens_topics`)，
  容器缩容到 0 或冷启动重启后结果永久保留；
- 本机兜底：未配置 CLOUDBASE_APIKEY 时，自动原子化持久化到本地 `data/live_topics_cache.json`。
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_CACHE_PATH = ROOT_DIR / "data" / "live_topics_cache.json"
DEFAULT_CLOUDBASE_ENV_ID = "united-bat-d1gadtwhtefa3a627"
TABLE_NAME = "zhihulens_topics"

_LOCK = threading.RLock()
_SUMMARY_CACHE: dict[str, Any] = {"ts": 0.0, "items": []}
_SUMMARY_TTL_SEC = 15.0

_SUMMARY_FIELDS = (
    "cache_key,domain_name,title,qid,question_url,item_count,is_complete,"
    "next_offset,total_hint,label_source,pro_pct,mid_pct,con_pct,view_count,updated_at"
)


def _pg_config() -> tuple[str, str]:
    api_key = os.environ.get("CLOUDBASE_APIKEY", "").strip()
    env_id = (
        os.environ.get("CLOUDBASE_ENV_ID", "").strip()
        or os.environ.get("TCB_ENV_ID", "").strip()
        or DEFAULT_CLOUDBASE_ENV_ID
    )
    return env_id, api_key


def backend_name() -> str:
    _, api_key = _pg_config()
    return "cloudbase_pg" if api_key else "local_json"


def normalize_cache_key(url_or_query: str) -> tuple[str, str]:
    raw = (url_or_query or "").strip()
    m = re.search(r"zhihu\.com/question/(\d+)", raw)
    qid = m.group(1) if m else (raw if re.fullmatch(r"\d{6,15}", raw) else "")
    if qid:
        return f"q:{qid}", qid
    norm = re.sub(r"\s+", " ", raw).strip().lower()
    return f"kw:{norm[:120]}", ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _human_time_ago(iso_str: str) -> str:
    if not iso_str:
        return "刚刚"
    try:
        s = iso_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        diff = max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
        if diff < 60:
            return "刚刚"
        if diff < 3600:
            return f"{diff // 60} 分钟前"
        if diff < 86400:
            return f"{diff // 3600} 小时前"
        return f"{diff // 86400} 天前"
    except Exception:
        return "近期"


def _pg_request(
    method: str,
    query_str: str = "",
    payload: Any = None,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 12,
) -> Any:
    env_id, api_key = _pg_config()
    if not api_key:
        return None
    url = f"https://{env_id}.api.tcloudbasegateway.com/v1/rdb/rest/{TABLE_NAME}"
    if query_str:
        url = f"{url}?{query_str}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8").strip()
        if not raw:
            return None
        return json.loads(raw)


def _load_local_store() -> dict[str, dict]:
    if not LOCAL_CACHE_PATH.exists():
        return {}
    try:
        data = json.loads(LOCAL_CACHE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_local_store(store: dict[str, dict]) -> None:
    LOCAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # 最多保留最近 80 个话题，避免本机缓存文件无限膨胀
    if len(store) > 80:
        ordered = sorted(store.items(), key=lambda kv: str(kv[1].get("updated_at") or ""), reverse=True)[:80]
        store = dict(ordered)
    tmp = LOCAL_CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
    tmp.replace(LOCAL_CACHE_PATH)


def _format_summary_row(row: dict) -> dict:
    updated_at = str(row.get("updated_at") or "")
    return {
        "cache_key": str(row.get("cache_key") or ""),
        "domain": str(row.get("domain_name") or ""),
        "title": str(row.get("title") or ""),
        "qid": str(row.get("qid") or ""),
        "question_url": str(row.get("question_url") or ""),
        "count": int(row.get("item_count") or 0),
        "is_complete": bool(row.get("is_complete", True)),
        "next_offset": int(row.get("next_offset") or 0),
        "total_hint": int(row.get("total_hint") or 0),
        "label_source": str(row.get("label_source") or ""),
        "pro_pct": round(float(row.get("pro_pct") or 0.0), 1),
        "mid_pct": round(float(row.get("mid_pct") or 0.0), 1),
        "con_pct": round(float(row.get("con_pct") or 0.0), 1),
        "view_count": int(row.get("view_count") or 1),
        "updated_at": updated_at,
        "time_ago": _human_time_ago(updated_at),
    }


def list_summaries(limit: int = 30, min_items: int = 5, bypass_cache: bool = False) -> list[dict]:
    now = time.time()
    with _LOCK:
        if not bypass_cache and _SUMMARY_CACHE["items"] and (now - _SUMMARY_CACHE["ts"] < _SUMMARY_TTL_SEC):
            return [x for x in _SUMMARY_CACHE["items"] if x["count"] >= min_items][:limit]

    items: list[dict] = []
    if backend_name() == "cloudbase_pg":
        try:
            q = urllib.parse.urlencode({
                "select": _SUMMARY_FIELDS,
                "item_count": f"gte.{max(1, min_items)}",
                "order": "updated_at.desc",
                "limit": str(max(1, min(limit, 60))),
            })
            res = _pg_request("GET", q)
            if isinstance(res, list):
                items = [_format_summary_row(r) for r in res if isinstance(r, dict)]
        except Exception:
            items = []
    else:
        with _LOCK:
            store = _load_local_store()
            rows = [v for v in store.values() if isinstance(v, dict) and int(v.get("item_count") or 0) >= min_items]
            rows.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
            items = [_format_summary_row(r) for r in rows[:limit]]

    with _LOCK:
        _SUMMARY_CACHE["ts"] = time.time()
        _SUMMARY_CACHE["items"] = items
    return items[:limit]


def _normalize_full_record(row: dict) -> dict | None:
    if not isinstance(row, dict):
        return None
    rows_json = row.get("rows_json")
    if isinstance(rows_json, str):
        try:
            rows_json = json.loads(rows_json)
        except Exception:
            rows_json = []
    spec_json = row.get("stance_spec_json")
    if isinstance(spec_json, str):
        try:
            spec_json = json.loads(spec_json)
        except Exception:
            spec_json = {}
    if not isinstance(rows_json, list):
        rows_json = []
    if not isinstance(spec_json, dict):
        spec_json = {}
    return {
        **_format_summary_row(row),
        "stance_spec": spec_json,
        "rows": rows_json,
    }


def get_by_key(cache_key: str) -> dict | None:
    if not cache_key:
        return None
    if backend_name() == "cloudbase_pg":
        try:
            q = urllib.parse.urlencode({"cache_key": f"eq.{cache_key}", "select": "*", "limit": "1"})
            res = _pg_request("GET", q)
            if isinstance(res, list) and res:
                return _normalize_full_record(res[0])
        except Exception:
            return None
        return None
    with _LOCK:
        store = _load_local_store()
        rec = store.get(cache_key)
        return _normalize_full_record(rec) if rec else None


def get_by_domain(domain_name: str) -> dict | None:
    if not domain_name:
        return None
    if backend_name() == "cloudbase_pg":
        try:
            q = urllib.parse.urlencode({"domain_name": f"eq.{domain_name}", "select": "*", "limit": "1"})
            res = _pg_request("GET", q)
            if isinstance(res, list) and res:
                return _normalize_full_record(res[0])
        except Exception:
            return None
        return None
    with _LOCK:
        store = _load_local_store()
        for rec in store.values():
            if isinstance(rec, dict) and rec.get("domain_name") == domain_name:
                return _normalize_full_record(rec)
    return None


def upsert_topic(
    cache_key: str,
    domain_name: str,
    title: str,
    qid: str,
    question_url: str,
    rows: list[dict],
    stance_spec: dict[str, Any],
    label_source: str,
    is_complete: bool = True,
    next_offset: int = 0,
    total_hint: int = 0,
    pro_pct: float = 0.0,
    mid_pct: float = 0.0,
    con_pct: float = 0.0,
) -> bool:
    if not cache_key or not domain_name or not rows:
        return False
    now_iso = _now_iso()
    record = {
        "cache_key": cache_key,
        "domain_name": domain_name,
        "title": title,
        "qid": qid or "",
        "question_url": question_url or "",
        "item_count": len(rows),
        "is_complete": bool(is_complete),
        "next_offset": int(next_offset or 0),
        "total_hint": int(total_hint or 0),
        "label_source": label_source or "",
        "pro_pct": round(float(pro_pct), 1),
        "mid_pct": round(float(mid_pct), 1),
        "con_pct": round(float(con_pct), 1),
        "stance_spec_json": stance_spec or {},
        "rows_json": rows,
        "updated_at": now_iso,
    }

    ok = False
    if backend_name() == "cloudbase_pg":
        try:
            _pg_request(
                "POST",
                payload=record,
                extra_headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
                timeout=20,
            )
            ok = True
        except Exception:
            ok = False
    else:
        with _LOCK:
            store = _load_local_store()
            prev = store.get(cache_key) or {}
            record["view_count"] = int(prev.get("view_count") or 1)
            record["created_at"] = prev.get("created_at") or now_iso
            store[cache_key] = record
            _save_local_store(store)
            ok = True

    with _LOCK:
        _SUMMARY_CACHE["ts"] = 0.0
    return ok


def increment_view_async(cache_key: str) -> None:
    if not cache_key:
        return

    def _bump():
        try:
            if backend_name() == "cloudbase_pg":
                q = urllib.parse.urlencode({"cache_key": f"eq.{cache_key}", "select": "view_count", "limit": "1"})
                res = _pg_request("GET", q, timeout=6)
                cur = int(res[0].get("view_count") or 1) if (isinstance(res, list) and res) else 1
                q_patch = urllib.parse.urlencode({"cache_key": f"eq.{cache_key}"})
                _pg_request(
                    "PATCH",
                    q_patch,
                    payload={"view_count": cur + 1},
                    extra_headers={"Prefer": "return=minimal"},
                    timeout=6,
                )
            else:
                with _LOCK:
                    store = _load_local_store()
                    if cache_key in store:
                        store[cache_key]["view_count"] = int(store[cache_key].get("view_count") or 1) + 1
                        _save_local_store(store)
        except Exception:
            pass

    threading.Thread(target=_bump, daemon=True).start()
