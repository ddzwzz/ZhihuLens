#!/usr/bin/env python3
"""
零依赖本机一键启动脚本（适配 Python 3.10–3.15，无需安装 FastAPI/uvicorn）：
  python web/server_local.py
启动后浏览器访问 http://127.0.0.1:8000 即可体验完整 ZhihuLens Web Demo！
"""
import json
import sys
import urllib.parse
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
SID_COOKIE = "zhihulens_sid"


class Handler(BaseHTTPRequestHandler):
    def _get_sid(self) -> str:
        raw_cookie = self.headers.get("Cookie", "")
        if not raw_cookie:
            return ""
        c = SimpleCookie()
        try:
            c.load(raw_cookie)
        except Exception:
            return ""
        m = c.get(SID_COOKIE)
        return m.value if m else ""

    def _default_redirect_uri(self) -> str:
        host = self.headers.get("Host") or "127.0.0.1:8000"
        return f"http://{host}/api/oauth/callback"

    def _send_json(self, obj: dict, status: int = 200, set_sid: str | None = None, clear_sid: bool = False):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if set_sid:
            self.send_header("Set-Cookie", f"{SID_COOKIE}={set_sid}; Path=/; HttpOnly; SameSite=Lax")
        elif clear_sid:
            self.send_header("Set-Cookie", f"{SID_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax")
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str, set_sid: str | None = None):
        self.send_response(302)
        self.send_header("Location", location)
        if set_sid:
            self.send_header("Set-Cookie", f"{SID_COOKIE}={set_sid}; Path=/; HttpOnly; SameSite=Lax")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        sid = self._get_sid()

        if parsed.path in ("/", "/index.html"):
            html = STATIC_INDEX.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/meta":
            self._send_json(engine.get_meta())
            return

        if parsed.path == "/api/answer":
            qs = urllib.parse.parse_qs(parsed.query)
            self._send_json(engine.get_answer_detail(qs.get("id", [""])[0]))
            return

        if parsed.path == "/api/oauth/status":
            self._send_json(engine.oauth_get_status(sid))
            return

        if parsed.path == "/api/oauth/login":
            try:
                auth_url = engine.oauth_build_authorize_url(self._default_redirect_uri())
                self._redirect(auth_url)
            except Exception as e:
                self._send_json({"configured": False, "detail": str(e)}, 400)
            return

        if parsed.path == "/api/oauth/callback":
            qs = urllib.parse.parse_qs(parsed.query)
            code = (qs.get("authorization_code") or qs.get("code") or [""])[0]
            state = (qs.get("state") or [""])[0]
            try:
                new_sid, _ = engine.oauth_handle_callback(code, state, self._default_redirect_uri())
                self._redirect("/?oauth=ok", set_sid=new_sid)
            except Exception as e:
                err_q = urllib.parse.urlencode({"oauth_error": str(e)[:120]})
                self._redirect(f"/?{err_q}")
            return

        if parsed.path == "/api/shared_topics":
            qs = urllib.parse.parse_qs(parsed.query)
            limit = int((qs.get("limit") or ["30"])[0])
            self._send_json({
                "items": engine.list_shared_topics(limit=limit),
                "backend": engine.cache_store.backend_name(),
            })
            return

        if parsed.path == "/api/discover_questions":
            qs = urllib.parse.parse_qs(parsed.query)
            q_str = (qs.get("query") or [""])[0]
            cnt = int((qs.get("count") or ["8"])[0])
            try:
                self._send_json(engine.discover_zhihu_questions(query=q_str, count=cnt))
            except ValueError as e:
                self._send_json({"detail": str(e)}, 400)
            except Exception as e:
                self._send_json({"detail": str(e)}, 502)
            return

        if parsed.path.startswith("/api/live_job/"):
            job_id = parsed.path[len("/api/live_job/"):].strip("/")
            qs = urllib.parse.parse_qs(parsed.query)
            last_done = int((qs.get("last_done") or ["-1"])[0])
            hide_pe = (qs.get("hide_pure_emotion") or ["true"])[0].lower() == "true"
            res = engine.get_live_job_status(
                job_id=job_id,
                last_done=last_done,
                session_id=sid,
                hide_pure_emotion=hide_pe,
            )
            self._send_json(res)
            return

        if parsed.path == "/api/stream_live_url":
            qs = urllib.parse.parse_qs(parsed.query)
            url_q = (qs.get("url") or [""])[0]
            limit = int((qs.get("limit") or ["30"])[0])
            hide_pe = (qs.get("hide_pure_emotion") or ["true"])[0].lower() == "true"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                for ev in engine.stream_live_question(
                    url_or_query=url_q,
                    limit=limit,
                    session_id=sid,
                    hide_pure_emotion=hide_pe,
                ):
                    chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        if parsed.path == "/api/analyze":
            qs = urllib.parse.parse_qs(parsed.query)
            def qstr(k, d=""): return qs.get(k, [d])[0]
            def qbool(k): return qstr(k, "false").lower() == "true"
            def qint(k, d): return int(qstr(k, str(d)))
            res = engine.analyze_data(
                domain=qstr("domain", "消费决策"),
                query=qstr("query", ""),
                persona=qstr("persona", ""),
                hide_pure_emotion=qbool("hide_pure_emotion"),
                exclude_marketing=qbool("exclude_marketing"),
                exclude_ai_slop=qbool("exclude_ai_slop"),
                max_emotion=qint("max_emotion", 5),
                min_density=qint("min_density", 1),
                only_comment_signal=qbool("only_comment_signal"),
                session_id=sid,
            )
            self._send_json(res)
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        sid = self._get_sid()
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")

        if parsed.path == "/api/ask_persona":
            res = engine.ask_persona_query(
                question=payload.get("question", ""),
                domain=payload.get("domain", "全部"),
                persona_keywords=payload.get("persona_keywords", ""),
                exclude_marketing=bool(payload.get("exclude_marketing", False)),
                max_emotion=int(payload.get("max_emotion", 5)),
                hide_pure_emotion=bool(payload.get("hide_pure_emotion", True)),
            )
            self._send_json(res)
            return

        if parsed.path == "/api/match_conditions":
            res = engine.match_conditions(
                domain=payload.get("domain", "全部"),
                tags=payload.get("tags") or [],
                hide_pure_emotion=bool(payload.get("hide_pure_emotion", True)),
            )
            self._send_json(res)
            return

        if parsed.path == "/api/live_job":
            try:
                res = engine.start_live_job(
                    url_or_query=payload.get("url", ""),
                    limit=int(payload.get("limit", 500)),
                    force_refresh=bool(payload.get("force_refresh", False)),
                    continue_from_cache=bool(payload.get("continue_from_cache", False)),
                    hide_pure_emotion=bool(payload.get("hide_pure_emotion", True)),
                    session_id=sid,
                    known_title=str(payload.get("known_title", "")),
                )
                self._send_json(res)
            except ValueError as e:
                self._send_json({"detail": str(e)}, 400)
            except Exception as e:
                self._send_json({"detail": str(e)}, 502)
            return

        if parsed.path == "/api/analyze_live_url":
            try:
                res = engine.analyze_live_question(
                    url_or_query=payload.get("url", ""),
                    limit=int(payload.get("limit", 35)),
                )
                self._send_json(res)
            except ValueError as e:
                self._send_json({"detail": str(e)}, 400)
            except Exception as e:
                self._send_json({"detail": str(e)}, 502)
            return

        if parsed.path == "/api/oauth/demo":
            enable = bool(payload.get("enable", True))
            new_sid, status = engine.oauth_toggle_demo(sid, enable)
            self._send_json(status, set_sid=new_sid or None, clear_sid=not enable)
            return

        if parsed.path == "/api/oauth/logout":
            status = engine.oauth_logout(sid)
            self._send_json(status, clear_sid=True)
            return

        if parsed.path == "/api/live_search":
            try:
                res = engine.live_zhihu_search(payload.get("query", ""), int(payload.get("count", 5)))
                self._send_json(res)
            except Exception as e:
                self._send_json({"detail": str(e)}, 503)
            return

        self._send_json({"error": "Not found"}, 404)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[OK] ZhihuLens Web Demo running at http://127.0.0.1:{port} (Press Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
