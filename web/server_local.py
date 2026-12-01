#!/usr/bin/env python3
"""
零依赖本机一键启动脚本（适配 Python 3.10–3.15，无需安装 FastAPI/uvicorn）：
  python web/server_local.py
启动后浏览器访问 http://127.0.0.1:8000 即可体验完整 ZhihuLens Web Demo！
"""
import json
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj: dict, status: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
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
            )
            self._send_json(res)
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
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
