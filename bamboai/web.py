"""Local-only web chat server for BamboAI."""

from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlparse

from .chat_runtime import generate_chat_reply, load_chat_backend
from .memory import LocalMemory


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_ROOT = PROJECT_ROOT / "web"
MEMORY_PATH = PROJECT_ROOT / "data" / "memory.jsonl"
HOST = "127.0.0.1"
PORT = 8765
MAX_BODY_SIZE = 32_768


class BamboAIHandler(BaseHTTPRequestHandler):
    """Serve the chat page and a local inference API."""

    memory = LocalMemory(MEMORY_PATH)
    model = None
    tokenizer = None
    backend = None
    model_lock = Lock()
    inference_lock = Lock()

    @classmethod
    def _get_model(cls):
        """Load model once per server process, on first chat request."""
        with cls.model_lock:
            if cls.model is None or cls.tokenizer is None or cls.backend is None:
                cls.backend, cls.model, cls.tokenizer = load_chat_backend()
            return cls.backend, cls.model, cls.tokenizer

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/json; charset=utf-8",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path == "/":
            index_file = WEB_ROOT / "index.html"
            try:
                content = index_file.read_bytes()
            except OSError:
                self._send_bytes(
                    500,
                    "فایل رابط چت پیدا نشد.".encode("utf-8"),
                    "text/plain; charset=utf-8",
                )
                return
            self._send_bytes(200, content, "text/html; charset=utf-8")
            return

        if path == "/api/history":
            try:
                records = self.memory.recent(limit=100)
            except (OSError, ValueError) as exc:
                self._send_json(500, {"error": f"خواندن حافظه ناموفق بود: {exc}"})
                return
            self._send_json(200, {"messages": records})
            return

        self._send_json(404, {"error": "مسیر پیدا نشد."})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/message":
            self._send_json(404, {"error": "مسیر پیدا نشد."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "درخواست نامعتبر است."})
            return

        if content_length <= 0 or content_length > MAX_BODY_SIZE:
            self._send_json(413, {"error": "اندازه پیام نامعتبر است."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "متن درخواست قابل خواندن نیست."})
            return

        content = payload.get("content") if isinstance(payload, dict) else None
        if not isinstance(content, str) or not content.strip():
            self._send_json(400, {"error": "پیام خالی است."})
            return

        content = content.strip()
        try:
            self.memory.add("user", content)
        except (OSError, ValueError) as exc:
            self._send_json(500, {"error": f"ذخیره پیام ناموفق بود: {exc}"})
            return

        try:
            backend, model, tokenizer = self._get_model()
            with self.inference_lock:
                reply = generate_chat_reply(
                    content,
                    backend,
                    model,
                    tokenizer,
                    max_new_tokens=160,
                    temperature=0.8,
                    top_k=8 if backend == "v1_continuation" else 40,
                )
            if not reply:
                reply = "مدل فعلاً ادامه‌ای تولید نکرد. لطفاً عبارت دیگری امتحان کن."
            self.memory.add("assistant", reply)
        except FileNotFoundError as exc:
            self._send_json(
                503,
                {
                    "error": str(exc),
                    "saved": True,
                },
            )
            return
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            self._send_json(
                500,
                {
                    "error": f"تولید پاسخ ناموفق بود: {exc}",
                    "saved": True,
                },
            )
            return

        self._send_json(
            200,
            {
                "saved": True,
                "reply": reply,
                "mode": backend,

            },
        )

    def log_message(self, format: str, *args: Any) -> None:
        """Keep routine request logs quiet."""


def main() -> None:
    """Start BamboAI on localhost only."""
    try:
        server = ThreadingHTTPServer((HOST, PORT), BamboAIHandler)
    except OSError as exc:
        print(f"اجرای سرور ممکن نشد: {exc}")
        print(f"مطمئن شو پورت {PORT} در حال استفاده نیست.")
        return

    url = f"http://{HOST}:{PORT}"
    print("BamboAI Chat آماده است.")
    print(f"آدرس: {url}")
    print("مدل Transformer محلی هنگام اولین پیام بارگذاری می‌شود.")
    print("برای توقف سرور، Ctrl + C را بزن.")

    try:
        webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nسرور BamboAI متوقف شد.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
