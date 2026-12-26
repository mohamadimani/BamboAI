"""Isolated localhost chat preview for raw BamboAI V2.1 pretraining output."""

from __future__ import annotations

import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from .chat_runtime import load_v2_pretraining_preview_backend
from .memory import LocalMemory
from .web import BamboAIHandler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREVIEW_MEMORY_PATH = (
    PROJECT_ROOT / "data" / "v2_1_pretraining_preview_memory.jsonl"
)
HOST = "127.0.0.1"
PORT = 8766


class V21PretrainingPreviewHandler(BamboAIHandler):
    """Reuse the chat UI while forcing the isolated raw V2.1 checkpoint."""

    memory = LocalMemory(PREVIEW_MEMORY_PATH)
    model = None
    tokenizer = None
    backend = None
    model_lock = Lock()
    inference_lock = Lock()

    @classmethod
    def _get_model(cls):
        with cls.model_lock:
            if cls.model is None or cls.tokenizer is None or cls.backend is None:
                cls.backend, cls.model, cls.tokenizer = (
                    load_v2_pretraining_preview_backend()
                )
            return cls.backend, cls.model, cls.tokenizer


def main() -> None:
    """Start the isolated V2.1 pretraining preview chat on localhost."""
    try:
        server = ThreadingHTTPServer(
            (HOST, PORT), V21PretrainingPreviewHandler
        )
    except OSError as exc:
        print(f"اجرای چت آزمایشی ممکن نشد: {exc}")
        print(f"مطمئن شو پورت {PORT} در حال استفاده نیست.")
        return

    url = f"http://{HOST}:{PORT}"
    print("BamboAI | پیش‌نمایش متنی V2.1")
    print(f"آدرس: {url}")
    print("مدل best.pt نسخه V2.1 هنگام اولین پیام بارگذاری می‌شود.")
    print("این صفحه فقط ادامه متن را آزمایش می‌کند؛ SFT هنوز انجام نشده است.")
    print("برای توقف سرور، Ctrl + C را بزن.")

    try:
        webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nپیش‌نمایش V2.1 متوقف شد.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
