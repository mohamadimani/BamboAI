"""Interactive command-line interface for BamboAI."""

from pathlib import Path

from .memory import LocalMemory


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMORY_PATH = PROJECT_ROOT / "data" / "memory.jsonl"


HELP_TEXT = """فرمان‌های BamboAI:
/help     نمایش راهنما
/status   وضعیت پروژه
/history  نمایش پیام‌های ذخیره‌شده
/clear    پاک کردن حافظه محلی
/exit     خروج
"""


def _show_history(memory: LocalMemory) -> None:
    records = memory.recent(limit=10)
    if not records:
        print("هنوز پیامی در حافظه ذخیره نشده است.")
        return

    print("\nآخرین پیام‌ها:")
    for item in records:
        role = item.get("role", "unknown")
        content = item.get("content", "")
        print(f"[{role}] {content}")


def main() -> None:
    """Start the BamboAI interactive shell."""
    memory = LocalMemory(MEMORY_PATH)

    print("=" * 42)
    print("BamboAI | Local-first AI project")
    print("=" * 42)
    print("زیرساخت محلی آماده است؛ مدل زبانی هنوز ساخته نشده.")
    print("برای راهنما /help را وارد کن.")

    while True:
        try:
            user_input = input("\nشما> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBamboAI بسته شد.")
            break

        if not user_input:
            continue

        command = user_input.lower()

        if command in {"/exit", "/quit"}:
            print("خروج از BamboAI.")
            break
        if command == "/help":
            print(HELP_TEXT)
            continue
        if command == "/status":
            count = len(memory.recent(limit=1_000_000))
            print("حالت اجرا: کاملاً محلی")
            print("مدل زبانی: هنوز آموزش داده نشده")
            print(f"پیام‌های ذخیره‌شده: {count}")
            print(f"فایل حافظه: {MEMORY_PATH}")
            continue
        if command == "/history":
            _show_history(memory)
            continue
        if command == "/clear":
            confirmation = input("حافظه محلی پاک شود؟ (y/N): ").strip().lower()
            if confirmation == "y":
                memory.clear()
                print("حافظه محلی پاک شد.")
            else:
                print("لغو شد.")
            continue

        memory.add("user", user_input)
        print("پیام در حافظه محلی ذخیره شد.")
        print("موتور پاسخ‌گوی هوشمند در مرحله بعد ساخته می‌شود.")


if __name__ == "__main__":
    main()
