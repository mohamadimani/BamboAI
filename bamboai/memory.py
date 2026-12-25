"""Simple append-only local conversation memory."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class LocalMemory:
    """Store conversation records in a local JSON Lines file."""

    VALID_ROLES = {"user", "assistant", "system"}

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def add(self, role: str, content: str) -> None:
        """Append one message to local memory."""
        cleaned = content.strip()
        if role not in self.VALID_ROLES:
            raise ValueError(f"Unsupported role: {role}")
        if not cleaned:
            raise ValueError("Message content cannot be empty.")

        record = {
            "role": role,
            "content": cleaned,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent records, oldest first."""
        if limit < 1 or not self.path.exists():
            return []

        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid memory record on line {line_number}."
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Invalid memory record on line {line_number}.")
                records.append(record)

        return records[-limit:]

    def clear(self) -> None:
        """Delete all stored conversation records."""
        if self.path.exists():
            self.path.write_text("", encoding="utf-8")
