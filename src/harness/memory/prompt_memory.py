"""Prompt Memory (Layer 1) — lightweight append-only memory persisted to MEMORY.md."""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path


class MemoryType(str, Enum):
    USER = "user"
    FEEDBACK = "feedback"
    PROJECT = "project"
    REFERENCE = "reference"


_MAX_LINES = 200


class PromptMemory:
    """Append-only prompt memory stored in a single markdown file."""

    def __init__(self, memory_dir: str) -> None:
        self._memory_dir = Path(memory_dir)
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._file_path = self._memory_dir / "MEMORY.md"

    @property
    def file_path(self) -> Path:
        return self._file_path

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def save(self, memory_type: str, content: str) -> None:
        """Append ``- [type] content`` to the memory file.

        Keeps only the most recent **200 lines** to stay within context limits.
        """
        # Ensure we use the string value (handles Enum subclasses).
        type_str = getattr(memory_type, "value", memory_type)
        line = f"- [{type_str}] {content}\n"

        if self._file_path.exists():
            existing = self._file_path.read_text(encoding="utf-8")
            lines = existing.splitlines(keepends=True)
            lines.append(line)
            # Keep only the last _MAX_LINES lines (including their newlines).
            if len(lines) > _MAX_LINES:
                lines = lines[-_MAX_LINES:]
            self._file_path.write_text("".join(lines), encoding="utf-8")
        else:
            self._file_path.write_text(line, encoding="utf-8")

    async def replace(self, memory_type: str, old_content: str, new_content: str) -> None:
        """Replace a specific memory entry matching *old_content*."""
        type_str = getattr(memory_type, "value", memory_type)
        if not self._file_path.exists():
            return

        existing = self._file_path.read_text(encoding="utf-8")
        old_line = f"- [{type_str}] {old_content}\n"
        new_line = f"- [{type_str}] {new_content}\n"

        if old_line in existing:
            existing = existing.replace(old_line, new_line, 1)
            self._file_path.write_text(existing, encoding="utf-8")

    async def remove(self, memory_type: str, content: str) -> None:
        """Remove a specific memory entry matching *content*."""
        type_str = getattr(memory_type, "value", memory_type)
        if not self._file_path.exists():
            return

        existing = self._file_path.read_text(encoding="utf-8")
        target_line = f"- [{type_str}] {content}\n"

        if target_line in existing:
            existing = existing.replace(target_line, "", 1)
            self._file_path.write_text(existing, encoding="utf-8")

    async def load_all(self) -> str:
        """Return the full file contents, or ``""`` if the file does not exist."""
        if not self._file_path.exists():
            return ""
        return self._file_path.read_text(encoding="utf-8")

    async def clear(self) -> None:
        """Delete the memory file entirely."""
        if self._file_path.exists():
            self._file_path.unlink()
