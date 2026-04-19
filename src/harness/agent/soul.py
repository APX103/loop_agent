"""Soul loader — reads SOUL.md personality file into the system prompt."""

from __future__ import annotations

from pathlib import Path

_SOUL_FILENAME = "SOUL.md"


def load_soul(memory_dir: str) -> str:
    """Load the soul content from SOUL.md in *memory_dir*.

    Returns the file contents as a string, or empty string if the file
    does not exist.  The caller decides where to inject it in the
    system prompt.
    """
    path = Path(memory_dir).expanduser() / _SOUL_FILENAME
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()
