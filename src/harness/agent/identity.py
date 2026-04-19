"""Identity loader — reads IDENTITY.md role definition file."""

from __future__ import annotations

from pathlib import Path


def load_identity(memory_dir: str) -> str:
    """Load identity content from IDENTITY.md in *memory_dir*."""
    path = Path(memory_dir).expanduser() / "IDENTITY.md"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()
