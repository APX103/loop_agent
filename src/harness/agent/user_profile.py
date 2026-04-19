"""User profile loader — reads USER.md user preferences file."""

from __future__ import annotations

from pathlib import Path


def load_user_profile(memory_dir: str) -> str:
    """Load user profile from USER.md in *memory_dir*."""
    path = Path(memory_dir).expanduser() / "USER.md"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def save_user_profile(memory_dir: str, content: str) -> None:
    """Save USER.md to *memory_dir*, creating the directory if needed."""
    path = Path(memory_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    path.joinpath("USER.md").write_text(content, encoding="utf-8")


def save_identity(memory_dir: str, content: str) -> None:
    """Save IDENTITY.md to *memory_dir*."""
    path = Path(memory_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    path.joinpath("IDENTITY.md").write_text(content, encoding="utf-8")


def save_soul(memory_dir: str, content: str) -> None:
    """Save SOUL.md to *memory_dir*."""
    path = Path(memory_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    path.joinpath("SOUL.md").write_text(content, encoding="utf-8")
