"""Skill Memory (Layer 2) — skill files with metadata and progressive loading."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class SkillStatus(str, Enum):
    PROVISIONAL = "provisional"
    VERIFIED = "verified"
    DEGRADED = "degraded"
    ARCHIVED = "archived"


class SkillMemory:
    """Manages skill files (markdown content + JSON metadata)."""

    def __init__(self, skills_dir: str) -> None:
        self._skills_dir = Path(skills_dir)
        self._skills_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def create(
        self,
        name: str,
        description: str,
        content: str,
    ) -> None:
        """Create a new skill with *PROVISIONAL* status."""
        md_path = self._skills_dir / f"{name}.md"
        meta_path = self._skills_dir / f"{name}.meta.json"

        md_path.write_text(content, encoding="utf-8")

        meta: dict[str, Any] = {
            "name": name,
            "description": description,
            "status": SkillStatus.PROVISIONAL.value,
            "use_count": 0,
            "success_count": 0,
            "failure_count": 0,
            "consecutive_failures": 0,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    async def load(self, name: str) -> dict[str, Any] | None:
        """Load both the .md content and .meta.json for a skill.

        Returns a combined dict with keys: ``name``, ``description``,
        ``status`` (as :class:`SkillStatus`), ``content``, and all other
        metadata fields.  Returns ``None`` if the skill does not exist.
        """
        md_path = self._skills_dir / f"{name}.md"
        meta_path = self._skills_dir / f"{name}.meta.json"

        if not md_path.exists() or not meta_path.exists():
            return None

        content = md_path.read_text(encoding="utf-8")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        # Convert status string back to enum.
        meta["status"] = SkillStatus(meta["status"])
        meta["content"] = content
        return meta

    async def get_index(self) -> dict[str, str]:
        """Return ``{name: description}`` for all non-archived skills.

        This is the *progressive loading index* — it contains only enough
        information for the agent to decide whether to load full content.
        """
        index: dict[str, str] = {}
        for meta_path in sorted(self._skills_dir.glob("*.meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("status") != SkillStatus.ARCHIVED.value:
                name = meta["name"]
                index[name] = meta["description"]
        return index

    async def patch(
        self,
        name: str,
        new_description: str | None = None,
        new_content: str | None = None,
    ) -> None:
        """Partially update a skill's description and/or content."""
        meta_path = self._skills_dir / f"{name}.meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Skill '{name}' not found")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if new_description is not None:
            meta["description"] = new_description
        if new_content is not None:
            md_path = self._skills_dir / f"{name}.md"
            md_path.write_text(new_content, encoding="utf-8")

        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    async def set_status(self, name: str, status: SkillStatus) -> None:
        """Update the lifecycle status of a skill."""
        meta_path = self._skills_dir / f"{name}.meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Skill '{name}' not found")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["status"] = status.value
        meta["last_used_at"] = datetime.now(timezone.utc).isoformat()
        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    async def list_skills(self) -> list[str]:
        """Return a list of all skill names."""
        names: list[str] = []
        for meta_path in sorted(self._skills_dir.glob("*.meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            names.append(meta["name"])
        return names

    async def record_use(self, name: str, success: bool) -> None:
        """Record a usage event — increment use_count and track success/failure."""
        meta_path = self._skills_dir / f"{name}.meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Skill '{name}' not found")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["use_count"] = meta.get("use_count", 0) + 1

        if success:
            meta["success_count"] = meta.get("success_count", 0) + 1
            meta["consecutive_failures"] = 0
        else:
            meta["failure_count"] = meta.get("failure_count", 0) + 1
            meta["consecutive_failures"] = meta.get("consecutive_failures", 0) + 1

        meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
