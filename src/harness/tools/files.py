"""File-system tools for the Harness Agent: read, write, and edit files."""

from __future__ import annotations

import os
from pathlib import Path

from harness.tools.base import Tool, ToolContext, ToolResult


class ReadFileTool:
    """Read the contents of a file, optionally with offset and limit."""

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return "Read the contents of a file. Supports optional offset (1-based line number) and limit (number of lines)."

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to read.",
                },
                "offset": {
                    "type": "integer",
                    "description": "1-based line number to start reading from.",
                    "default": 1,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of lines to read.",
                    "default": 2000,
                },
            },
            "required": ["path"],
        }

    @property
    def is_concurrency_safe(self) -> bool:
        return True

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        file_path = input_data.get("path", "")
        offset = input_data.get("offset", 1)
        limit = input_data.get("limit", 2000)

        try:
            # Resolve relative to working_dir
            resolved = Path(ctx.working_dir) / file_path
            content = resolved.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ToolResult(content=f"File not found: {file_path}", is_error=True)
        except IsADirectoryError:
            return ToolResult(content=f"Path is a directory: {file_path}", is_error=True)
        except OSError as exc:
            return ToolResult(content=f"Error reading file: {exc}", is_error=True)

        # Apply offset and limit
        lines = content.split("\n")
        # offset is 1-based
        start = max(0, offset - 1) if offset > 0 else 0
        if limit is not None:
            end = start + limit
        else:
            end = len(lines)
        selected = lines[start:end]
        return ToolResult(content="\n".join(selected))


class WriteFileTool:
    """Write content to a file, creating parent directories as needed."""

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return "Write content to a file. Creates parent directories if they do not exist. Overwrites existing files."

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to write.",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write to the file.",
                },
            },
            "required": ["path", "content"],
        }

    @property
    def is_concurrency_safe(self) -> bool:
        return False

    @property
    def is_read_only(self) -> bool:
        return False

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        file_path = input_data.get("path", "")
        content = input_data.get("content", "")

        try:
            resolved = Path(ctx.working_dir) / file_path
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content, encoding="utf-8")
        except OSError as exc:
            return ToolResult(content=f"Error writing file: {exc}", is_error=True)

        return ToolResult(content=f"Successfully wrote {len(content)} characters to {file_path}")


class EditFileTool:
    """Edit a file by replacing an exact string match."""

    @property
    def name(self) -> str:
        return "edit_file"

    @property
    def description(self) -> str:
        return "Edit a file by replacing an exact string. If replace_all is false, the old_string must be unique in the file."

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to edit.",
                },
                "old_string": {
                    "type": "string",
                    "description": "The exact string to find and replace.",
                },
                "new_string": {
                    "type": "string",
                    "description": "The string to replace old_string with.",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace all occurrences. If false, old_string must appear exactly once.",
                    "default": False,
                },
            },
            "required": ["path", "old_string", "new_string"],
        }

    @property
    def is_concurrency_safe(self) -> bool:
        return False

    @property
    def is_read_only(self) -> bool:
        return False

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        file_path = input_data.get("path", "")
        old_string = input_data.get("old_string", "")
        new_string = input_data.get("new_string", "")
        replace_all = input_data.get("replace_all", False)

        try:
            resolved = Path(ctx.working_dir) / file_path
            content = resolved.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ToolResult(content=f"File not found: {file_path}", is_error=True)
        except OSError as exc:
            return ToolResult(content=f"Error reading file: {exc}", is_error=True)

        if not replace_all:
            count = content.count(old_string)
            if count == 0:
                return ToolResult(
                    content=f"old_string not found in {file_path}",
                    is_error=True,
                )
            if count > 1:
                return ToolResult(
                    content=f"old_string appears {count} times in {file_path}. "
                    f"Use replace_all=true to replace all occurrences, or make old_string more specific.",
                    is_error=True,
                )

        new_content = content.replace(old_string, new_string) if replace_all else content.replace(old_string, new_string, 1)

        try:
            resolved.write_text(new_content, encoding="utf-8")
        except OSError as exc:
            return ToolResult(content=f"Error writing file: {exc}", is_error=True)

        return ToolResult(content=f"Successfully edited {file_path}")
