"""Shell tools for the Harness Agent: bash, glob, and grep."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from harness.tools.base import Tool, ToolContext, ToolResult


class BashTool:
    """Execute a shell command and return its output."""

    @property
    def name(self) -> str:
        return "bash"

    @property
    def description(self) -> str:
        return "Execute a shell command and return its stdout/stderr output."

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Maximum execution time in seconds.",
                    "default": 120,
                },
            },
            "required": ["command"],
        }

    @property
    def is_concurrency_safe(self) -> bool:
        return False

    @property
    def is_read_only(self) -> bool:
        return False

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        command = input_data.get("command", "")
        timeout = input_data.get("timeout", 120)

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=ctx.working_dir,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return ToolResult(
                content=f"Command timed out after {timeout} seconds",
                is_error=True,
            )

        stdout_text = stdout.decode("utf-8", errors="replace")
        stderr_text = stderr.decode("utf-8", errors="replace")

        if proc.returncode != 0:
            output = stdout_text
            if stderr_text:
                output = f"{output}\n{stderr_text}" if output else stderr_text
            return ToolResult(
                content=f"Command exited with code {proc.returncode}\n{output}",
                is_error=True,
            )

        # Merge stdout and stderr into output
        output = stdout_text
        if stderr_text:
            output = f"{output}\n{stderr_text}" if output else stderr_text
        return ToolResult(content=output)


class GlobTool:
    """Find files matching a glob pattern."""

    @property
    def name(self) -> str:
        return "glob"

    @property
    def description(self) -> str:
        return "Find files matching a glob pattern. Returns relative paths, one per line."

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern to match files (e.g., '**/*.py').",
                },
                "path": {
                    "type": "string",
                    "description": "Base directory to search in. Defaults to the working directory.",
                },
            },
            "required": ["pattern"],
        }

    @property
    def is_concurrency_safe(self) -> bool:
        return True

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        pattern = input_data.get("pattern", "")
        base_path = input_data.get("path", "") or ctx.working_dir

        try:
            base = Path(base_path)
            matches = sorted(base.glob(pattern))
        except (OSError, ValueError) as exc:
            return ToolResult(content=f"Glob error: {exc}", is_error=True)

        if not matches:
            return ToolResult(content="No matches found")

        # Return relative paths from the base directory
        relative_paths = []
        for m in matches:
            try:
                rel = m.relative_to(base)
                relative_paths.append(str(rel))
            except ValueError:
                # File is not relative to base, skip
                continue

        return ToolResult(content="\n".join(relative_paths))


class GrepTool:
    """Search for a regex pattern in files."""

    @property
    def name(self) -> str:
        return "grep"

    @property
    def description(self) -> str:
        return "Search for a regex pattern in files under a directory. Outputs: rel_path:line_num: line_content"

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression pattern to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Base directory to search in. Defaults to the working directory.",
                },
                "glob": {
                    "type": "string",
                    "description": "Optional glob pattern to filter files (e.g., '*.py').",
                },
                "context": {
                    "type": "integer",
                    "description": "Number of context lines to show around each match.",
                },
            },
            "required": ["pattern"],
        }

    @property
    def is_concurrency_safe(self) -> bool:
        return True

    @property
    def is_read_only(self) -> bool:
        return True

    async def execute(self, input_data: dict, ctx: ToolContext) -> ToolResult:
        pattern = input_data.get("pattern", "")
        base_path = input_data.get("path", "") or ctx.working_dir
        glob_filter = input_data.get("glob", "")
        context_lines = input_data.get("context", 0)

        # Compile the regex
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return ToolResult(content=f"Invalid regex: {exc}", is_error=True)

        try:
            base = Path(base_path)
        except OSError as exc:
            return ToolResult(content=f"Path error: {exc}", is_error=True)

        results: list[str] = []
        max_lines = 200

        try:
            all_files = base.rglob("*") if not glob_filter else base.rglob(glob_filter)
        except (OSError, ValueError) as exc:
            return ToolResult(content=f"Grep error: {exc}", is_error=True)

        for file_path in sorted(all_files):
            if not file_path.is_file():
                continue
            # Skip binary-like files
            try:
                rel = file_path.relative_to(base)
            except ValueError:
                continue

            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            lines = content.split("\n")
            matched_indices: list[int] = []

            for i, line in enumerate(lines):
                if regex.search(line):
                    matched_indices.append(i)

            if not matched_indices:
                continue

            # Determine which lines to include based on context
            include_indices: set[int] = set()
            for idx in matched_indices:
                start = max(0, idx - context_lines)
                end = min(len(lines), idx + context_lines + 1)
                include_indices.update(range(start, end))

            for i in sorted(include_indices):
                if len(results) >= max_lines:
                    break
                prefix = ">" if i in matched_indices else " "
                results.append(f"{rel}:{i + 1}:{prefix} {lines[i]}")

            if len(results) >= max_lines:
                results.append(f"... (output capped at {max_lines} lines)")
                break

        if not results:
            return ToolResult(content="No matches found")

        return ToolResult(content="\n".join(results))
