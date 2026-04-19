"""Verification runner — executes verification commands and parses results."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field


@dataclass
class VerifyResult:
    """Structured result from running a verification command."""

    passed: bool
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    summary_lines: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0

    def format_for_agent(self) -> str:
        """Render verification result for agent consumption."""
        status = "PASSED" if self.passed else "FAILED"
        lines = [f"## Verification Result: {status} (exit code {self.exit_code})"]
        if self.summary_lines:
            lines.append("Summary: " + "; ".join(self.summary_lines))
        output = (self.stdout + "\n" + self.stderr).strip()
        output_lines = output.split("\n")
        if len(output_lines) > 50:
            lines.append("Last 50 lines of output:")
            lines.extend(output_lines[-50:])
        else:
            lines.append("Output:")
            lines.append(output)
        return "\n".join(lines)


def _extract_test_summary(output: str) -> list[str]:
    """Extract common test runner summary patterns from output."""
    summaries: list[str] = []
    patterns = [
        r"\d+ passed(?:, \d+ (?:failed|skipped|xfailed|warnings?))*",
        r"(?:FAILED|PASSED|OK)\s*(?:\(.*\))?",
        r"(?:ERROR|FAIL):.*",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, output)
        summaries.extend(matches)
    return summaries


async def run_verification(
    command: str,
    working_dir: str,
    timeout: int = 120,
) -> VerifyResult:
    """Execute a verification command and return a structured result."""
    start = time.monotonic()
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=working_dir,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return VerifyResult(
            passed=False,
            exit_code=-1,
            stdout="",
            stderr=f"Command timed out after {timeout} seconds",
            duration_seconds=time.monotonic() - start,
        )

    elapsed = time.monotonic() - start
    stdout_text = stdout.decode("utf-8", errors="replace")
    stderr_text = stderr.decode("utf-8", errors="replace")
    combined = stdout_text + "\n" + stderr_text

    return VerifyResult(
        passed=(proc.returncode == 0),
        exit_code=proc.returncode or 0,
        stdout=stdout_text,
        stderr=stderr_text,
        summary_lines=_extract_test_summary(combined),
        duration_seconds=elapsed,
    )
