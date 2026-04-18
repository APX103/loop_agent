"""Independent Verification — prompts a second LLM to review skill candidates."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VerificationResult:
    """Structured result of an independent skill verification review."""

    passed: bool
    issues: list[str] = field(default_factory=list)
    security_concerns: list[str] = field(default_factory=list)
    logic_errors: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


def format_verification_prompt(
    skill_name: str,
    skill_content: str,
    context: str = "",
) -> str:
    """Build the verification prompt that asks an independent LLM to review.

    The prompt is **fail-closed**: if the reviewer is unsure, the skill
    should be rejected.
    """
    context_section = ""
    if context:
        context_section = f"\nAdditional context:\n{context}\n"

    return (
        "You are an independent code reviewer evaluating a proposed reusable "
        "skill for an AI agent. Your job is to verify correctness, security, "
        "logic, and overall quality.\n\n"
        f"Skill name: {skill_name}\n\n"
        f"Skill content:\n```\n{skill_content}\n```"
        f"{context_section}\n"
        "Review criteria:\n"
        "1. **Correctness**: Does the skill accurately describe the task and "
        "provide correct instructions?\n"
        "2. **Security**: Are there any security risks (e.g., leaking secrets, "
        "running unsafe commands, accessing sensitive data)?\n"
        "3. **Logic errors**: Are there logical flaws or contradictions in "
        "the instructions?\n"
        "4. **Quality**: Is the skill clear, complete, and well-structured?\n\n"
        "IMPORTANT — FAIL-CLOSED: If you are uncertain about any of the above, "
        "you MUST flag it. A skill should only pass if you are confident it is "
        "correct, safe, and useful.\n\n"
        "Respond with a JSON object:\n"
        "```json\n"
        "{\n"
        '  "passed": true|false,\n'
        '  "issues": ["..."],\n'
        '  "security_concerns": ["..."],\n'
        '  "logic_errors": ["..."],\n'
        '  "suggestions": ["..."]\n'
        "}\n"
        "```"
    )
