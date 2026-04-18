"""Tests for independent verification system."""

from harness.evolution.verifier import VerificationResult, format_verification_prompt


def test_verification_result_pass() -> None:
    result = VerificationResult(
        passed=True,
        issues=[],
        security_concerns=[],
        logic_errors=[],
        suggestions=["Consider adding examples."],
    )
    assert result.passed is True
    assert result.issues == []
    assert result.security_concerns == []
    assert result.logic_errors == []
    assert result.suggestions == ["Consider adding examples."]


def test_verification_result_fail() -> None:
    result = VerificationResult(
        passed=False,
        issues=["The skill references a non-existent tool."],
        security_concerns=["Uses eval() on user input."],
        logic_errors=["Condition is always false."],
        suggestions=["Rewrite to avoid eval()."],
    )
    assert result.passed is False
    assert len(result.issues) == 1
    assert len(result.security_concerns) == 1
    assert len(result.logic_errors) == 1
    assert len(result.suggestions) == 1
    assert "eval()" in result.security_concerns[0]


def test_format_verification_prompt() -> None:
    prompt = format_verification_prompt(
        skill_name="deploy",
        skill_content="Run deploy script",
        context="Production environment",
    )
    assert "deploy" in prompt
    assert "Run deploy script" in prompt
    assert "Production environment" in prompt
    assert "FAIL-CLOSED" in prompt
    assert "JSON" in prompt
