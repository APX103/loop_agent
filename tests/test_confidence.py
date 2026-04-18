"""Tests for confidence scoring and three-tier gating."""

from harness.evolution.confidence import ConfidenceGating, ConfidenceSignals, GateDecision


def test_high_confidence() -> None:
    """All signals high, correction low -> AUTO_SAVE."""
    signals = ConfidenceSignals(
        task_success=1.0,
        error_recovery=1.0,
        user_correction=0.0,
        tool_success_rate=1.0,
    )
    result = ConfidenceGating().evaluate(signals)
    assert result == GateDecision.AUTO_SAVE


def test_low_confidence() -> None:
    """All signals low, correction high -> DISCARD."""
    signals = ConfidenceSignals(
        task_success=0.0,
        error_recovery=0.0,
        user_correction=1.0,
        tool_success_rate=0.0,
    )
    result = ConfidenceGating().evaluate(signals)
    assert result == GateDecision.DISCARD


def test_medium_confidence() -> None:
    """Mixed signals -> USER_CONFIRM."""
    signals = ConfidenceSignals(
        task_success=0.6,
        error_recovery=0.5,
        user_correction=0.5,
        tool_success_rate=0.5,
    )
    result = ConfidenceGating().evaluate(signals)
    assert result == GateDecision.USER_CONFIRM
