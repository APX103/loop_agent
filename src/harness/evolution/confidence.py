"""Confidence Scoring and Three-Tier Gating for skill self-evolution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GateDecision(str, Enum):
    """Three-tier gating decision for skill candidates."""

    AUTO_SAVE = "auto_save"
    USER_CONFIRM = "user_confirm"
    DISCARD = "discard"


@dataclass(frozen=True)
class ConfidenceSignals:
    """Input signals for confidence evaluation, all normalised to 0-1."""

    task_success: float
    error_recovery: float
    user_correction: float
    tool_success_rate: float


class ConfidenceGating:
    """Weighted confidence evaluator that maps signals to a gate decision.

    Weighted score thresholds:
      >= 0.8  -> AUTO_SAVE
      >= 0.5  -> USER_CONFIRM
      <  0.5  -> DISCARD
    """

    WEIGHT_TASK_SUCCESS: float = 0.4
    WEIGHT_ERROR_RECOVERY: float = 0.15
    WEIGHT_USER_CORRECTION: float = 0.2  # inverted — low correction is good
    WEIGHT_TOOL_SUCCESS: float = 0.25

    def evaluate(self, signals: ConfidenceSignals) -> GateDecision:
        """Compute a weighted confidence score and return the gate decision."""
        score = (
            self.WEIGHT_TASK_SUCCESS * signals.task_success
            + self.WEIGHT_ERROR_RECOVERY * signals.error_recovery
            + self.WEIGHT_USER_CORRECTION * (1.0 - signals.user_correction)
            + self.WEIGHT_TOOL_SUCCESS * signals.tool_success_rate
        )

        if score >= 0.8:
            return GateDecision.AUTO_SAVE
        if score >= 0.5:
            return GateDecision.USER_CONFIRM
        return GateDecision.DISCARD
