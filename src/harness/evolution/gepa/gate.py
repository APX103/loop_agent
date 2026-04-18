"""Evolution gate — validates skill candidates before persistence."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GateResult:
    """Result of a gate validation check."""

    passed: bool
    reason: str = ""


class EvolutionGate:
    """Validates proposed skill content against size and structural rules.

    Parameters
    ----------
    max_size_bytes:
        Maximum allowed byte-length of the skill content.
    required_sections:
        Case-insensitive section names that must appear in the content.
        Defaults to ``["name", "description", "procedure"]``.
    """

    def __init__(
        self,
        max_size_bytes: int = 15000,
        required_sections: list[str] | None = None,
    ) -> None:
        self._max_size_bytes = max_size_bytes
        self._required_sections = (
            required_sections if required_sections is not None
            else ["name", "description", "procedure"]
        )

    def validate(self, skill_name: str, content: str) -> GateResult:
        """Check *content* against size limit and required sections.

        Returns a ``GateResult`` indicating whether the skill passed.
        """
        # Size check
        content_size = len(content.encode("utf-8"))
        if content_size > self._max_size_bytes:
            return GateResult(
                passed=False,
                reason=(
                    f"Skill '{skill_name}' exceeds size limit: "
                    f"{content_size} > {self._max_size_bytes} bytes"
                ),
            )

        # Required sections check (case-insensitive)
        content_lower = content.lower()
        for section in self._required_sections:
            if section.lower() not in content_lower:
                return GateResult(
                    passed=False,
                    reason=(
                        f"Skill '{skill_name}' is missing required section: "
                        f"'{section}'"
                    ),
                )

        return GateResult(passed=True)
