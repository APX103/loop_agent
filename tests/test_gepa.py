"""Tests for GEPA evolution engine — trajectory, mutator, gate."""

from harness.evolution.gepa.trajectory import Trajectory, TrajectoryPoint
from harness.evolution.gepa.mutator import SkillMutator
from harness.evolution.gepa.gate import EvolutionGate, GateResult


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------


class TestTrajectory:
    def test_find_failure_points(self) -> None:
        """failure_analysis returns a string mentioning failure details."""
        points = [
            TrajectoryPoint(
                turn=1, action="read_file",
                input_summary="read main.py", output_summary="file contents",
                success=True,
            ),
            TrajectoryPoint(
                turn=2, action="bash",
                input_summary="pytest", output_summary="2 failures",
                success=False, error="AssertionError",
            ),
            TrajectoryPoint(
                turn=3, action="bash",
                input_summary="pytest", output_summary="1 failure",
                success=False, error="TypeError",
            ),
        ]
        traj = Trajectory(
            task_description="fix tests",
            outcome="failed",
            points=points,
        )

        failures = traj.find_failure_points()
        assert len(failures) == 2
        assert failures[0].turn == 2
        assert failures[1].turn == 3

    def test_failure_analysis(self) -> None:
        """failure_analysis returns a string mentioning the failures."""
        points = [
            TrajectoryPoint(
                turn=1, action="bash",
                input_summary="pytest", output_summary="2 failures",
                success=False, error="AssertionError",
            ),
            TrajectoryPoint(
                turn=2, action="edit_file",
                input_summary="fix code", output_summary="success",
                success=True,
            ),
        ]
        traj = Trajectory(
            task_description="fix tests",
            outcome="partial",
            points=points,
        )

        analysis = traj.failure_analysis()
        assert "Turn 1" in analysis
        assert "AssertionError" in analysis
        assert "bash" in analysis

    def test_no_failures_analysis(self) -> None:
        """failure_analysis reports no failures when all points succeeded."""
        points = [
            TrajectoryPoint(
                turn=1, action="read_file",
                input_summary="read", output_summary="contents",
                success=True,
            ),
        ]
        traj = Trajectory(task_description="read", outcome="success", points=points)

        analysis = traj.failure_analysis()
        assert "No failures" in analysis


# ---------------------------------------------------------------------------
# Mutator
# ---------------------------------------------------------------------------


class TestSkillMutator:
    def test_mutator_propose_improvement(self) -> None:
        """With failure analysis containing failures, returns non-None content."""
        mutator = SkillMutator()
        result = mutator.propose(
            skill_name="my-skill",
            current_content="# Name: my-skill\nsome content",
            failure_analysis="Failures detected:\nTurn 2: action='bash', error='err'",
        )
        assert result is not None
        assert "Improvement Notes" in result
        assert "my-skill" in result

    def test_mutator_no_improvement(self) -> None:
        """Without failure analysis (no failures), returns None."""
        mutator = SkillMutator()
        result = mutator.propose(
            skill_name="my-skill",
            current_content="content",
            failure_analysis="No failures detected in trajectory.",
        )
        assert result is None

    def test_mutator_empty_failure_analysis(self) -> None:
        """Empty failure_analysis string returns None."""
        mutator = SkillMutator()
        result = mutator.propose(
            skill_name="my-skill",
            current_content="content",
            failure_analysis="",
        )
        assert result is None


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


class TestEvolutionGate:
    def test_gate_passes_valid_skill(self) -> None:
        """Valid content with all required sections passes."""
        gate = EvolutionGate()
        content = (
            "# Name: test-skill\n"
            "# Description: A test skill.\n"
            "# Procedure:\n1. Do thing\n2. Done\n"
        )
        result = gate.validate("test-skill", content)
        assert result.passed is True
        assert result.reason == ""

    def test_gate_rejects_oversized_skill(self) -> None:
        """Content exceeding max_size_bytes is rejected with 'size' in reason."""
        gate = EvolutionGate(max_size_bytes=100)
        content = "# Name: big\n# Description: big\n# Procedure:\n" + "x" * 200
        result = gate.validate("big-skill", content)
        assert result.passed is False
        assert "size" in result.reason.lower()

    def test_gate_rejects_missing_section(self) -> None:
        """Content missing a required section is rejected."""
        gate = EvolutionGate(required_sections=["name", "description", "procedure"])
        content = "# Name: test-skill\n# Description: has name and desc but no steps\n"
        result = gate.validate("test-skill", content)
        assert result.passed is False
        assert "procedure" in result.reason

    def test_gate_case_insensitive_sections(self) -> None:
        """Required section matching is case-insensitive."""
        gate = EvolutionGate(required_sections=["name", "description", "PROCEDURE"])
        content = "# Name: test\n# description: desc\n# procedure: do it\n"
        result = gate.validate("test-skill", content)
        assert result.passed is True
