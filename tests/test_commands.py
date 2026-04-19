"""Tests for the CLI slash command handler."""

from harness.cli.commands import CommandResult, handle_slash_command


class TestHelpCommand:
    def test_help_command(self):
        result = handle_slash_command("/help")
        assert result.is_command is True
        assert "Available commands" in result.output


class TestClearCommand:
    def test_clear_command(self):
        result = handle_slash_command("/clear")
        assert result.is_command is True
        assert result.clear_history is True


class TestExitCommand:
    def test_exit_command(self):
        result = handle_slash_command("/exit")
        assert result.is_command is True
        assert result.exit_repl is True

    def test_quit_command(self):
        result = handle_slash_command("/quit")
        assert result.is_command is True
        assert result.exit_repl is True


class TestNonCommand:
    def test_non_command(self):
        result = handle_slash_command("hello world")
        assert result.is_command is False

    def test_non_command_with_leading_space(self):
        result = handle_slash_command("  hello")
        assert result.is_command is False

    def test_empty_input(self):
        result = handle_slash_command("")
        assert result.is_command is False


class TestSkillsCommand:
    def test_skills_command(self):
        result = handle_slash_command("/skills")
        assert result.is_command is True
        assert result.show_dynamic == "skills"


class TestUnrecognizedSlashCommand:
    def test_unrecognized_command(self):
        """Unrecognized slash commands should return is_command=False."""
        result = handle_slash_command("/unknown")
        assert result.is_command is False

    def test_unrecognized_with_args(self):
        result = handle_slash_command("/foobar some args")
        assert result.is_command is False
