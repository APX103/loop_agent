"""Slash command handler for the Harness Agent REPL."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CommandResult:
    """Result of processing a slash command."""

    is_command: bool
    output: str = ""
    clear_history: bool = False
    exit_repl: bool = False
    research_goal: str = ""
    show_dynamic: str = ""  # if non-empty, REPL renders dynamic content from app


HELP_TEXT = """\
Available commands:
  /help          Show this help message
  /status        Show session status (messages, turns, tokens, model)
  /tokens        Show detailed token usage
  /compact      Trigger conversation compaction
  /clear         Clear conversation history
  /soul          Show current SOUL.md content
  /identity      Show current IDENTITY.md content
  /user          Show current USER.md content
  /config        Show current configuration
  /skills        Show available skills
  /consolidate   Consolidate and organize memory
  /research      Start autonomous research loop: /research <goal>
  /exit          Exit the REPL
  /quit          Exit the REPL
"""


def handle_slash_command(user_input: str) -> CommandResult:
    """Parse and execute a slash command.

    Returns a ``CommandResult`` with ``is_command=True`` if the input was a
    recognized slash command, or ``is_command=False`` if it was not a command
    (i.e. normal user input to be sent to the agent).
    """
    stripped = user_input.strip()

    if not stripped.startswith("/"):
        return CommandResult(is_command=False)

    parts = stripped.split(maxsplit=1)
    cmd = parts[0].lower()
    args = parts[1] if len(parts) > 1 else ""

    if cmd == "/help":
        return CommandResult(is_command=True, output=HELP_TEXT)
    elif cmd in ("/exit", "/quit"):
        return CommandResult(is_command=True, exit_repl=True)
    elif cmd == "/clear":
        return CommandResult(is_command=True, clear_history=True, output="Conversation history cleared.")
    elif cmd == "/status":
        return CommandResult(is_command=True, show_dynamic="status")
    elif cmd == "/tokens":
        return CommandResult(is_command=True, show_dynamic="tokens")
    elif cmd == "/compact":
        return CommandResult(is_command=True, output="Compact command: trigger conversation compaction.")
    elif cmd == "/soul":
        return CommandResult(is_command=True, show_dynamic="soul")
    elif cmd == "/identity":
        return CommandResult(is_command=True, show_dynamic="identity")
    elif cmd == "/user":
        return CommandResult(is_command=True, show_dynamic="user")
    elif cmd == "/config":
        return CommandResult(is_command=True, show_dynamic="config")
    elif cmd == "/skills":
        return CommandResult(is_command=True, show_dynamic="skills")
    elif cmd == "/consolidate":
        return CommandResult(is_command=True, show_dynamic="consolidate")
    elif cmd == "/research":
        if args:
            return CommandResult(is_command=True, research_goal=args)
        else:
            return CommandResult(
                is_command=True,
                output="Usage: /research <goal>\n\nExample: /research Add unit tests for the memory module",
            )
    else:
        # Unrecognized slash command -- treat as non-command so it can be
        # forwarded to the agent as normal input.
        return CommandResult(is_command=False)
