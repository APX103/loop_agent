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


HELP_TEXT = """\
Available commands:
  /help      Show this help message
  /clear     Clear conversation history
  /exit      Exit the REPL
  /quit      Exit the REPL
  /skills    Show loaded skills
  /memory    Show memory status
  /compact   Trigger conversation compaction
  /config    Show current configuration
  /research  Start an autonomous research loop: /research <goal>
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
    elif cmd == "/skills":
        return CommandResult(is_command=True, output="Skills command: use /skills to view loaded skill index.")
    elif cmd == "/memory":
        return CommandResult(is_command=True, output="Memory command: use /memory to view memory status.")
    elif cmd == "/compact":
        return CommandResult(is_command=True, output="Compact command: trigger conversation compaction.")
    elif cmd == "/config":
        return CommandResult(is_command=True, output="Config command: show current configuration.")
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
