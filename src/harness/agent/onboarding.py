"""First-run onboarding — detect missing identity files and create them."""

from __future__ import annotations

import logging
from pathlib import Path

from harness.config.settings import Settings
from harness.model.caller import ModelCaller
from harness.model.schemas import AssistantResponse, Message, Role, TextBlock

logger = logging.getLogger(__name__)

_ONBOARDING_FILES = ["SOUL.md", "IDENTITY.md", "USER.md"]

_ONBOARDING_SYSTEM = """\
You are helping a new user set up their AI agent. Ask 3-4 questions total, \
one for each file we need to create:

1. **About them** (USER.md): name/nickname, what they do, their technical level, \
communication preferences, anything the agent should know to work with them better.
2. **Agent role** (IDENTITY.md): what they want the agent to do — \
coding assistant, research partner, writing helper, tutor, etc. What expertise or domain?
3. **Agent personality** (SOUL.md): how they want the agent to talk — \
formal or casual, verbose or concise, humor level, language preference, any pet peeves.

Be conversational and natural. Ask one or two questions at a time, not all at once. \
After enough information, generate all three files and save them. Do NOT ask about \
things you can infer from the conversation.

Each file should be concise — under 30 lines. Real rules, not corporate mush.
"""

_ONBOARDING_GENERATE_SYSTEM = """\
Based on our conversation, create three markdown files. Be concise — each file \
under 30 lines. Real personality and rules, not vague platitudes.

Output EXACTLY three fenced code blocks. Label each block with the filename on \
the opening fence line like this:

```SOUL.md
(content here)
```

```IDENTITY.md
(content here)
```

```USER.md
(content here)
```

No other text before or after the code blocks."""


def needs_onboarding(memory_dir: str) -> list[str]:
    """Check which identity files are missing. Returns list of missing filenames."""
    path = Path(memory_dir).expanduser()
    missing = []
    for filename in _ONBOARDING_FILES:
        if not path.joinpath(filename).exists():
            missing.append(filename)
    return missing


async def run_onboarding(
    caller: ModelCaller,
    memory_dir: str,
    settings: Settings,
) -> bool:
    """Run the onboarding conversation and save generated files.

    Returns True if onboarding was performed, False if skipped (all files exist).
    """
    from harness.agent.user_profile import save_identity, save_soul, save_user_profile

    missing = needs_onboarding(memory_dir)
    if not missing:
        return False

    from rich.console import Console
    console = Console()

    missing_display = ", ".join(missing)
    console.print(f"\n  First run detected — missing: {missing_display}")
    console.print("  Let me ask you a few questions to set up your agent.\n")

    messages: list[Message] = [Message(
        role=Role.USER,
        content=(
            f"Hi! I'm setting up for the first time. "
            f"I need to create {missing_display} for you. "
            f"Let's chat briefly so I can personalize your agent."
        ),
    )]

    # Conversation phase: ask questions until we have enough info
    for _ in range(8):  # max 8 turns to collect info
        response: AssistantResponse | None = None
        async for event in caller.stream(
            messages=messages,
            system=_ONBOARDING_SYSTEM,
        ):
            if isinstance(event, AssistantResponse):
                response = event

        if response is None or not response.text.strip():
            break

        # Show agent's response
        console.print(f"\n  [bold cyan]Agent:[/bold cyan] {response.text.strip()}\n")

        messages.append(Message(
            role=Role.ASSISTANT,
            content=response.content,
        ))

        # Get user input
        try:
            import prompt_toolkit
            session = prompt_toolkit.PromptSession()
            user_input = await session.prompt_async(
                [("class:prompt", "  You: ")],
                style=prompt_toolkit.styles.Style.from_dict({"prompt": "bold green"}),
            )
        except (EOFError, KeyboardInterrupt):
            console.print("\n  Onboarding interrupted. Using defaults.\n")
            return True

        if not user_input.strip():
            continue

        messages.append(Message(role=Role.USER, content=user_input.strip()))

    # Generation phase: create the files
    console.print("\n  [dim]Generating your configuration files...[/dim]\n")

    gen_prompt = (
        f"Here's our conversation:\n\n"
        + "\n".join(
            f"{'User' if m.role == Role.USER else 'Agent'}: "
            f"{(m.content if isinstance(m.content, str) else str(m.content))[:300]}"
            for m in messages
        )
    )
    messages.append(Message(role=Role.USER, content=gen_prompt))

    response = None
    async for event in caller.stream(
        messages=messages,
        system=_ONBOARDING_GENERATE_SYSTEM,
    ):
        if isinstance(event, AssistantResponse):
            response = event

    if response is None:
        logger.warning("Onboarding: generation phase returned no response")
        return True

    # Parse and save
    text = response.text
    _save_generated_files(text, memory_dir)

    console.print("  [bold green]Done![/bold green] Files saved to ~/.harness/memory/")
    console.print("  You can edit them anytime. Restart the agent to apply.\n")
    return True


def _save_generated_files(text: str, memory_dir: str) -> None:
    """Parse fenced code blocks from the generation response and save them."""
    from harness.agent.user_profile import save_identity, save_soul, save_user_profile

    in_block = False
    block_name = ""
    block_lines: list[str] = []
    savers = {
        "SOUL.md": save_soul,
        "IDENTITY.md": save_identity,
        "USER.md": save_user_profile,
    }

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```") and not in_block:
            in_block = True
            # Extract filename from opening fence: ```SOUL.md or ```markdown
            label = stripped.lstrip("`").strip()
            # If label is a generic language tag, ignore it; real name is on next line
            block_name = ""
            block_lines = []
            if label.lower() not in ("", "markdown", "md", "text"):
                block_name = label
        elif in_block and not block_name and stripped in savers:
            # First line inside block is the filename (e.g. "SOUL.md")
            block_name = stripped
        elif stripped == "```" and in_block:
            in_block = False
            content = "\n".join(block_lines).strip()
            if block_name in savers and content:
                savers[block_name](memory_dir, content)
            block_name = ""
            block_lines = []
        elif in_block:
            block_lines.append(line)

    # Fallback: if no code blocks found, skip saving
    if not any(
        Path(memory_dir).expanduser().joinpath(f).exists() for f in savers
    ):
        logger.warning("Onboarding: failed to parse generated files from response")
