"""Rich-based output renderer for the Harness Agent REPL."""

from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown

console = Console()


def render_response(text: str) -> None:
    """Render an agent response as Markdown."""
    console.print()
    console.print(Markdown(text))
    console.print()


def render_thinking(text: str) -> None:
    """Render model thinking/reasoning in a dim, collapsible style."""
    console.print()
    console.rule("[dim]thinking[/dim]", style="dim")
    console.print(Markdown(text), style="dim")
    console.print()


def render_error(text: str) -> None:
    """Render an error message in red."""
    console.print(f"[bold red]Error:[/bold red] {text}")


def render_info(text: str) -> None:
    """Render informational text in dim/bold style."""
    console.print(f"[bold cyan]{text}[/bold cyan]")


def render_tool_call(name: str, input_summary: str) -> None:
    """Render a tool call notification."""
    console.print(f"[dim]  tool: {name}({input_summary})[/dim]")


def render_streaming_chunk(chunk: str) -> None:
    """Render a streaming text chunk (printed inline without newline)."""
    console.print(chunk, end="")
