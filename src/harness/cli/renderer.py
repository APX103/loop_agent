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


def render_streaming_thinking_start() -> None:
    """Open a dim block for streaming thinking content."""
    console.print()
    console.rule("[dim]thinking[/dim]", style="dim")
    console.push_style("dim")


def render_streaming_thinking(chunk: str) -> None:
    """Print a streaming thinking chunk in dim style (no newline)."""
    console.print(chunk, end="", highlight=False)


def render_streaming_thinking_end() -> None:
    """Close the dim thinking block."""
    console.pop_style()
    console.print()


def render_streaming_text(chunk: str) -> None:
    """Print a streaming text chunk inline (no newline)."""
    console.print(chunk, end="", highlight=False)


def render_streaming_end() -> None:
    """Finalize streaming output (print trailing newline)."""
    console.print()
    console.print()


def render_tool_start(name: str) -> None:
    """Show a progress indicator before a tool call."""
    console.print(f"  [dim]Calling {name}...[/dim]")


def render_tool_end(name: str) -> None:
    """Show completion indicator after a tool call."""
    console.print(f"  [dim]Completed {name}[/dim]")


def render_phase(phase: str) -> None:
    """Render a phase transition in the research loop."""
    phase_display = {
        "research": "[bold blue]RESEARCH[/bold blue]",
        "implement": "[bold yellow]IMPLEMENT[/bold yellow]",
        "verify": "[bold magenta]VERIFY[/bold magenta]",
        "decide": "[bold red]DECIDE[/bold red]",
    }.get(phase, f"[bold]{phase.upper()}[/bold]")
    console.rule(f"  Research Loop: {phase_display}  ")


def render_iteration(iteration: int) -> None:
    """Render an iteration counter."""
    console.print(f"  [dim]Iteration {iteration}[/dim]")


def render_verify_result(passed: bool, summary_lines: list[str]) -> None:
    """Render verification results."""
    if passed:
        console.print("  [bold green]Verification: PASSED[/bold green]")
    else:
        console.print("  [bold red]Verification: FAILED[/bold red]")
    for line in summary_lines:
        console.print(f"    [dim]{line}[/dim]")
