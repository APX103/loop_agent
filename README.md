# Harness Agent

Self-evolving AI research agent, powered by GLM API.

## What it does

An autonomous agent that can:

- **Chat & code** — read, write, edit files, run shell commands, search the web
- **Stream output** — real-time token-by-token rendering with thinking display
- **Manage context** — auto-compact when approaching context limits
- **Remember** — persistent memory across sessions (files + SQLite episodic memory)
- **Self-evolve** — track patterns, create skills, gate quality automatically
- **Research autonomously** — `/research <goal>` enters a goal-driven loop: research → implement → verify → iterate until tests pass

## Quick start

```bash
# Install dependencies
uv sync --extra dev

# Configure API keys
cp .env.example .env
# Edit .env with your keys

# Run
uv run harness
```

## Commands

- `/help` — Show available commands
- `/research <goal>` — Start autonomous research loop
- `/compact` — Trigger context compaction
- `/clear` — Clear conversation history
- `/memory` — Show memory status
- `/skills` — Show loaded skills
- `/config` — Show current configuration
- `/exit` — Exit
| `/research <goal>` | Start autonomous research loop |
| `/compact` | Trigger context compaction |
| `/clear` | Clear conversation history |
| `/memory` | Show memory status |
| `/skills` | Show loaded skills |
| `/config` | Show current configuration |
| `/exit` | Exit |

## Architecture

```text
src/harness/
├── app.py              # Composition root — wires everything together
├── agent/
│   ├── loop.py          # QueryLoop — main model-call-execute cycle
│   ├── compact.py       # Context compaction (microcompact, autocompact, snip)
│   ├── context.py       # System prompt builder
│   └── state.py         # QueryState, TurnTracker
├── cli/
│   ├── repl.py          # Interactive REPL with streaming
│   ├── renderer.py      # Rich-based output rendering
│   └── commands.py      # Slash command handler
├── config/
│   ├── settings.py      # TOML-based settings loader
│   └── defaults.py      # Frozen default configuration
├── model/
│   ├── caller.py        # GLM API client (sync + streaming)
│   ├── schemas.py       # Message, AssistantResponse, ToolUseBlock, etc.
│   └── tokens.py        # Token estimation
├── tools/               # Built-in tools (bash, file, web, memory, skill)
│   └── mcp/             # MCP server adapter
├── memory/              # Four-layer hybrid memory system
├── evolution/           # Self-evolution engine (confidence, GEPA, audit)
├── research/            # Autonomous research loop
│   ├── goalspec.py      # Structured goal model
│   ├── loop.py          # ResearchLoop (research → implement → verify → iterate)
│   ├── verifier.py      # Verification command runner
│   └── clarify.py       # Goal clarification
└── subagent/            # Sub-agent orchestration with filtered tool access
```

## Research loop

The `/research` command implements a goal-driven autonomous loop:

1. **Clarify** — agent helps refine vague goals into measurable GoalSpecs
2. **Research** — read-only phase: search codebase and web for strategy
3. **Implement** — full tools: write and modify code
4. **Verify** — run verification command (e.g. `pytest tests/`)
5. **Iterate** — if tests fail, analyze failures and loop back

Each phase uses a filtered tool set via sub-agent isolation. Iteration history is tracked via trajectory recording.

## Configuration

Create `config.toml` in the project root:

```toml
[agent]
model_name = "glm-4-plus"
context_window = 128000
nudge_interval = 5

[research]
max_iterations = 10
verify_timeout = 120
```

## Development

```bash
# Run tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_research.py -v
```

## License

Private
