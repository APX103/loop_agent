# Harness Agent Design Document

**Date**: 2026-04-19
**Status**: Approved
**Approach**: Claude-Harness (build from scratch in Python, inspired by Claude Code + Hermes)

## Overview

A research/knowledge worker agent that combines Claude Code's engineering depth (agent loop, context management, sub-agents, tool orchestration) with Hermes's self-evolution capabilities (closed learning loop, four-layer memory, GEPA offline evolution). Built in Python, powered by GLM API, exposed as a CLI REPL.

## Architecture

```
+-------------------------------------------------------------+
|                        CLI REPL                             |
|  (prompt_toolkit — input, output, streaming)                |
+---------------------------+---------------------------------+
                            |
+---------------------------v---------------------------------+
|                     Agent Loop                              |
|  async generator: while True: compact -> call -> tools -> loop |
|  +----------+ +-----------+ +----------+ +--------------+   |
|  | Context  | |  Model    | |  Tool    | |  Sub-Agent   |   |
|  | Manager  | |  Caller   | |  Runner  | |  Orchestrator|   |
|  +----------+ +-----------+ +----------+ +--------------+   |
+---------------------------+---------------------------------+
                            |
+---------------------------v---------------------------------+
|                   Memory System                             |
|  +----------+ +----------+ +----------+ +--------------+    |
|  | Prompt   | | Skills   | |Episodic  | | User Model   |    |
|  | (files)  | | (files)  | |(SQLite)  | | (files)      |    |
|  +----------+ +----------+ +----------+ +--------------+    |
+---------------------------+---------------------------------+
                            |
+---------------------------v---------------------------------+
|              Self-Evolution Engine                          |
|  +----------+ +----------+ +----------+ +--------------+    |
|  | Periodic | | Skill    | |Confidence| | GEPA Offline |    |
|  | Nudge    | | Creator  | | Gating   | | Evolver      |    |
|  +----------+ +----------+ +----------+ +--------------+    |
+-------------------------------------------------------------+
```

## 1. Agent Loop (inspired by Claude Code)

The agent loop is an async generator modeled after Claude Code's `query()`:

```python
async def query_loop(params: QueryParams) -> AsyncGenerator[StreamEvent, None]:
    state = QueryState(messages=[], ...)
    while True:
        # 1. Context management
        microcompact(state.messages)
        if needs_autocompact(state):
            await autocompact(state)

        # 2. Build system prompt (memoized)
        system_prompt = build_system_prompt(state)

        # 3. Call model (streaming)
        response = await call_model(system_prompt, state.messages)

        # 4. Execute tools or finish
        if response.has_tool_calls:
            tool_results = await execute_tools(response.tool_calls)
            state.messages.extend(tool_results)
            continue
        else:
            # 5. Trigger learning on completion
            await on_task_complete(state)
            yield response
            return
```

### Context Management (3 layers)

- **Microcompact**: truncate/remove old tool results (Read, Bash, Grep, WebSearch) based on age. Clears with `[Old tool result content cleared]`.
- **Autocompact**: when context exceeds threshold (context_window - 13k tokens), summarize entire conversation into a compact message via API call. Circuit breaker: stops after 3 consecutive failures.
- **Snip compact**: aggressive removal of old message ranges when microcompact is insufficient.

### Sub-Agent Orchestration

- Fork child agents with isolated context (copy of parent messages for prompt cache sharing)
- Restricted tool set per agent type (configurable)
- Independent message history (no pollution back to parent)
- Max 3 concurrent sub-agents
- Agent types: `general-purpose`, `explore`, `plan`, `verify`

### Tool Execution

- Partition tool calls into batches:
  - Concurrency-safe tools (read-only: Read, Grep, Glob, WebSearch) run in parallel
  - Mutating tools (Write, Edit, Bash) run serially
- Concurrency cap: 10 parallel tools
- Streaming executor can start tool execution during model streaming

## 2. Tool System

Tools implement a `Tool` protocol:

```python
class Tool(Protocol):
    name: str
    description: str
    input_schema: dict  # JSON Schema

    async def execute(self, input: dict, ctx: ToolContext) -> ToolResult: ...

    @property
    def is_concurrency_safe(self) -> bool: ...

    @property
    def is_read_only(self) -> bool: ...
```

### Built-in Tools

| Tool | Description | Concurrency-safe |
|------|-------------|-----------------|
| `bash` | Run shell commands | No |
| `read_file` | Read file contents | Yes |
| `write_file` | Write/create file | No |
| `edit_file` | Edit existing file (string replace) | No |
| `glob` | File pattern matching | Yes |
| `grep` | Content search (ripgrep) | Yes |
| `web_search` | Search the web | Yes |
| `web_fetch` | Fetch and convert URL | Yes |
| `agent` | Spawn sub-agent | No |
| `skill` | Invoke learned skill | Yes |
| `memory_read` | Read memory | Yes |
| `memory_write` | Write memory | Yes |
| `todo` | Task tracking | Yes |

### MCP Support

Load external tools via MCP servers (stdio, SSE, HTTP transports). Gives extensibility without modifying core code.

## 3. Four-Layer Memory System

### Layer 1: Prompt Memory (files)

- `MEMORY.md` — auto-loaded every session, hard 200-line limit
- Four types: `user`, `feedback`, `project`, `reference`
- Managed via `memory_read` / `memory_write` tools
- Changes take effect next session

### Layer 2: Skills / Procedural Memory (files, progressive loading)

- Skills stored as Markdown in `~/.harness/skills/`
- Only name + one-line summary in system prompt (constant token cost)
- Full content fetched on-demand when agent invokes a skill
- Skill lifecycle: `provisional` -> `verified` (3+ successful uses) -> `degraded` (2+ consecutive failures) -> `archived` (30 days unused)
- Six operations: `create`, `patch`, `edit`, `delete`, `write_file`, `remove_file` (default: `patch`)

### Layer 3: Episodic Memory (SQLite + FTS5)

- Session archives in `~/.harness/episodic.db`
- Full-text search via FTS5 for semantic retrieval
- Retrieval results summarized by LLM before injection
- Tracks: task description, tool calls, outcomes, errors, user corrections

### Layer 4: User Model (files)

- 12-layer identity model (dialectical: models both user and agent)
- Passively learns: communication style, domain expertise, preferences
- Optional layer — activated after enough sessions

### Progressive Loading Pattern

```
System prompt (always loaded):
  - MEMORY.md (curated, <200 lines)
  - Skill index (name + 1-line summary each)

On-demand (loaded when relevant):
  - Full skill content
  - Episodic memory (summarized)
  - User model details
```

## 4. Self-Evolution Engine

### 4a. Runtime Learning Loop

**Periodic Nudge**: every N turns (default 5), inject reflection prompt asking agent to review recent actions and consider creating/patching skills.

**Autonomous Skill Creation** triggers:
- 5+ tool calls in a single task
- Successful error recovery (failed -> retried -> succeeded)
- User correction received
- Discovery of a novel effective workflow

### 4b. Quality Gating

**Confidence scoring** (four weighted signals):
- Task success: 0.4
- Error recovery: 0.15
- User correction: 0.2 (inverted)
- Tool call success rate: 0.25

**Three-tier gating**:
- High confidence (>=0.8): auto-save as provisional, async verification
- Medium confidence (0.5-0.8): prompt user for confirmation
- Low confidence (<0.5): auto-discard, log to audit trail

**Independent verification**:
- Verification agent with completely independent LLM context
- No shared conversation history
- Fail-closed: JSON parse failure = FAIL, logic error = FAIL
- Only infrastructure failures fail-open

### 4c. Offline GEPA Evolution

Runs asynchronously (separate process/cron):
1. Read execution trajectories from episodic memory
2. Analyze failures (understand *why*, not just *that*)
3. Propose targeted skill improvements
4. Validate: tests pass, size limits, semantic preservation, cache compatibility
5. Submit as PR for human review

**Constraints**: skills <= 15KB, tool descriptions <= 500 chars, semantic overlap check, human approval gate.

### 4d. Memory Audit

Periodic audit (default weekly):
- Archive skills unused > 30 days
- Degrade skills with < 50% success rate after 3+ uses
- Flag stale user preferences after 14 days
- Check for contradictions in learned knowledge

## 5. GLM Integration

**Model caller**: wraps GLM API (OpenAI-style API):
- Streaming responses
- Tool use / function calling
- Token counting for context management
- Fallback model support (configurable)

**System prompt construction** (memoized per session):
- Role definition, available tools, memory content, skill index, current context
- Dynamic sections updated per turn: working directory, git status, recent changes

## 6. CLI REPL

Built with `prompt_toolkit`:
- Async input with history
- Markdown rendering of responses
- Streaming display of model output
- Slash commands (`/help`, `/skills`, `/memory`, `/compact`, `/clear`, `/config`)
- Token usage display
- Sub-agent status indicators

## 7. Project Structure

```
harness-agent/
+-- pyproject.toml
+-- src/harness/
|   +-- __init__.py
|   +-- __main__.py
|   +-- agent/                    # Core agent loop
|   |   +-- loop.py               # Main query loop (async generator)
|   |   +-- state.py              # QueryState, message types
|   |   +-- context.py            # System prompt construction
|   |   +-- compact.py            # Microcompact, autocompact, snip
|   +-- model/                    # LLM integration
|   |   +-- caller.py             # GLM API caller with streaming
|   |   +-- tokens.py             # Token counting
|   |   +-- schemas.py            # Message, tool call, response types
|   +-- tools/                    # Tool system
|   |   +-- base.py               # Tool protocol, ToolContext, ToolResult
|   |   +-- registry.py           # Tool registration, partitioning
|   |   +-- bash.py
|   |   +-- files.py              # read/write/edit/glob/grep
|   |   +-- web.py                # web_search, web_fetch
|   |   +-- agent_tool.py         # Sub-agent spawning
|   |   +-- skill_tool.py         # Skill invocation
|   |   +-- memory_tool.py        # Memory read/write
|   |   +-- todo.py               # Task tracking
|   |   +-- mcp/                  # MCP client
|   +-- subagent/                 # Sub-agent orchestration
|   |   +-- orchestrator.py       # Fork, run, collect results
|   |   +-- agents.py             # Built-in agent definitions
|   +-- memory/                   # Four-layer memory system
|   |   +-- prompt_memory.py      # Layer 1: MEMORY.md management
|   |   +-- skill_memory.py       # Layer 2: Skill storage + progressive loading
|   |   +-- episodic_memory.py    # Layer 3: SQLite + FTS5
|   |   +-- user_model.py         # Layer 4: User profile
|   |   +-- loader.py             # Unified memory -> system prompt injection
|   +-- evolution/                # Self-evolution engine
|   |   +-- nudge.py              # Periodic reflection trigger
|   |   +-- skill_creator.py      # Autonomous skill creation/patching
|   |   +-- confidence.py         # Confidence scoring + gating
|   |   +-- verifier.py           # Independent verification agent
|   |   +-- auditor.py            # Periodic memory audit
|   |   +-- gepa/                 # Offline GEPA evolution
|   |       +-- trajectory.py     # Execution trajectory analysis
|   |       +-- mutator.py        # Targeted skill mutation
|   |       +-- gate.py           # Evolution gate (tests, size, etc.)
|   +-- cli/                      # REPL interface
|   |   +-- repl.py               # Main REPL loop
|   |   +-- renderer.py           # Output rendering
|   |   +-- commands.py           # Slash commands
|   +-- config/                   # Configuration
|       +-- settings.py           # Settings loading (TOML)
|       +-- defaults.py           # Default configuration
+-- data/                         # Runtime data (gitignored)
    +-- memory/                   # MEMORY.md, memory files
    +-- skills/                   # Skill markdown files
    +-- episodic.db               # SQLite episodic memory
    +-- config.toml               # User settings
```

## Dependencies

- `anthropic` or GLM SDK — LLM API
- `asyncio` — async runtime (stdlib)
- `sqlite3` — episodic memory (stdlib)
- `prompt_toolkit` — CLI REPL
- `pydantic` — data validation, JSON schemas
- `aiohttp` or `httpx` — async HTTP (MCP, web fetch)
- `tomli` / `tomli-w` — TOML config parsing
- `rich` — terminal rendering (markdown, syntax highlighting)

## Design Decisions

1. **Python over TypeScript**: Richer AI/ML ecosystem, Hermes is Python, easier GEPA integration.
2. **Async generators for the loop**: Same pattern as Claude Code — enables streaming, backpressure, clean composition.
3. **Hybrid memory (files + SQLite)**: Files for inspectable/git-trackable prompt/skill memory; SQLite for structured episodic queries.
4. **Progressive loading**: Critical for keeping token cost constant as the agent accumulates knowledge.
5. **Fail-closed quality gating**: Better to discard a good skill than learn a bad one — prevents compounding errors.
6. **Independent verification**: The core principle — no agent should verify its own work.
7. **GLM as primary model**: Direct API integration with coding plan subscription.
