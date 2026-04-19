# Harness Agent

Self-evolving AI research agent with layered self-managing memory, powered by GLM API.

## What it does

An autonomous agent that can:

- **Chat & code** — read, write, edit files, run shell commands, search the web
- **Stream output** — real-time token-by-token rendering with thinking display
- **Manage context** — auto-compact when approaching context limits
- **Remember** — five-layer memory system with self-editing blocks and LLM-driven fact extraction
- **Self-evolve** — track patterns, create skills, gate quality automatically
- **Research autonomously** — `/research <goal>` enters a goal-driven loop: research → implement → verify → iterate until tests pass

## Memory system

The agent uses a five-layer memory architecture inspired by Letta/MemGPT, Mem0, and Stanford's Generative Agents:

```text
Layer 0 (Core Blocks)    — Always in context, agent can self-edit
  blocks: identity, user_model, soul, scratchpad
  stored in SQLite, injected into every system prompt

Layer 1 (Working Facts)  — SQLite + FTS5, importance scoring 1-5
  budgeted injection: top-N facts by importance
  auto-extracted from conversations by LLM every N turns

Layer 2 (Skills)         — File-based, index in prompt, content on-demand
  lifecycle: provisional → verified → degraded → archived

Layer 3 (Episodic)       — SQLite + FTS5, past session archives
  tool-retrieved only via /search or search_memory

Layer 4 (Archival)       — Low-importance facts, tool-retrieved only
  demoted by consolidator, can be promoted back to working
```

Key mechanisms:
- **Self-editing**: agent uses `core_memory` tool to modify its own identity, user model, personality
- **Auto-extraction**: `FactExtractor` calls LLM every 5 turns to extract important facts from conversation
- **Importance scoring**: each fact gets importance 1-5, used for retrieval ranking and eviction
- **Budget-aware context**: system prompt builder respects token budgets per layer
- **Consolidation**: `/consolidate` command deduplicates, demotes stale facts, clears scratchpad
- **Migration**: existing MEMORY.md / SOUL.md / IDENTITY.md / USER.md files are auto-migrated to SQLite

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

First run triggers an interactive onboarding flow that creates personality and identity files.

## Commands

| Command | Description |
|---------|-------------|
| `/help` | Show available commands |
| `/status` | Show session status (messages, turns, tokens) |
| `/tokens` | Show detailed token usage |
| `/soul` | Show current SOUL.md content |
| `/identity` | Show current IDENTITY.md content |
| `/user` | Show current USER.md content |
| `/config` | Show current configuration |
| `/skills` | Show available skills |
| `/consolidate` | Consolidate and organize memory |
| `/compact` | Trigger context compaction |
| `/clear` | Clear conversation history |
| `/research <goal>` | Start autonomous research loop |
| `/exit` | Exit |

## Agent tools

| Tool | Description |
|------|-------------|
| `core_memory` | Read/write/append/replace core memory blocks (identity, user_model, soul, scratchpad) |
| `fact_manage` | Add/search/update/delete/list individual facts with importance scores |
| `save_memory` | Legacy memory (still works, writes to MEMORY.md) |
| `search_memory` | Search past session archives |
| `skill_manage` | Create/update/delete/list skills |
| `skill_view` | View full skill content |
| `read_file` | Read file contents |
| `write_file` | Create or overwrite files |
| `edit_file` | Surgical find-replace in files |
| `bash` | Run shell commands |
| `glob` | Find files by pattern |
| `grep` | Search file contents |
| `web_fetch` | Fetch and read web pages |
| `web_search_prime` | Web search via MCP (if configured) |

## Architecture

```text
src/harness/
├── app.py                    # Composition root — wires everything together
├── agent/
│   ├── loop.py               # QueryLoop — main model-call-execute cycle
│   ├── compact.py            # Context compaction (microcompact, autocompact, snip)
│   ├── context.py            # Legacy system prompt builder (fallback)
│   ├── context_budget.py     # Budget-aware system prompt builder (layered)
│   ├── state.py              # QueryState, TurnTracker
│   ├── onboarding.py         # First-run interactive onboarding
│   ├── soul.py               # SOUL.md loader
│   ├── identity.py           # IDENTITY.md loader
│   └── user_profile.py       # USER.md loader/saver
├── cli/
│   ├── repl.py               # Interactive REPL with streaming
│   ├── renderer.py           # Rich-based output rendering
│   └── commands.py           # Slash command handler
├── config/
│   ├── settings.py           # TOML-based settings loader
│   └── defaults.py           # Frozen default configuration
├── model/
│   ├── caller.py             # GLM API client (sync + streaming)
│   ├── schemas.py            # Message, AssistantResponse, ToolUseBlock, etc.
│   └── tokens.py             # Token estimation
├── tools/
│   ├── base.py               # Tool protocol, ToolContext, ToolResult
│   ├── registry.py           # ToolRegistry with batch execution
│   ├── files.py              # read_file, write_file, edit_file
│   ├── shell.py              # bash, glob, grep
│   ├── web.py                # web_fetch
│   ├── memory.py             # save_memory, search_memory (legacy)
│   ├── core_memory.py        # core_memory, fact_manage (layered system)
│   ├── skill_manage.py       # skill_manage, skill_view
│   └── mcp/                  # MCP server adapter
├── memory/
│   ├── prompt_memory.py      # Layer 1 legacy: MEMORY.md file
│   ├── core_blocks.py        # Layer 0: self-editable core blocks (SQLite)
│   ├── fact_store.py         # Layer 1+4: facts with importance + FTS5 (SQLite)
│   ├── extractor.py          # LLM-driven fact extraction from conversations
│   ├── consolidator.py       # Memory consolidation (dedup, demote, cleanup)
│   ├── migration.py          # Migrate flat files to SQLite
│   ├── skill_memory.py       # Layer 2: skill files + metadata
│   ├── episodic_memory.py    # Layer 3: session archives + FTS5
│   └── loader.py             # Unified memory loading interface
├── evolution/                # Self-evolution engine (confidence, GEPA, audit)
├── research/                 # Autonomous research loop
│   ├── goalspec.py           # Structured goal model
│   ├── loop.py               # ResearchLoop (research → implement → verify → iterate)
│   ├── verifier.py           # Verification command runner
│   └── clarify.py            # Goal clarification
└── subagent/                 # Sub-agent orchestration with filtered tool access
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

[memory]
working_facts_limit = 30       # Max working facts to inject into context
working_facts_budget = 3000    # Token budget for working facts
core_block_budget = 5000       # Token budget for core blocks
extraction_interval = 5        # Auto-extract facts every N turns
extraction_model = ""           # Model for extraction (empty = use default)

[research]
max_iterations = 10
verify_timeout = 120

[evolution]
confidence_high = 0.8
archive_days = 30
```

## Development

```bash
# Run all tests
uv run pytest tests/ -v

# Run specific test module
uv run pytest tests/test_core_blocks.py tests/test_fact_store.py -v

# Run with coverage
uv run pytest tests/ --tb=short
```

## License

Private
