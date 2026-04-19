"""Entry point for the harness agent CLI."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment]

from harness.app import HarnessApp
from harness.cli.repl import REPL

__version__ = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Harness Agent — an autonomous AI coding assistant.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"harness-agent {__version__}",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("GLM_API_KEY", ""),
        help="API key for the GLM API (default: $GLM_API_KEY)",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("GLM_BASE_URL", ""),
        help="Base URL for the GLM API (default: $GLM_BASE_URL)",
    )
    parser.add_argument(
        "--memory-dir",
        default="",
        help="Directory for prompt memory files (default: ~/.harness/memory)",
    )
    parser.add_argument(
        "--skills-dir",
        default="",
        help="Directory for skill files (default: ~/.harness/skills)",
    )
    parser.add_argument(
        "--episodic-db",
        default="",
        help="Path to the episodic memory database (default: ~/.harness/episodic.db)",
    )
    parser.add_argument(
        "--mcp-api-key",
        default=os.environ.get("MCP_API_KEY", ""),
        help="API key for MCP web search server (default: $MCP_API_KEY)",
    )
    return parser


async def _async_main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Load .env if available
    if load_dotenv is not None:
        load_dotenv()

    # Ensure API key is available
    api_key = args.api_key or os.environ.get("GLM_API_KEY", "")
    base_url = args.base_url or os.environ.get("GLM_BASE_URL", "")

    # Create the application
    app = HarnessApp(
        working_dir=os.getcwd(),
        memory_dir=args.memory_dir,
        skills_dir=args.skills_dir,
        episodic_db=args.episodic_db,
        api_key=api_key,
        base_url=base_url,
    )

    # Auto-configure GLM web search MCP if API key available
    mcp_key = args.mcp_api_key or os.environ.get("MCP_API_KEY", "")
    if mcp_key and not app.settings.mcp.servers:
        from harness.config.defaults import McpServerConfig
        from harness.config.settings import McpConfig

        app.settings.mcp = McpConfig(
            servers={
                "web-search-prime": McpServerConfig(
                    url="https://open.bigmodel.cn/api/mcp/web_search_prime/mcp",
                    headers={"Authorization": f"Bearer {mcp_key}"},
                ),
            }
        )

    # Async initialization (MCP connections, etc.)
    await app.initialize()

    # First-run onboarding if identity files are missing
    from harness.agent.onboarding import needs_onboarding, run_onboarding
    missing = needs_onboarding(app._memory_dir)
    if missing:
        await run_onboarding(
            caller=app.caller,
            memory_dir=app._memory_dir,
            settings=app._settings,
        )

    # Create the REPL with a factory that produces a QueryLoop
    async def query_loop_factory():
        return await app.create_query_loop()

    repl = REPL(query_loop_factory=query_loop_factory, app=app)

    try:
        await repl.run()
    finally:
        await app.close()


def main() -> None:
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
