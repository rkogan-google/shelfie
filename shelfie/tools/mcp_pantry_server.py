"""Lightweight local MCP server exposing Shelfie's SQLite pantry tools via stdio.

Run standalone:
    python -m shelfie.tools.mcp_pantry_server

Or enable in Shelfie agents by setting:
    SHELFIE_USE_MCP=true
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any

from google.adk.tools.mcp_tool import McpToolset, StdioConnectionParams
from mcp import StdioServerParameters

from shelfie.config import load_config
from shelfie.tools.pantry_tools import (
    add_pantry_item,
    consume_pantry_item,
    get_expiring_items,
    list_pantry_items,
)


def _load_mcp_server_class() -> Any:
    """Resolve MCPServer (mcp >= 2.0) or FastMCP (mcp 1.x)."""
    try:
        from mcp.server import MCPServer

        return MCPServer
    except ImportError:  # pragma: no cover - fallback for mcp 1.x
        fastmcp_mod = importlib.import_module("mcp.server.fastmcp")
        return fastmcp_mod.FastMCP


def build_mcp_pantry_server() -> Any:
    """Create and configure the local MCP server exposing pantry CRUD and expiry tools."""
    server_cls = _load_mcp_server_class()
    server = server_cls(
        name="shelfie-pantry",
        instructions=(
            "SQLite-backed pantry inventory tools for Shelfie. "
            "Use these tools to inspect, add, consume, and check expiry dates for pantry items."
        ),
    )

    server.tool(
        name="list_pantry_items",
        description="List current pantry inventory sorted by soonest expiry date.",
    )(list_pantry_items)
    server.tool(
        name="get_expiring_items",
        description="Find pantry items expiring within the next N days.",
    )(get_expiring_items)
    server.tool(
        name="add_pantry_item",
        description="Add a new item to the pantry or increment quantity if already present.",
    )(add_pantry_item)
    server.tool(
        name="consume_pantry_item",
        description="Decrement a pantry item's quantity after cooking or remove when depleted.",
    )(consume_pantry_item)

    return server


def create_pantry_mcp_toolset(
    *,
    tool_filter: list[str] | None = None,
    timeout_seconds: float = 15.0,
) -> McpToolset:
    """Create an ADK McpToolset connected over stdio to the local Shelfie pantry MCP server."""
    cfg = load_config()
    env = dict(os.environ)
    env["SHELFIE_DB_PATH"] = str(cfg.db_path)
    env["SHELFIE_SEED_PANTRY_PATH"] = str(cfg.seed_pantry_path)

    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=["-m", "shelfie.tools.mcp_pantry_server"],
                env=env,
            ),
            timeout=timeout_seconds,
        ),
        tool_filter=tool_filter,
    )


mcp_server = build_mcp_pantry_server()


def main() -> None:
    """Start the Shelfie pantry MCP server over stdio."""
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
