from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.config import get_settings
from src.mcp_server.tools_impl import GeoEconToolset


class GeoEconMCPClient:
    """MCP client supporting both official stdio MCP protocol and direct tool invocation."""

    def __init__(self, toolset: GeoEconToolset | None = None) -> None:
        self._settings = get_settings()
        self._toolset = toolset or GeoEconToolset(self._settings)

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a GeoEcon MCP tool directly in-process using identical tool schemas."""
        dispatch = {
            "query_trade_agreements": self._toolset.query_trade_agreements,
            "query_wto_policy_stats": self._toolset.query_wto_policy_stats,
            "fetch_worldbank_macro": self._toolset.fetch_worldbank_macro,
            "search_treaty_and_wto": self._toolset.search_treaty_and_wto,
        }
        handler = dispatch.get(tool_name)
        if handler is None:
            raise ValueError(f"Unknown MCP tool: {tool_name}")
        return handler(**arguments)

    async def _stdio_session_call(
        self, tool_name: str | None, arguments: dict[str, Any] | None
    ) -> dict[str, Any]:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.mcp_server.server"],
            cwd=str(self._settings.project_root),
        )
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_response = await session.list_tools()
                tool_names = [tool.name for tool in tools_response.tools]
                if tool_name is None:
                    return {"tools": tool_names}

                call_result = await session.call_tool(tool_name, arguments or {})
                text_parts = [
                    getattr(block, "text", "")
                    for block in call_result.content
                    if getattr(block, "text", None)
                ]
                raw_text = "\n".join(text_parts).strip()
                parsed = json.loads(raw_text) if raw_text else {}
                return {"tools": tool_names, "output": parsed}

    def list_tools_via_stdio(self) -> list[str]:
        """Connect to the MCP server subprocess via stdio and return registered tool names."""
        payload = asyncio.run(self._stdio_session_call(tool_name=None, arguments=None))
        return list(payload["tools"])

    def call_tool_via_stdio(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool through the official MCP stdio ClientSession protocol."""
        payload = asyncio.run(self._stdio_session_call(tool_name=tool_name, arguments=arguments))
        return dict(payload["output"])
