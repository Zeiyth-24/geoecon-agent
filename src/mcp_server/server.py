from __future__ import annotations

from functools import lru_cache
from typing import Any

from mcp.server.mcpserver import MCPServer

from src.mcp_server.tools_impl import GeoEconToolset

mcp = MCPServer("geoecon-mcp-server")


@lru_cache(maxsize=1)
def _get_toolset() -> GeoEconToolset:
    return GeoEconToolset()


@mcp.tool()
def query_trade_agreements(
    country_a: str,
    country_b: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Query World Bank DTA, DESTA depth indices, and ToTA treaties between countries."""
    return _get_toolset().query_trade_agreements(
        country_a=country_a,
        country_b=country_b,
        limit=limit,
    )


@mcp.tool()
def query_wto_policy_stats(
    policy_category: str | None = None,
    keyword: str | None = None,
    year_from: int | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Query WTO policy document statistics and metadata from DuckDB."""
    return _get_toolset().query_wto_policy_stats(
        policy_category=policy_category,
        keyword=keyword,
        year_from=year_from,
        limit=limit,
    )


@mcp.tool()
def fetch_worldbank_macro(country_iso3: str, years: int = 10) -> dict[str, Any]:
    """Fetch live GDP, trade (% GDP), and FDI time series from the World Bank API."""
    return _get_toolset().fetch_worldbank_macro(country_iso3=country_iso3, years=years)


@mcp.tool()
def search_treaty_and_wto(
    query: str,
    source: str | None = None,
    policy_category: str | None = None,
    limit: int = 6,
) -> dict[str, Any]:
    """Search ToTA trade treaties and WTO policy documents using Qdrant Hybrid RAG."""
    return _get_toolset().search_treaty_and_wto(
        query=query,
        source=source,
        policy_category=policy_category,
        limit=limit,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
