from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import duckdb
import httpx

from src.config import AppSettings, get_settings
from src.rag.hybrid_retriever import HybridQdrantRetriever

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CountryProfile:
    """Canonical country identifiers across DuckDB tables and World Bank API."""

    display_name: str
    wb_iso3: str
    dta_iso3_list: tuple[str, ...]
    name_patterns: tuple[str, ...]


COUNTRY_ALIASES: dict[str, CountryProfile] = {
    "indonesia": CountryProfile("Indonesia", "IDN", ("IDN",), ("Indonesia",)),
    "idn": CountryProfile("Indonesia", "IDN", ("IDN",), ("Indonesia",)),
    "japan": CountryProfile("Japan", "JPN", ("JPN",), ("Japan",)),
    "jpn": CountryProfile("Japan", "JPN", ("JPN",), ("Japan",)),
    "china": CountryProfile("China", "CHN", ("CHN",), ("China",)),
    "chn": CountryProfile("China", "CHN", ("CHN",), ("China",)),
    "united states": CountryProfile("United States", "USA", ("USA",), ("United States", "USA")),
    "usa": CountryProfile("United States", "USA", ("USA",), ("United States", "USA")),
    "us": CountryProfile("United States", "USA", ("USA",), ("United States", "USA")),
    "european union": CountryProfile(
        "European Union",
        "EUU",
        ("DEU", "FRA", "NLD", "ITA", "ESP", "EUR", "EEC"),
        ("European Union", "EU -", "EC -", "EU ", "EC "),
    ),
    "eu": CountryProfile(
        "European Union",
        "EUU",
        ("DEU", "FRA", "NLD", "ITA", "ESP", "EUR", "EEC"),
        ("European Union", "EU -", "EC -", "EU ", "EC "),
    ),
    "uni eropa": CountryProfile(
        "European Union",
        "EUU",
        ("DEU", "FRA", "NLD", "ITA", "ESP", "EUR", "EEC"),
        ("European Union", "EU -", "EC -", "EU ", "EC "),
    ),
    "euu": CountryProfile(
        "European Union",
        "EUU",
        ("DEU", "FRA", "NLD", "ITA", "ESP", "EUR", "EEC"),
        ("European Union", "EU -", "EC -", "EU ", "EC "),
    ),
    "india": CountryProfile("India", "IND", ("IND",), ("India",)),
    "ind": CountryProfile("India", "IND", ("IND",), ("India",)),
    "singapore": CountryProfile("Singapore", "SGP", ("SGP",), ("Singapore",)),
    "sgp": CountryProfile("Singapore", "SGP", ("SGP",), ("Singapore",)),
    "malaysia": CountryProfile("Malaysia", "MYS", ("MYS",), ("Malaysia",)),
    "mys": CountryProfile("Malaysia", "MYS", ("MYS",), ("Malaysia",)),
    "south korea": CountryProfile("South Korea", "KOR", ("KOR",), ("Korea",)),
    "korea": CountryProfile("South Korea", "KOR", ("KOR",), ("Korea",)),
    "kor": CountryProfile("South Korea", "KOR", ("KOR",), ("Korea",)),
    "australia": CountryProfile("Australia", "AUS", ("AUS",), ("Australia",)),
    "aus": CountryProfile("Australia", "AUS", ("AUS",), ("Australia",)),
    "vietnam": CountryProfile("Vietnam", "VNM", ("VNM",), ("Viet Nam", "Vietnam")),
    "vnm": CountryProfile("Vietnam", "VNM", ("VNM",), ("Viet Nam", "Vietnam")),
    "thailand": CountryProfile("Thailand", "THA", ("THA",), ("Thailand",)),
    "tha": CountryProfile("Thailand", "THA", ("THA",), ("Thailand",)),
    "united kingdom": CountryProfile("United Kingdom", "GBR", ("GBR",), ("United Kingdom", "UK")),
    "uk": CountryProfile("United Kingdom", "GBR", ("GBR",), ("United Kingdom", "UK")),
    "gbr": CountryProfile("United Kingdom", "GBR", ("GBR",), ("United Kingdom", "UK")),
    "brazil": CountryProfile("Brazil", "BRA", ("BRA",), ("Brazil",)),
    "bra": CountryProfile("Brazil", "BRA", ("BRA",), ("Brazil",)),
    "germany": CountryProfile("Germany", "DEU", ("DEU",), ("Germany",)),
    "deu": CountryProfile("Germany", "DEU", ("DEU",), ("Germany",)),
    "canada": CountryProfile("Canada", "CAN", ("CAN",), ("Canada",)),
    "can": CountryProfile("Canada", "CAN", ("CAN",), ("Canada",)),
}

WORLDBANK_INDICATORS: dict[str, tuple[str, str]] = {
    "NY.GDP.MKTP.CD": ("GDP (current US$)", "USD"),
    "NY.GDP.MKTP.KD.ZG": ("GDP growth (annual %)", "%"),
    "NE.EXP.GNFS.ZS": ("Exports of goods & services (% of GDP)", "% of GDP"),
    "NE.IMP.GNFS.ZS": ("Imports of goods & services (% of GDP)", "% of GDP"),
    "BX.KLT.DINV.WD.GD.ZS": ("Foreign direct investment, net inflows (% of GDP)", "% of GDP"),
}

WTO_PLUS_CLAUSE_COLS: tuple[str, ...] = (
    "ftaindustrial",
    "ftaagriculture",
    "customs",
    "exporttaxes",
    "sps",
    "tbt",
    "ste",
    "ad",
    "cvm",
    "stateaid",
    "publicprocurement",
    "trims",
    "gats",
    "trips",
)

WTO_X_HIGHLIGHT_COLS: tuple[str, ...] = (
    "anticorruption",
    "competitionpolicy",
    "environmentallaws",
    "ipr",
    "investment",
    "labourmarketregulation",
    "movementofcapital",
    "consumerprotection",
    "dataprotection",
)


def resolve_country(country_input: str) -> CountryProfile:
    """Resolve country name or ISO code into canonical identifiers."""
    normalized = " ".join(country_input.strip().lower().split())
    if normalized in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[normalized]
    upper_code = country_input.strip().upper()
    if len(upper_code) == 3 and upper_code.isalpha():
        return CountryProfile(upper_code, upper_code, (upper_code,), (country_input.strip(),))
    title_name = country_input.strip()
    return CountryProfile(title_name, title_name[:3].upper(), (title_name[:3].upper(),), (title_name,))


class GeoEconToolset:
    """Unified analytical tools backed by DuckDB, World Bank API, and Qdrant RAG."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        retriever: HybridQdrantRetriever | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retriever = retriever or HybridQdrantRetriever(self._settings)
        self._wb_cache: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
        self._wb_cache_lock = threading.Lock()
        self._wb_ttl_seconds = 1800.0

    def _connect_duckdb(self) -> duckdb.DuckDBPyConnection:
        if not self._settings.duckdb_path.exists():
            raise FileNotFoundError(f"DuckDB database not found at {self._settings.duckdb_path}")
        return duckdb.connect(str(self._settings.duckdb_path), read_only=True)

    def query_trade_agreements(
        self,
        country_a: str,
        country_b: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Query bilateral/regional trade agreements, WTO+/WTO-X coverage, and DESTA depth."""
        profile_a = resolve_country(country_a)
        profile_b = resolve_country(country_b) if country_b and country_b.strip() else None

        with self._connect_duckdb() as conn:
            # 1. World Bank DTA bilateral & clause coverage
            if profile_b is not None:
                wb_sql = """
                    WITH bilateral_agreements AS (
                        SELECT
                            b.wbid,
                            b.rta_name,
                            b.type,
                            b.entry,
                            MIN(CAST(b.year AS INTEGER)) AS first_year,
                            MAX(CAST(b.year AS INTEGER)) AS latest_year
                        FROM wb_dta_bilateral b
                        WHERE (
                            b.iso1 = ANY(?) AND b.iso2 = ANY(?)
                        ) OR (
                            b.iso2 = ANY(?) AND b.iso1 = ANY(?)
                        )
                        GROUP BY b.wbid, b.rta_name, b.type, b.entry
                    )
                    SELECT
                        ba.wbid,
                        ba.rta_name,
                        ba.type,
                        ba.entry,
                        ba.first_year,
                        ba.latest_year,
                        wp.*,
                        wx.*
                    FROM bilateral_agreements ba
                    LEFT JOIN wb_dta_wto_plus_ac wp ON CAST(ba.wbid AS INTEGER) = CAST(wp.wbid AS INTEGER)
                    LEFT JOIN wb_dta_wto_x_ac wx ON CAST(ba.wbid AS INTEGER) = CAST(wx.wbid AS INTEGER)
                    ORDER BY ba.latest_year DESC
                    LIMIT ?
                """
                wb_params: list[Any] = [
                    list(profile_a.dta_iso3_list),
                    list(profile_b.dta_iso3_list),
                    list(profile_a.dta_iso3_list),
                    list(profile_b.dta_iso3_list),
                    limit,
                ]
            else:
                wb_sql = """
                    WITH country_agreements AS (
                        SELECT
                            b.wbid,
                            b.rta_name,
                            b.type,
                            b.entry,
                            MIN(CAST(b.year AS INTEGER)) AS first_year,
                            MAX(CAST(b.year AS INTEGER)) AS latest_year
                        FROM wb_dta_bilateral b
                        WHERE b.iso1 = ANY(?)
                        GROUP BY b.wbid, b.rta_name, b.type, b.entry
                    )
                    SELECT
                        ca.wbid,
                        ca.rta_name,
                        ca.type,
                        ca.entry,
                        ca.first_year,
                        ca.latest_year,
                        wp.*,
                        wx.*
                    FROM country_agreements ca
                    LEFT JOIN wb_dta_wto_plus_ac wp ON CAST(ca.wbid AS INTEGER) = CAST(wp.wbid AS INTEGER)
                    LEFT JOIN wb_dta_wto_x_ac wx ON CAST(ca.wbid AS INTEGER) = CAST(wx.wbid AS INTEGER)
                    ORDER BY ca.latest_year DESC
                    LIMIT ?
                """
                wb_params = [list(profile_a.dta_iso3_list), limit]

            wb_cursor = conn.execute(wb_sql, wb_params)
            wb_cols = [desc[0] for desc in wb_cursor.description]
            wb_rows = wb_cursor.fetchall()

            wb_agreements: list[dict[str, Any]] = []
            for raw_row in wb_rows:
                row_map = dict(zip(wb_cols, raw_row))
                covered_wto_plus = [
                    col for col in WTO_PLUS_CLAUSE_COLS if row_map.get(col) in (1, 1.0, True)
                ]
                covered_wto_x = [
                    col for col in WTO_X_HIGHLIGHT_COLS if row_map.get(col) in (1, 1.0, True)
                ]
                wb_agreements.append(
                    {
                        "wbid": row_map.get("wbid"),
                        "rta_name": row_map.get("rta_name"),
                        "type": row_map.get("type"),
                        "entry_year": row_map.get("entry"),
                        "first_year": row_map.get("first_year"),
                        "latest_year": row_map.get("latest_year"),
                        "wto_plus_count": len(covered_wto_plus),
                        "wto_plus_clauses": covered_wto_plus,
                        "wto_x_highlights": covered_wto_x,
                    }
                )

            # 2. DESTA treaties & depth index
            if profile_b is not None:
                desta_sql = """
                    SELECT DISTINCT
                        d.name,
                        d.year,
                        d.entryforceyear,
                        d.entry_type,
                        idx.depth_index,
                        idx.depth_rasch,
                        idx.full_fta,
                        idx.standards,
                        idx.investments,
                        idx.services,
                        idx.iprs,
                        idx.enforce
                    FROM desta_dyads d
                    LEFT JOIN desta_indices idx ON CAST(d.number AS VARCHAR) = CAST(idx.number AS VARCHAR)
                    WHERE (
                        list_bool_or([d.country1 ILIKE p FOR p IN ?]) AND list_bool_or([d.country2 ILIKE p FOR p IN ?])
                    ) OR (
                        list_bool_or([d.country2 ILIKE p FOR p IN ?]) AND list_bool_or([d.country1 ILIKE p FOR p IN ?])
                    )
                    ORDER BY d.year DESC
                    LIMIT ?
                """
                patterns_a = [f"%{pat}%" for pat in profile_a.name_patterns]
                patterns_b = [f"%{pat}%" for pat in profile_b.name_patterns]
                desta_rows = conn.execute(
                    desta_sql, [patterns_a, patterns_b, patterns_a, patterns_b, limit]
                ).fetchall()
            else:
                desta_sql = """
                    SELECT DISTINCT
                        d.name,
                        d.year,
                        d.entryforceyear,
                        d.entry_type,
                        idx.depth_index,
                        idx.depth_rasch,
                        idx.full_fta,
                        idx.standards,
                        idx.investments,
                        idx.services,
                        idx.iprs,
                        idx.enforce
                    FROM desta_dyads d
                    LEFT JOIN desta_indices idx ON CAST(d.number AS VARCHAR) = CAST(idx.number AS VARCHAR)
                    WHERE list_bool_or([d.country1 ILIKE p FOR p IN ?])
                    ORDER BY d.year DESC
                    LIMIT ?
                """
                patterns_a = [f"%{pat}%" for pat in profile_a.name_patterns]
                desta_rows = conn.execute(desta_sql, [patterns_a, limit]).fetchall()

            desta_records = [
                {
                    "name": row[0],
                    "year": row[1],
                    "entry_force_year": row[2],
                    "entry_type": row[3],
                    "depth_index": row[4],
                    "depth_rasch": round(float(row[5]), 3) if row[5] is not None else None,
                    "full_fta": row[6],
                    "standards": row[7],
                    "investments": row[8],
                    "services": row[9],
                    "iprs": row[10],
                    "enforce": row[11],
                }
                for row in desta_rows
            ]

            # 3. ToTA full-text treaties available in RAG
            if profile_b is not None:
                tota_sql = """
                    SELECT treaty_id, name, treaty_type, status, date_into_force, parties_iso, num_articles
                    FROM tota_treaties
                    WHERE (
                        list_bool_or([parties_iso LIKE '%' || iso || '%' FOR iso IN ?])
                        AND (
                            list_bool_or([parties_iso LIKE '%' || iso || '%' FOR iso IN ?])
                            OR list_bool_or([name ILIKE '%' || pat || '%' FOR pat IN ?])
                        )
                    )
                    ORDER BY date_into_force DESC
                    LIMIT ?
                """
                tota_rows = conn.execute(
                    tota_sql,
                    [
                        list(profile_a.dta_iso3_list),
                        list(profile_b.dta_iso3_list),
                        list(profile_b.name_patterns),
                        limit,
                    ],
                ).fetchall()
            else:
                tota_sql = """
                    SELECT treaty_id, name, treaty_type, status, date_into_force, parties_iso, num_articles
                    FROM tota_treaties
                    WHERE list_bool_or([parties_iso LIKE '%' || iso || '%' FOR iso IN ?])
                    ORDER BY date_into_force DESC
                    LIMIT ?
                """
                tota_rows = conn.execute(
                    tota_sql, [list(profile_a.dta_iso3_list), limit]
                ).fetchall()

            tota_records = [
                {
                    "treaty_id": row[0],
                    "name": row[1],
                    "treaty_type": row[2],
                    "status": row[3],
                    "date_into_force": row[4],
                    "parties_iso": row[5],
                    "num_articles": row[6],
                }
                for row in tota_rows
            ]

        return {
            "country_a": profile_a.display_name,
            "country_b": profile_b.display_name if profile_b else None,
            "worldbank_dta_agreements": wb_agreements,
            "desta_depth_records": desta_records,
            "tota_fulltext_treaties": tota_records,
        }

    def query_wto_policy_stats(
        self,
        policy_category: str | None = None,
        keyword: str | None = None,
        year_from: int | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Query WTO curated corpus statistics and matching document metadata in DuckDB."""
        where_clauses: list[str] = ["1 = 1"]
        params: list[Any] = []

        if policy_category and policy_category.strip():
            where_clauses.append("policy_category = ?")
            params.append(policy_category.strip().upper())
        if keyword and keyword.strip():
            where_clauses.append("(title_snippet ILIKE ? OR wto_symbol ILIKE ?)")
            like_kw = f"%{keyword.strip()}%"
            params.extend([like_kw, like_kw])
        if year_from is not None:
            where_clauses.append("doc_year >= ?")
            params.append(int(year_from))

        where_sql = " AND ".join(where_clauses)
        with self._connect_duckdb() as conn:
            counts_rows = conn.execute(
                f"""
                SELECT policy_category, COUNT(*) AS doc_count, MIN(doc_year) AS min_year, MAX(doc_year) AS max_year
                FROM wto_documents_meta
                WHERE {where_sql}
                GROUP BY policy_category
                ORDER BY doc_count DESC
                """,
                params,
            ).fetchall()

            sample_rows = conn.execute(
                f"""
                SELECT wto_symbol, policy_category, doc_year, word_count, title_snippet
                FROM wto_documents_meta
                WHERE {where_sql}
                ORDER BY doc_year DESC NULLS LAST, word_count DESC
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()

        return {
            "filters": {
                "policy_category": policy_category,
                "keyword": keyword,
                "year_from": year_from,
            },
            "category_breakdown": [
                {
                    "policy_category": row[0],
                    "doc_count": int(row[1]),
                    "min_year": int(row[2]) if row[2] is not None else None,
                    "max_year": int(row[3]) if row[3] is not None else None,
                }
                for row in counts_rows
            ],
            "matching_documents": [
                {
                    "wto_symbol": row[0],
                    "policy_category": row[1],
                    "doc_year": int(row[2]) if row[2] is not None else None,
                    "word_count": int(row[3]),
                    "title_snippet": row[4],
                }
                for row in sample_rows
            ],
        }

    def fetch_worldbank_macro(self, country_iso3: str, years: int = 10) -> dict[str, Any]:
        """Fetch live macroeconomic and trade indicators from the World Bank v2 API."""
        profile = resolve_country(country_iso3)
        iso3 = profile.wb_iso3
        cache_key = (iso3, years)
        now = time.monotonic()

        with self._wb_cache_lock:
            cached_entry = self._wb_cache.get(cache_key)
            if cached_entry and (now - cached_entry[0]) < self._wb_ttl_seconds:
                return cached_entry[1]

        indicator_results: dict[str, Any] = {}
        with httpx.Client(timeout=15.0) as client:
            for code, (label, unit) in WORLDBANK_INDICATORS.items():
                url = (
                    f"https://api.worldbank.org/v2/country/{iso3}/indicator/{code}"
                    f"?format=json&mrv={int(years)}"
                )
                try:
                    response = client.get(url)
                    response.raise_for_status()
                    payload = response.json()
                    observations = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
                    series = [
                        {"year": int(item["date"]), "value": round(float(item["value"]), 3)}
                        for item in (observations or [])
                        if item.get("value") is not None and item.get("date") is not None
                    ]
                    series.sort(key=lambda point: point["year"])
                    latest = series[-1] if series else None
                    indicator_results[code] = {
                        "label": label,
                        "unit": unit,
                        "latest": latest,
                        "series": series,
                    }
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                    logger.warning("World Bank API failed for %s/%s: %s", iso3, code, exc)
                    indicator_results[code] = {
                        "label": label,
                        "unit": unit,
                        "latest": None,
                        "series": [],
                        "error": str(exc),
                    }

        macro_payload = {
            "country": profile.display_name,
            "iso3": iso3,
            "indicators": indicator_results,
        }
        with self._wb_cache_lock:
            self._wb_cache[cache_key] = (now, macro_payload)
        return macro_payload

    def search_treaty_and_wto(
        self,
        query: str,
        source: str | None = None,
        policy_category: str | None = None,
        limit: int = 6,
    ) -> dict[str, Any]:
        """Run Hybrid Dense+BM25 RAG search across ToTA treaties and WTO documents."""
        citations = self._retriever.search(
            query=query,
            limit=limit,
            source=source,
            policy_category=policy_category,
        )
        return {
            "query": query,
            "count": len(citations),
            "citations": [item.to_dict() for item in citations],
        }
