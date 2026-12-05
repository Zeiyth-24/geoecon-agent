from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import lxml.etree as ET
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("duckdb_builder")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DUCKDB_PATH = PROCESSED_DIR / "geoecon.duckdb"

DESTA_TREATY_COLUMNS: list[str] = [
    "number",
    "base_treaty",
    "name",
    "entry_type",
    "consolidated",
    "year",
    "entryforceyear",
    "language",
    "typememb",
    "regioncon",
    "wto_listed",
    "wto_name",
]

WTO_SYMBOL_PATTERN = re.compile(
    r"\b(?:WT|G|IP|S)/(?:DS|TPR|REG|TBT|SPS|SCM|ADP|SG|AG|N|C|L|W)[A-Z0-9/\-\.]*"
)
DOC_YEAR_PATTERN = re.compile(r"\b(199[5-9]|20[0-2][0-9])\b")
HEADER_NOISE_PATTERN = re.compile(
    r"^(?:RESTRICTED|NOTIFICATION|Addendum|Corrigendum|Revision|Original:|Page:|Committee on |Council for |Dispute Settlement|Trade Policy Review|_+|\(\d{2}-\d+\))",
    re.IGNORECASE,
)


@dataclass
class TableSummary:
    table_name: str
    row_count: int
    column_count: int


def _normalize_column_name(raw_name: object) -> str:
    text = str(raw_name).strip().lower()
    text = text.replace("+", "_plus_").replace("-", "_")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def _normalize_dataframe_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed_columns: list[str] = []
    seen_counts: dict[str, int] = {}
    for raw_col in frame.columns:
        base_col = _normalize_column_name(raw_col) or "unnamed"
        occurrence = seen_counts.get(base_col, 0)
        seen_counts[base_col] = occurrence + 1
        renamed_columns.append(base_col if occurrence == 0 else f"{base_col}_{occurrence}")
    normalized = frame.copy()
    normalized.columns = renamed_columns
    return normalized


def _read_csv_flexible(csv_path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    try:
        return pd.read_csv(csv_path, encoding="utf-8", usecols=usecols, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(csv_path, encoding="cp1252", usecols=usecols, low_memory=False)


def _extract_tota_treaties_frame(xml_dir: Path) -> pd.DataFrame:
    xml_paths = sorted(xml_dir.glob("*.xml"))
    if not xml_paths:
        raise FileNotFoundError(f"No ToTA XML files found in {xml_dir}")

    records: list[dict[str, str | int]] = []
    for xml_path in xml_paths:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        meta = root.find("meta")
        body = root.find("body")

        def read_meta(tag_name: str) -> str:
            if meta is None:
                return ""
            node = meta.find(tag_name)
            return (node.text or "").strip() if node is not None else ""

        parties_nodes = meta.findall("parties/partyisocode") if meta is not None else []
        party_codes = [
            (node.text or "").strip() for node in parties_nodes if (node.text or "").strip()
        ]
        num_chapters = len(body.findall("chapter")) if body is not None else 0
        num_articles = len(body.findall(".//article")) if body is not None else 0

        records.append(
            {
                "treaty_id": read_meta("treaty_identifier") or xml_path.stem,
                "wto_rta_id": read_meta("wto_rta_id"),
                "name": read_meta("name"),
                "treaty_type": read_meta("type"),
                "status": read_meta("status"),
                "composition": read_meta("composition"),
                "region": read_meta("region"),
                "date_signed": read_meta("date_signed"),
                "date_into_force": read_meta("date_into_force"),
                "parties_iso": ",".join(party_codes),
                "num_chapters": num_chapters,
                "num_articles": num_articles,
                "xml_filename": xml_path.name,
            }
        )

    return pd.DataFrame(records)


def _extract_wto_symbol(filepath: str, document_text: str) -> str:
    match = WTO_SYMBOL_PATTERN.search(document_text[:250])
    if match:
        return match.group(0)
    return Path(filepath).stem


def _extract_doc_year(filepath: str, document_text: str) -> int | None:
    match = DOC_YEAR_PATTERN.search(document_text[:300]) or DOC_YEAR_PATTERN.search(filepath)
    if match:
        return int(match.group(1))
    return None


def _extract_title_snippet(document_text: str, wto_symbol: str) -> str:
    for raw_line in document_text[:1500].splitlines():
        cleaned = " ".join(raw_line.split()).strip()
        if len(cleaned) < 8:
            continue
        if cleaned == wto_symbol or HEADER_NOISE_PATTERN.search(cleaned):
            continue
        return cleaned[:200]
    return wto_symbol[:200]


def _build_wto_meta_frame(parquet_path: Path) -> pd.DataFrame:
    wto_frame = pd.read_parquet(parquet_path)
    meta_records: list[dict[str, str | int | None]] = []

    for row in wto_frame.itertuples(index=False):
        filepath = str(row.filepath)
        document_text = str(row.text)
        wto_symbol = _extract_wto_symbol(filepath, document_text)
        doc_year = _extract_doc_year(filepath, document_text)
        title_snippet = _extract_title_snippet(document_text, wto_symbol)
        meta_records.append(
            {
                "file_id": str(row.file_id),
                "filepath": filepath,
                "policy_category": str(row.policy_category),
                "word_count": int(row.word_count),
                "character_count": int(row.character_count),
                "wto_symbol": wto_symbol,
                "doc_year": doc_year,
                "title_snippet": title_snippet,
            }
        )

    meta_frame = pd.DataFrame(meta_records)
    meta_frame["doc_year"] = pd.array(meta_frame["doc_year"], dtype="Int64")
    return meta_frame


def _register_dataframe_table(
    connection: duckdb.DuckDBPyConnection,
    table_name: str,
    frame: pd.DataFrame,
) -> TableSummary:
    view_name = f"stg_{table_name}"
    connection.register(view_name, frame)
    connection.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM {view_name}").fetchall()
    connection.unregister(view_name)
    row_count = connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchall()[0][0]
    summary = TableSummary(
        table_name=table_name,
        row_count=int(row_count),
        column_count=len(frame.columns),
    )
    logger.info(
        "Created table %-22s | rows=%7d | cols=%3d",
        summary.table_name,
        summary.row_count,
        summary.column_count,
    )
    return summary


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if DUCKDB_PATH.exists():
        DUCKDB_PATH.unlink()

    logger.info("Reading ToTA XML treaties...")
    tota_frame = _extract_tota_treaties_frame(RAW_DIR / "tota" / "xml")

    logger.info("Reading World Bank DTA workbook...")
    dta_workbook = RAW_DIR / "worldbank_dta" / "dta_1_0_horizontal_content_v2.xlsx"
    dta_sheets = pd.read_excel(
        dta_workbook,
        sheet_name=["Agreements", "WTO+ AC", "WTO-X AC", "Bilateral Information"],
        engine="openpyxl",
    )

    wb_agreements = _normalize_dataframe_columns(dta_sheets["Agreements"])
    wb_wto_plus = _normalize_dataframe_columns(dta_sheets["WTO+ AC"])
    wb_wto_x = _normalize_dataframe_columns(dta_sheets["WTO-X AC"])
    wb_bilateral = _normalize_dataframe_columns(dta_sheets["Bilateral Information"])

    logger.info("Reading DESTA CSV tables...")
    desta_dir = RAW_DIR / "desta"
    desta_treaties = _normalize_dataframe_columns(
        _read_csv_flexible(
            desta_dir / "desta_list_of_treaties_02_03.csv",
            usecols=DESTA_TREATY_COLUMNS,
        )
    )
    desta_indices = _normalize_dataframe_columns(
        _read_csv_flexible(desta_dir / "desta_indices_version_02_03.csv")
    )
    desta_dyads = _normalize_dataframe_columns(
        _read_csv_flexible(desta_dir / "desta_list_of_treaties_02_03_dyads.csv")
    )

    logger.info("Reading curated WTO metadata...")
    wto_meta = _build_wto_meta_frame(RAW_DIR / "wto_text" / "wto_curated_en.parquet")

    tables_to_load: dict[str, pd.DataFrame] = {
        "tota_treaties": tota_frame,
        "wb_dta_agreements": wb_agreements,
        "wb_dta_wto_plus_ac": wb_wto_plus,
        "wb_dta_wto_x_ac": wb_wto_x,
        "wb_dta_bilateral": wb_bilateral,
        "desta_treaties": desta_treaties,
        "desta_indices": desta_indices,
        "desta_dyads": desta_dyads,
        "wto_documents_meta": wto_meta,
    }

    summaries: list[TableSummary] = []
    with duckdb.connect(str(DUCKDB_PATH)) as connection:
        for table_name, table_frame in tables_to_load.items():
            summaries.append(_register_dataframe_table(connection, table_name, table_frame))

    db_size_mb = round(DUCKDB_PATH.stat().st_size / (1024 * 1024), 2)
    manifest_payload = {
        "duckdb_path": str(DUCKDB_PATH.relative_to(PROJECT_ROOT)),
        "size_mb": db_size_mb,
        "tables": [asdict(item) for item in summaries],
    }
    manifest_path = PROCESSED_DIR / "duckdb_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    logger.info("Built DuckDB database (%s MB) and manifest at %s", db_size_mb, manifest_path)


if __name__ == "__main__":
    main()
