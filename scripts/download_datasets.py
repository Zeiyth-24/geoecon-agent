from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
import pandas as pd
from datasets import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("dataset_downloader")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

TOTA_REPO_URL = "https://github.com/mappingtreaties/tota.git"
WORLDBANK_DTA_URL = (
    "https://datacatalogfiles.worldbank.org/ddh-published/0065624/DR0093615/"
    "DTA%201.0%20-%20Horizontal%20Content%20(v2).xlsx"
)
DESTA_FILES: dict[str, str] = {
    "desta_list_of_treaties_02_03.csv": (
        "https://www.designoftradeagreements.org/media/filer_public/5e/11/"
        "5e11943b-8871-4e8b-bcb2-8188aa83969c/desta_list_of_treaties_02_03.csv"
    ),
    "desta_version_02_03.csv": (
        "https://www.designoftradeagreements.org/media/filer_public/53/af/"
        "53af422c-29b0-48f9-bf1c-3537f5c028d4/desta_version_02_03.csv"
    ),
    "desta_indices_version_02_03.csv": (
        "https://www.designoftradeagreements.org/media/filer_public/0c/64/"
        "0c64ec71-5728-409f-91d8-64c324bf4400/desta_indices_version_02_03.csv"
    ),
    "desta_list_of_treaties_02_03_dyads.csv": (
        "https://www.designoftradeagreements.org/media/filer_public/6a/45/"
        "6a454835-eef1-44c4-8af2-5557a9552167/desta_list_of_treaties_02_03_dyads.csv"
    ),
}

WTO_CATEGORY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("DS", re.compile(r"\bWT/DS\b|WT_DS|DS\d+", re.IGNORECASE)),
    ("TPR", re.compile(r"\bWT/TPR\b|WT_TPR|TPR", re.IGNORECASE)),
    ("RTA", re.compile(r"\bWT/REG\b|WT_REG|\bRTA\b", re.IGNORECASE)),
    ("TBT", re.compile(r"\bG/TBT\b|G_TBT|_TBT_", re.IGNORECASE)),
    ("SPS", re.compile(r"\bG/SPS\b|G_SPS|_SPS_", re.IGNORECASE)),
    ("SCM", re.compile(r"\bG/SCM\b|G_SCM|_SCM_", re.IGNORECASE)),
    ("ADP", re.compile(r"\bG/ADP\b|G_ADP|_ADP_", re.IGNORECASE)),
    ("SG", re.compile(r"\bG/SG\b|G_SG|_SG_", re.IGNORECASE)),
    ("AG", re.compile(r"\bG/AG\b|G_AG|_AG_", re.IGNORECASE)),
    ("IP", re.compile(r"\bIP/[NCW]\b|q_IP_", re.IGNORECASE)),
    ("SVC", re.compile(r"\bS/[LCWN]\b|q_S_", re.IGNORECASE)),
]


@dataclass
class DatasetArtifact:
    name: str
    path: str
    size_mb: float
    record_count: int
    details: dict[str, int] = field(default_factory=dict)


def _compute_size_mb(target_path: Path) -> float:
    if target_path.is_file():
        return round(target_path.stat().st_size / (1024 * 1024), 2)
    total_bytes = sum(
        child.stat().st_size for child in target_path.rglob("*") if child.is_file()
    )
    return round(total_bytes / (1024 * 1024), 2)


def _stream_file(client: httpx.Client, url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination.with_suffix(f"{destination.suffix}.part")
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with partial_path.open("wb") as output_handle:
                for chunk in response.iter_bytes(chunk_size=65536):
                    output_handle.write(chunk)
        partial_path.replace(destination)
    except (httpx.HTTPError, OSError):
        if partial_path.exists():
            partial_path.unlink()
        raise


def download_tota_corpus(target_dir: Path) -> DatasetArtifact:
    xml_dir = target_dir / "xml"
    if not (xml_dir.exists() and any(xml_dir.glob("*.xml"))):
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Cloning ToTA repository into %s", target_dir)
        subprocess.run(
            ["git", "clone", "--depth", "1", TOTA_REPO_URL, str(target_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        nested_git = target_dir / ".git"
        if nested_git.exists():
            shutil.rmtree(nested_git)
    else:
        logger.info("Skipping ToTA clone; XML files already exist at %s", xml_dir)

    xml_files = list(xml_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML treaty files found under {xml_dir}")

    return DatasetArtifact(
        name="tota_corpus",
        path=str(target_dir.relative_to(PROJECT_ROOT)),
        size_mb=_compute_size_mb(target_dir),
        record_count=len(xml_files),
    )


def download_worldbank_dta(target_dir: Path) -> DatasetArtifact:
    target_dir.mkdir(parents=True, exist_ok=True)
    workbook_path = target_dir / "dta_1_0_horizontal_content_v2.xlsx"

    if not (workbook_path.exists() and workbook_path.stat().st_size > 0):
        logger.info("Downloading World Bank DTA workbook to %s", workbook_path)
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            _stream_file(client, WORLDBANK_DTA_URL, workbook_path)
    else:
        logger.info("Skipping World Bank DTA; file exists at %s", workbook_path)

    sheets_by_name = pd.read_excel(workbook_path, sheet_name=None, engine="openpyxl")
    sheet_row_counts: dict[str, int] = {}
    primary_rows = 0
    for sheet_name, sheet_frame in sheets_by_name.items():
        sheet_row_counts[str(sheet_name)] = len(sheet_frame)
        primary_rows = max(primary_rows, len(sheet_frame))

    return DatasetArtifact(
        name="worldbank_dta",
        path=str(workbook_path.relative_to(PROJECT_ROOT)),
        size_mb=_compute_size_mb(workbook_path),
        record_count=primary_rows,
        details=sheet_row_counts,
    )


def _read_csv_flexible(csv_path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(csv_path, encoding="cp1252", low_memory=False)


def download_desta_tables(target_dir: Path) -> DatasetArtifact:
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_row_counts: dict[str, int] = {}

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        for filename, source_url in DESTA_FILES.items():
            csv_path = target_dir / filename
            if not (csv_path.exists() and csv_path.stat().st_size > 0):
                logger.info("Downloading DESTA table %s", filename)
                _stream_file(client, source_url, csv_path)
            else:
                logger.info("Skipping DESTA table %s; already present", filename)

            table_frame = _read_csv_flexible(csv_path)
            csv_row_counts[filename] = len(table_frame)

    return DatasetArtifact(
        name="desta_tables",
        path=str(target_dir.relative_to(PROJECT_ROOT)),
        size_mb=_compute_size_mb(target_dir),
        record_count=sum(csv_row_counts.values()),
        details=csv_row_counts,
    )


def _parse_int_metric(raw_value: object) -> int:
    try:
        return int(str(raw_value).strip())
    except (ValueError, TypeError):
        return 0


def _classify_wto_document(filepath: str, document_text: str) -> str | None:
    header_snippet = document_text[:300]
    for category, pattern in WTO_CATEGORY_PATTERNS:
        if pattern.search(filepath) or pattern.search(header_snippet):
            return category
    return None


def _is_english_wto_filename(filepath: str) -> bool:
    basename = Path(filepath).name.lower()
    return basename.startswith("q_") or basename.endswith("_e.pdf")


def download_curated_wto_text(
    target_dir: Path,
    max_per_category: int = 2000,
    max_rows_scanned: int = 150000,
) -> DatasetArtifact:
    target_dir.mkdir(parents=True, exist_ok=True)
    output_parquet = target_dir / "wto_curated_en.parquet"

    if output_parquet.exists() and output_parquet.stat().st_size > 0:
        logger.info("Skipping WTO-Text streaming; curated parquet exists at %s", output_parquet)
        existing_frame = pd.read_parquet(output_parquet)
        category_counts = {
            str(cat): int(count)
            for cat, count in existing_frame["policy_category"].value_counts().items()
        }
        return DatasetArtifact(
            name="wto_curated_en",
            path=str(output_parquet.relative_to(PROJECT_ROOT)),
            size_mb=_compute_size_mb(output_parquet),
            record_count=len(existing_frame),
            details=category_counts,
        )

    logger.info(
        "Streaming PleIAs/WTO-Text (max_per_category=%d, max_rows_scanned=%d)",
        max_per_category,
        max_rows_scanned,
    )
    wto_stream = load_dataset("PleIAs/WTO-Text", split="train", streaming=True)

    category_counts: dict[str, int] = {cat: 0 for cat, _ in WTO_CATEGORY_PATTERNS}
    seen_file_ids: set[str] = set()
    curated_records: list[dict[str, str | int]] = []

    for scanned_count, row in enumerate(wto_stream, start=1):
        if scanned_count > max_rows_scanned:
            logger.info("Reached max_rows_scanned=%d; stopping stream", max_rows_scanned)
            break

        if scanned_count % 10000 == 0:
            logger.info(
                "Scanned %d rows | Collected %d curated docs",
                scanned_count,
                len(curated_records),
            )

        filepath = str(row.get("filepath") or "")
        if not _is_english_wto_filename(filepath):
            continue

        word_count = _parse_int_metric(row.get("word_count"))
        if not (150 <= word_count <= 15000):
            continue

        document_text = str(row.get("text") or "")
        policy_category = _classify_wto_document(filepath, document_text)
        if policy_category is None:
            continue

        if category_counts[policy_category] >= max_per_category:
            continue

        file_id = str(row.get("file_id") or filepath)
        if file_id in seen_file_ids:
            continue

        seen_file_ids.add(file_id)
        category_counts[policy_category] += 1
        curated_records.append(
            {
                "file_id": file_id,
                "filepath": filepath,
                "policy_category": policy_category,
                "word_count": word_count,
                "character_count": _parse_int_metric(row.get("character_count")),
                "text": document_text,
            }
        )

        if all(count >= max_per_category for count in category_counts.values()):
            logger.info("All WTO categories reached max_per_category=%d", max_per_category)
            break

    curated_frame = pd.DataFrame(curated_records)
    curated_frame.to_parquet(output_parquet, index=False, compression="zstd")
    logger.info("Saved %d curated WTO documents to %s", len(curated_frame), output_parquet)

    non_zero_counts = {cat: count for cat, count in category_counts.items() if count > 0}
    return DatasetArtifact(
        name="wto_curated_en",
        path=str(output_parquet.relative_to(PROJECT_ROOT)),
        size_mb=_compute_size_mb(output_parquet),
        record_count=len(curated_frame),
        details=non_zero_counts,
    )


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = [
        download_tota_corpus(RAW_DIR / "tota"),
        download_worldbank_dta(RAW_DIR / "worldbank_dta"),
        download_desta_tables(RAW_DIR / "desta"),
        download_curated_wto_text(RAW_DIR / "wto_text"),
    ]

    manifest_payload = {
        "total_size_mb": round(sum(item.size_mb for item in artifacts), 2),
        "artifacts": [asdict(item) for item in artifacts],
    }
    manifest_path = RAW_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    logger.info("Wrote dataset manifest to %s", manifest_path)


if __name__ == "__main__":
    main()
