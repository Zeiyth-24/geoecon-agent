from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import lxml.etree as ET
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("rag_lora_prep")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAG_PARQUET_PATH = PROCESSED_DIR / "rag_chunks.parquet"
LORA_DIR = PROCESSED_DIR / "lora"

WTO_SYMBOL_PATTERN = re.compile(
    r"\b(?:WT|G|IP|S)/(?:DS|TPR|REG|TBT|SPS|SCM|ADP|SG|AG|N|C|L|W|GC|MIN)[A-Z0-9/\-\.]*"
)
WTO_PREFIX_PATTERN = re.compile(
    r"\b(?:G/TBT|G/SPS|G/SCM|G/ADP|G/SG|G/AG|WT/DS|WT/TPR|WT/REG)\b",
    re.IGNORECASE,
)
DOC_YEAR_PATTERN = re.compile(r"\b(199[5-9]|20[0-2][0-9])\b")
SEPARATOR_LINE_PATTERN = re.compile(r"^_{5,}$")
COMMITTEE_HEADER_PATTERN = re.compile(
    r"(?:"
    r"Committee\s+on\s+Technical\s+Barriers\s+to\s+Trade"
    r"|Committee\s+on\s+Sanitary\s+and\s+Phytosanitary\s+Measures"
    r"|Committee\s+on\s+Subsidies\s+and\s+Countervailing\s+Measures"
    r"|Committee\s+on\s+Anti\s*-\s*Dumping\s+Practices"
    r"|Committee\s+on\s+Safeguards"
    r"|Committee\s+on\s+Agriculture"
    r"|Council\s+for\s+Trade\s*-\s*Related\s+Aspects\s+of\s+Intellectual\s+Property\s+Rights"
    r"|Council\s+for\s+Trade\s+in\s+Services"
    r"|Dispute\s+Settlement\s+Body"
    r"|Trade\s+Policy\s+Review\s+Body"
    r"|Committee\s+on\s+Regional\s+Trade\s+Agreements"
    r"|Original:\s*(?:English|French|Spanish)(?:/[a-zA-Z\s/]+)?"
    r"|Page:\s*\d+\s*/\s*\d+"
    r")",
    re.IGNORECASE,
)

WTO_TAXONOMY: dict[str, dict[str, str]] = {
    "TBT": {
        "policy_category": "TBT",
        "category_name": "Technical Barriers to Trade",
        "instrument_group": "Non-Tariff Regulatory Barrier",
    },
    "SPS": {
        "policy_category": "SPS",
        "category_name": "Sanitary and Phytosanitary Measures",
        "instrument_group": "Non-Tariff Regulatory Barrier",
    },
    "SCM": {
        "policy_category": "SCM",
        "category_name": "Subsidies and Countervailing Measures",
        "instrument_group": "Trade Remedy",
    },
    "ADP": {
        "policy_category": "ADP",
        "category_name": "Anti-Dumping Measures",
        "instrument_group": "Trade Remedy",
    },
    "SG": {
        "policy_category": "SG",
        "category_name": "Safeguard Measures",
        "instrument_group": "Trade Remedy",
    },
    "DS": {
        "policy_category": "DS",
        "category_name": "Dispute Settlement",
        "instrument_group": "Dispute Resolution",
    },
    "RTA": {
        "policy_category": "RTA",
        "category_name": "Regional Trade Agreements",
        "instrument_group": "Market Access & Integration",
    },
    "TPR": {
        "policy_category": "TPR",
        "category_name": "Trade Policy Review",
        "instrument_group": "Trade Governance & Review",
    },
    "AG": {
        "policy_category": "AG",
        "category_name": "Agriculture Trade Policy",
        "instrument_group": "Sectoral Rulemaking",
    },
    "IP": {
        "policy_category": "IP",
        "category_name": "Trade-Related Intellectual Property (TRIPS)",
        "instrument_group": "Sectoral Rulemaking",
    },
    "SVC": {
        "policy_category": "SVC",
        "category_name": "Trade in Services (GATS)",
        "instrument_group": "Sectoral Rulemaking",
    },
}

LORA_SYSTEM_PROMPT = (
    "You are an expert international trade policy classifier. "
    "Classify the trade policy document excerpt into exactly one WTO policy category "
    "from: TBT, SPS, SCM, DS, IP, AG, SVC, TPR, ADP, SG, RTA. "
    "Return strict compact JSON only with keys: "
    "policy_category, category_name, instrument_group."
)


@dataclass
class SplitSummary:
    split_name: str
    total_examples: int
    class_counts: dict[str, int]


def _normalize_whitespace(raw_text: str) -> str:
    return " ".join(raw_text.split()).strip()


def _split_word_windows(text: str, window_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= window_size:
        return [" ".join(words)]
    step = max(1, window_size - overlap)
    windows: list[str] = []
    for start in range(0, len(words), step):
        slice_words = words[start : start + window_size]
        if not slice_words:
            break
        windows.append(" ".join(slice_words))
        if start + window_size >= len(words):
            break
    return windows


def _extract_year(raw_date: str, fallback_text: str = "") -> int | None:
    for candidate in (raw_date, fallback_text):
        match = DOC_YEAR_PATTERN.search(candidate)
        if match:
            return int(match.group(1))
    return None


def build_tota_rag_chunks(xml_dir: Path) -> list[dict[str, str | int | None]]:
    xml_paths = sorted(xml_dir.glob("*.xml"))
    if not xml_paths:
        raise FileNotFoundError(f"No XML files found in {xml_dir}")

    tota_chunks: list[dict[str, str | int | None]] = []
    for xml_path in xml_paths:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        meta = root.find("meta")
        body = root.find("body")
        if body is None:
            continue

        def read_meta(tag_name: str) -> str:
            if meta is None:
                return ""
            node = meta.find(tag_name)
            return (node.text or "").strip() if node is not None else ""

        doc_id = read_meta("treaty_identifier") or xml_path.stem
        treaty_name = read_meta("name") or xml_path.stem
        parties_nodes = meta.findall("parties/partyisocode") if meta is not None else []
        parties_str = ",".join(
            (node.text or "").strip() for node in parties_nodes if (node.text or "").strip()
        )
        year_val = _extract_year(read_meta("date_signed"), read_meta("date_into_force"))

        for ch_idx, chapter in enumerate(body.findall("chapter"), start=1):
            chapter_num = (chapter.attrib.get("number") or "").strip()
            chapter_name = (chapter.attrib.get("name") or "").strip()
            chapter_label = " - ".join(part for part in (chapter_num, chapter_name) if part)
            if not chapter_label:
                chapter_label = f"Chapter {ch_idx}"

            articles = chapter.findall(".//article")
            for art_idx, article in enumerate(articles, start=1):
                article_text = _normalize_whitespace("".join(article.itertext()))
                word_count = len(article_text.split())
                if word_count < 30:
                    continue

                art_id = (
                    article.attrib.get("number")
                    or article.attrib.get("name")
                    or article.attrib.get("article_identifier")
                    or str(art_idx)
                ).strip()
                section_base = f"{chapter_label} | Article {art_id}"

                if word_count <= 420:
                    windows = [article_text]
                else:
                    windows = _split_word_windows(article_text, window_size=380, overlap=50)

                for part_idx, window_text in enumerate(windows, start=1):
                    win_words = len(window_text.split())
                    if win_words < 30:
                        continue
                    section = (
                        section_base
                        if len(windows) == 1
                        else f"{section_base} (Part {part_idx})"
                    )
                    chunk_id = f"tota_{doc_id}_c{ch_idx}_a{art_idx}_p{part_idx}"
                    tota_chunks.append(
                        {
                            "chunk_id": chunk_id,
                            "source": "tota",
                            "doc_id": doc_id,
                            "title": treaty_name,
                            "section": section,
                            "policy_category": "RTA_TREATY",
                            "parties": parties_str,
                            "year": year_val,
                            "word_count": win_words,
                            "text": window_text,
                        }
                    )

    logger.info("Extracted %d ToTA chunks from %d XML treaties", len(tota_chunks), len(xml_paths))
    return tota_chunks


def build_wto_rag_chunks(
    wto_frame: pd.DataFrame,
    max_chunks_per_doc: int = 4,
) -> list[dict[str, str | int | None]]:
    wto_chunks: list[dict[str, str | int | None]] = []

    for row in wto_frame.itertuples(index=False):
        filepath = str(row.filepath)
        raw_text = str(row.text)
        symbol_match = WTO_SYMBOL_PATTERN.search(raw_text[:250])
        wto_symbol = symbol_match.group(0) if symbol_match else Path(filepath).stem
        year_val = _extract_year(raw_text[:300], filepath)

        cleaned_text = _normalize_whitespace(raw_text)
        windows = _split_word_windows(cleaned_text, window_size=350, overlap=50)

        kept_parts = 0
        for part_idx, window_text in enumerate(windows, start=1):
            if kept_parts >= max_chunks_per_doc:
                break
            win_words = len(window_text.split())
            if win_words < 40:
                continue
            kept_parts += 1
            chunk_id = f"wto_{row.file_id}_p{part_idx}"
            wto_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source": "wto",
                    "doc_id": wto_symbol,
                    "title": wto_symbol,
                    "section": f"Part {part_idx}",
                    "policy_category": str(row.policy_category),
                    "parties": "",
                    "year": year_val,
                    "word_count": win_words,
                    "text": window_text,
                }
            )

    logger.info("Extracted %d WTO chunks from %d documents", len(wto_chunks), len(wto_frame))
    return wto_chunks


def strip_wto_leakage(raw_text: str) -> str:
    non_empty_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    start_index = 0
    for idx, line in enumerate(non_empty_lines[:25]):
        if SEPARATOR_LINE_PATTERN.match(line):
            start_index = idx + 1
            break
    if start_index == 0 and len(non_empty_lines) > 6:
        start_index = 6

    body_text = "\n".join(non_empty_lines[start_index:])
    body_text = WTO_SYMBOL_PATTERN.sub(" ", body_text)
    body_text = WTO_PREFIX_PATTERN.sub(" ", body_text)
    body_text = COMMITTEE_HEADER_PATTERN.sub(" ", body_text)
    body_text = _normalize_whitespace(body_text)

    words = body_text.split()
    if len(words) < 80:
        return ""
    return " ".join(words[:320])


def build_lora_splits(
    wto_frame: pd.DataFrame,
    max_per_category: int = 600,
    seed: int = 42,
) -> list[SplitSummary]:
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    candidates_by_class: dict[str, list[dict[str, object]]] = {
        code: [] for code in WTO_TAXONOMY
    }

    for row in wto_frame.itertuples(index=False):
        label = str(row.policy_category)
        if label not in WTO_TAXONOMY:
            continue
        cleaned_excerpt = strip_wto_leakage(str(row.text))
        if not cleaned_excerpt:
            continue

        assistant_json = json.dumps(WTO_TAXONOMY[label], separators=(",", ":"))
        record = {
            "file_id": str(row.file_id),
            "label": label,
            "messages": [
                {"role": "system", "content": LORA_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Classify the following international trade policy document excerpt "
                        "into the WTO policy taxonomy and return strict JSON only.\n\n"
                        f"Excerpt:\n{cleaned_excerpt}"
                    ),
                },
                {"role": "assistant", "content": assistant_json},
            ],
        }
        candidates_by_class[label].append(record)

    train_records: list[dict[str, object]] = []
    val_records: list[dict[str, object]] = []
    test_records: list[dict[str, object]] = []

    for label, pool in candidates_by_class.items():
        rng.shuffle(pool)
        selected = pool[:max_per_category]
        total = len(selected)
        train_end = int(total * 0.8)
        val_end = train_end + int(total * 0.1)

        train_records.extend(selected[:train_end])
        val_records.extend(selected[train_end:val_end])
        test_records.extend(selected[val_end:])
        logger.info(
            "LoRA class %-3s | clean_pool=%4d | sampled=%3d | train=%3d val=%2d test=%2d",
            label,
            len(pool),
            total,
            train_end,
            val_end - train_end,
            total - val_end,
        )

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    rng.shuffle(test_records)

    split_map = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }
    summaries: list[SplitSummary] = []

    for split_name, split_items in split_map.items():
        output_path = LORA_DIR / f"{split_name}.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for item in split_items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

        class_counts: dict[str, int] = {}
        for item in split_items:
            lbl = str(item["label"])
            class_counts[lbl] = class_counts.get(lbl, 0) + 1

        summaries.append(
            SplitSummary(
                split_name=split_name,
                total_examples=len(split_items),
                class_counts=dict(sorted(class_counts.items())),
            )
        )
        logger.info("Wrote %d examples to %s", len(split_items), output_path)

    return summaries


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    wto_frame = pd.read_parquet(RAW_DIR / "wto_text" / "wto_curated_en.parquet")

    tota_chunks = build_tota_rag_chunks(RAW_DIR / "tota" / "xml")
    wto_chunks = build_wto_rag_chunks(wto_frame, max_chunks_per_doc=4)

    all_chunks = tota_chunks + wto_chunks
    rag_frame = pd.DataFrame(all_chunks)
    rag_frame["year"] = pd.array(rag_frame["year"], dtype="Int64")
    rag_frame.to_parquet(RAG_PARQUET_PATH, index=False, compression="zstd")
    rag_size_mb = round(RAG_PARQUET_PATH.stat().st_size / (1024 * 1024), 2)
    logger.info("Saved %d total RAG chunks (%s MB) to %s", len(rag_frame), rag_size_mb, RAG_PARQUET_PATH)

    lora_summaries = build_lora_splits(wto_frame, max_per_category=600, seed=42)

    source_counts = {str(k): int(v) for k, v in rag_frame["source"].value_counts().items()}
    category_counts = {
        str(k): int(v) for k, v in rag_frame["policy_category"].value_counts().items()
    }
    manifest = {
        "rag_chunks": {
            "path": str(RAG_PARQUET_PATH.relative_to(PROJECT_ROOT)),
            "size_mb": rag_size_mb,
            "total_chunks": len(rag_frame),
            "by_source": source_counts,
            "by_category": category_counts,
        },
        "lora_splits": [asdict(item) for item in lora_summaries],
    }
    manifest_path = PROCESSED_DIR / "processing_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote processing manifest to %s", manifest_path)


if __name__ == "__main__":
    main()
