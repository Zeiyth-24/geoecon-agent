"""Dataset quality audit, provenance manifest, and family-separated split builder."""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
from sklearn.feature_extraction.text import HashingVectorizer

from . import corpus, economy
from .local import CATEGORIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("geoecon.v2.data_audit")

MANIFEST_DIR = corpus.HOME / "manifests"
TRAINING_V2_DIR = corpus.HOME / "training_v2"
NEAR_DUP_THRESHOLD = 0.80
SEED = 42

# Hold out all final benchmark and historical golden-scenario bilateral agreements from training_v2.
BENCHMARK_HOLDOUT_WBIDS: frozenset[int] = frozenset(
    {52, 83, 98, 113, 139, 165, 175, 183, 211, 237, 259, 260, 268, 271, 279, 280, 281, 395}
)
BENCHMARK_HOLDOUT_TOTA_DOCS: frozenset[str] = frozenset(
    {"20", "37", "52", "65", "141", "146", "147", "151", "159", "160", "327", "384", "401", "404", "449", "450"}
)
BENCHMARK_HOLDOUT_COUNTRY_NAMES: frozenset[str] = frozenset(
    {"Indonesia", "Japan", "Jepang", "Australia", "South Korea", "Korea Selatan", "United Kingdom", "Inggris"}
)

WTO_TOPIC_EXPANSIONS: dict[str, str] = {
    "TBT": "technical barriers regulations standards conformity assessment labelling",
    "SPS": "sanitary phytosanitary food safety quarantine residue limits inspection",
    "SCM": "subsidies countervailing measures export subsidy domestic support injury",
    "DS": "dispute settlement panel appellate body consultations compliance",
    "IP": "intellectual property trips patents copyright geographical indications",
    "AG": "agriculture market access domestic support export competition tariff quota",
    "SVC": "trade in services gats market access national treatment cross-border",
    "TPR": "trade policy review Secretariat report macroeconomic trade regime",
    "ADP": "anti-dumping dumping margin normal value material injury provisional duty",
    "SG": "safeguard measures serious injury import surge tariff rate quota",
    "RTA": "regional trade agreements rules of origin customs preferential tariff fta",
}


def sha256_file(file_path: Path) -> str:
    with file_path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def normalize_text(raw_text: str) -> str:
    return " ".join(raw_text.casefold().split())


def extract_wto_family(symbol_or_id: str) -> str:
    cleaned = symbol_or_id.strip()
    cleaned = re.sub(r"/(?:Add|Rev|Corr|Suppl)\.[A-Za-z0-9._-]+.*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"/(?:R|RW|AB)/.*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def count_near_duplicates(texts_source: list[str], texts_target: list[str], same_pool: bool = False) -> int:
    if not texts_source or not texts_target:
        return 0
    shingler = HashingVectorizer(
        ngram_range=(5, 5),
        binary=True,
        alternate_sign=False,
        n_features=2**20,
        norm="l2",
    )
    scrubbed_src = [re.sub(r"\d+", "0", t) for t in texts_source]
    scrubbed_tgt = [re.sub(r"\d+", "0", t) for t in texts_target]
    mat_src = shingler.transform(scrubbed_src)
    mat_tgt = mat_src if same_pool else shingler.transform(scrubbed_tgt)
    sim = (mat_tgt @ mat_src.T).tocsr()
    near_count = 0
    for row_idx in range(sim.shape[0]):
        start, end = sim.indptr[row_idx], sim.indptr[row_idx + 1]
        cols = sim.indices[start:end]
        vals = sim.data[start:end]
        if same_pool:
            mask = cols < row_idx
            vals = vals[mask]
        if len(vals) > 0 and float(vals.max()) >= NEAR_DUP_THRESHOLD:
            near_count += 1
    return near_count


def run_quality_audit() -> dict[str, Any]:
    duck_path = corpus.DATA / "geoecon.duckdb"
    parquet_path = corpus.PARQUET
    fts_path = corpus.INDEX

    with duckdb.connect(str(duck_path), read_only=True) as db:
        table_counts = {
            table_name: int(db.execute(f"SELECT count(*) FROM {table_name}").fetchone()[0])
            for (table_name,) in db.execute("SHOW TABLES").fetchall()
        }
        wto_meta_map: dict[str, tuple[str, int | None, str]] = {
            str(fid): (str(sym), int(yr) if yr is not None else None, str(cat))
            for fid, sym, yr, cat in db.execute(
                "SELECT file_id, wto_symbol, doc_year, policy_category FROM wto_documents_meta"
            ).fetchall()
        }
        dta_date_audit = db.execute(
            """
            SELECT
                count(*) AS total_agreements,
                count(*) FILTER (WHERE date_of_entry_into_force_g IS NULL AND date_of_entry_into_force_s IS NULL) AS missing_all_eif,
                count(*) FILTER (WHERE TRY_CAST(date_of_entry_into_force_g AS DATE) > CURRENT_DATE) AS future_goods_eif,
                count(*) FILTER (WHERE TRY_CAST(date_of_entry_into_force_s AS DATE) > CURRENT_DATE) AS future_services_eif,
                count(*) FILTER (WHERE TRY_CAST(date_of_entry_into_force_g AS DATE) < DATE '1945-01-01') AS pre1945_eif
            FROM wb_dta_agreements
            """
        ).fetchone()
        desta_date_audit = db.execute(
            """
            SELECT
                count(*) AS total_treaties,
                count(*) FILTER (WHERE year IS NULL) AS missing_year,
                count(*) FILTER (WHERE entryforceyear IS NULL) AS missing_eif_year,
                count(*) FILTER (WHERE year > 2026 OR year < 1945) AS invalid_year
            FROM desta_treaties
            """
        ).fetchone()
        tota_date_audit = db.execute(
            """
            SELECT
                count(*) AS total_treaties,
                count(*) FILTER (WHERE date_signed IS NULL OR trim(date_signed) = '') AS missing_date_signed,
                count(*) FILTER (WHERE date_into_force IS NULL OR trim(date_into_force) = '') AS missing_date_eif
            FROM tota_treaties
            """
        ).fetchone()
        prefix_mismatches = db.execute(
            """
            SELECT substr(wto_symbol, 1, 8) AS symbol_prefix, policy_category, count(*) AS doc_count
            FROM wto_documents_meta
            WHERE (starts_with(wto_symbol, 'G/ADP/') AND policy_category <> 'ADP')
               OR (starts_with(wto_symbol, 'G/SCM/') AND policy_category <> 'SCM')
               OR (starts_with(wto_symbol, 'G/TBT/') AND policy_category <> 'TBT')
               OR (starts_with(wto_symbol, 'G/SPS/') AND policy_category <> 'SPS')
               OR (starts_with(wto_symbol, 'G/SG/') AND policy_category <> 'SG')
               OR (starts_with(wto_symbol, 'WT/DS') AND policy_category <> 'DS')
               OR (starts_with(wto_symbol, 'WT/TPR/') AND policy_category <> 'TPR')
            GROUP BY 1, 2
            ORDER BY doc_count DESC
            """
        ).fetchall()
        desta_countries = {
            str(r[0]) for r in db.execute("SELECT DISTINCT country1 FROM desta_dyads").fetchall()
        }
        dta_isos = {
            str(r[0]) for r in db.execute("SELECT DISTINCT iso1 FROM wb_dta_bilateral").fetchall()
        }

    with duckdb.connect() as mem_db:
        parquet_sources = mem_db.execute(
            """
            SELECT
                source,
                count(*) AS chunks,
                count(DISTINCT chunk_id) AS unique_chunk_ids,
                count(*) - count(DISTINCT lower(trim(regexp_replace(text, '\\s+', ' ', 'g')))) AS repeated_normalized_texts,
                count(*) FILTER (WHERE year IS NULL) AS null_years,
                count(*) FILTER (WHERE year > 2026 OR year < 1947) AS outlier_years
            FROM read_parquet(?)
            GROUP BY source
            ORDER BY source
            """,
            [str(parquet_path)],
        ).fetchall()
        rag_wto_ids = {
            str(r[0])
            for r in mem_db.execute(
                "SELECT DISTINCT regexp_extract(chunk_id, '^wto_(.+)_p[0-9]+$', 1) FROM read_parquet(?) WHERE source='wto'",
                [str(parquet_path)],
            ).fetchall()
        }

    with closing(sqlite3.connect(fts_path.as_uri() + "?mode=ro", uri=True)) as fts:
        fts_total = int(fts.execute("SELECT count(*) FROM docs").fetchone()[0])
        fts_future_years = int(fts.execute("SELECT count(*) FROM docs WHERE CAST(year AS INTEGER) > 2026").fetchone()[0])
        fts_truncated_ga = int(fts.execute("SELECT count(*) FROM docs WHERE doc = 'G/A' AND source = 'wto'").fetchone()[0])
        fts_cross_refs = int(
            fts.execute(
                "SELECT count(*) FROM docs WHERE source = 'tota' AND (body LIKE '%pursuant to Article%' OR body LIKE '%pursuant to paragraph%' OR body LIKE '%subject to Article%')"
            ).fetchone()[0]
        )
        fts_exceptions = int(
            fts.execute(
                "SELECT count(*) FROM docs WHERE source = 'tota' AND (body LIKE '%Notwithstanding%' OR body LIKE '%notwithstanding%' OR body LIKE '%Except where%' OR body LIKE '%shall not apply%')"
            ).fetchone()[0]
        )
        tota_parties_seen: set[str] = set()
        for (parties_csv,) in fts.execute("SELECT DISTINCT parties FROM docs WHERE source = 'tota'").fetchall():
            tota_parties_seen.update(p for p in str(parties_csv).split(",") if p)

    # Audit LoRA splits for exact duplicates, near duplicates, family leakage, and RAG overlap.
    lora_splits: dict[str, list[tuple[str, str, str]]] = {}
    for split_name in ("train", "val", "test"):
        parsed_rows: list[tuple[str, str, str]] = []
        for raw_line in (corpus.DATA / "lora" / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines():
            obj = json.loads(raw_line)
            user_msg = next(m["content"] for m in obj["messages"] if m["role"] == "user")
            excerpt = user_msg.split("Excerpt:\n", 1)[1].strip()
            parsed_rows.append((str(obj["file_id"]), excerpt, str(obj["label"])))
        lora_splits[split_name] = parsed_rows

    train_norm = {normalize_text(text) for _, text, _ in lora_splits["train"]}
    val_norm = {normalize_text(text) for _, text, _ in lora_splits["val"]}
    lora_families = {
        split_name: {extract_wto_family(wto_meta_map.get(fid, (fid, None, lbl))[0]) for fid, _, lbl in rows}
        for split_name, rows in lora_splits.items()
    }

    lora_audit = {
        "counts": {k: len(v) for k, v in lora_splits.items()},
        "exact_duplicates_within_split": {
            k: len(v) - len({normalize_text(t) for _, t, _ in v}) for k, v in lora_splits.items()
        },
        "exact_leakage_across_splits": {
            "val_in_train": sum(normalize_text(t) in train_norm for _, t, _ in lora_splits["val"]),
            "test_in_train": sum(normalize_text(t) in train_norm for _, t, _ in lora_splits["test"]),
            "test_in_val": sum(normalize_text(t) in val_norm for _, t, _ in lora_splits["test"]),
        },
        "near_duplicate_cosine_ge_0_80": {
            "within_train": count_near_duplicates([t for _, t, _ in lora_splits["train"]], [t for _, t, _ in lora_splits["train"]], same_pool=True),
            "val_vs_train": count_near_duplicates([t for _, t, _ in lora_splits["train"]], [t for _, t, _ in lora_splits["val"]]),
            "test_vs_train": count_near_duplicates([t for _, t, _ in lora_splits["train"]], [t for _, t, _ in lora_splits["test"]]),
        },
        "document_family_overlap": {
            "train_val_shared_families": len(lora_families["train"] & lora_families["val"]),
            "train_test_shared_families": len(lora_families["train"] & lora_families["test"]),
            "val_test_shared_families": len(lora_families["val"] & lora_families["test"]),
        },
        "rag_corpus_id_overlap": {
            k: sum(fid in rag_wto_ids for fid, _, _ in rows) for k, rows in lora_splits.items()
        },
    }

    # Audit WDI snapshots & honest missing value preservation across all 20 tracked economies.
    wdi_coverage: dict[str, Any] = {}
    for iso in sorted(economy.NAMES):
        latest_snap = max(economy.SNAPS.glob(f"{iso}-*.json"), default=None)
        if latest_snap is None:
            wdi_coverage[iso] = {"available": False}
            continue
        payload = json.loads(latest_snap.read_text(encoding="utf-8"))
        ind_summary = {}
        missing_2025 = []
        for ind_code in economy.MACRO:
            series = dict(payload["indicators"].get(ind_code, []))
            ind_summary[ind_code] = {
                "count": len(series),
                "min_year": min(series) if series else None,
                "max_year": max(series) if series else None,
            }
            if 2025 not in series:
                missing_2025.append(ind_code)
        wdi_coverage[iso] = {
            "available": True,
            "snapshot_file": latest_snap.name,
            "sha256": sha256_file(latest_snap),
            "indicators": ind_summary,
            "honestly_missing_2025": missing_2025,
        }

    country_mapping_audit = {}
    for iso in sorted(economy.NAMES):
        canonical = economy.name(iso)
        country_mapping_audit[iso] = {
            "canonical_name": canonical,
            "in_dta_bilateral": (iso in dta_isos) if iso != "EUU" else True,
            "in_desta_dyads": (canonical in desta_countries) if iso != "EUU" else True,
            "in_tota_parties": (iso in tota_parties_seen) if iso != "EUU" else True,
            "has_wdi_snapshot": wdi_coverage[iso]["available"],
        }

    # Bilateral treaty source coverage matrix for representative pairs (showing honest ToTA gaps).
    sample_pairs = [
        ("IDN", "JPN"), ("IDN", "AUS"), ("IDN", "CHN"), ("IDN", "EUU"), ("IDN", "KOR"),
        ("KOR", "USA"), ("AUS", "JPN"), ("AUS", "CHN"), ("SGP", "USA"), ("USA", "CHN"), ("GBR", "BRA"),
    ]
    pair_coverage = {}
    for iso_a, iso_b in sample_pairs:
        dta_desta = economy.agreements([iso_a, iso_b])
        tota_hits = corpus.search("tota", "trade goods tariff customs agreement", countries=[iso_a, iso_b], limit=5)
        pair_coverage[f"{iso_a}-{iso_b}"] = {
            "dta_records": sum(r["source"] == "World Bank DTA" for r in dta_desta),
            "desta_records": sum(r["source"] == "DESTA" for r in dta_desta),
            "tota_fulltext_hits": len(tota_hits),
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_hashes": {
            "geoecon.duckdb": sha256_file(duck_path),
            "rag_chunks.parquet": sha256_file(parquet_path),
            "passages-v1.sqlite": sha256_file(fts_path),
            "lora_train.jsonl": sha256_file(corpus.DATA / "lora/train.jsonl"),
            "lora_val.jsonl": sha256_file(corpus.DATA / "lora/val.jsonl"),
            "lora_test.jsonl": sha256_file(corpus.DATA / "lora/test.jsonl"),
        },
        "duckdb_tables": table_counts,
        "agreement_dates_audit": {
            "wb_dta": dict(
                zip(
                    ("total", "missing_both_eif", "future_goods_eif", "future_services_eif", "pre1945_eif"),
                    dta_date_audit,
                    strict=True,
                )
            ),
            "desta": dict(
                zip(
                    ("total", "missing_year", "missing_eif_year", "invalid_year_outside_1945_2026"),
                    desta_date_audit,
                    strict=True,
                )
            ),
            "tota": dict(
                zip(
                    ("total", "missing_date_signed", "missing_date_into_force"),
                    tota_date_audit,
                    strict=True,
                )
            ),
        },
        "parquet_vs_fts5_metadata": {
            "parquet_by_source": [
                dict(
                    zip(
                        ("source", "chunks", "unique_chunk_ids", "repeated_normalized_texts", "null_years", "outlier_years"),
                        row,
                        strict=True,
                    )
                )
                for row in parquet_sources
            ],
            "fts5_repaired_index": {
                "total_chunks": fts_total,
                "future_years_gt_2026": fts_future_years,
                "truncated_doc_G_slash_A": fts_truncated_ga,
                "tota_chunks_with_cross_references": fts_cross_refs,
                "tota_chunks_with_legal_exceptions": fts_exceptions,
            },
        },
        "wto_dual_symbol_prefix_review": {
            "total_prefix_vs_primary_category_mismatches": sum(int(r[2]) for r in prefix_mismatches),
            "root_cause": (
                "Joint WTO Trade Remedies notifications (e.g., G/ADP/Q1/* + G/SCM/Q1/*) and Dispute Settlement "
                "circulations carry two official WTO symbols on the cover page; single-label assignment matched "
                "DS or SCM ahead of ADP in WTO_CATEGORY_PATTERNS."
            ),
            "breakdown": [
                {"symbol_prefix": str(p), "assigned_category": str(c), "count": int(n)}
                for p, c, n in prefix_mismatches
            ],
        },
        "lora_split_leakage_audit": lora_audit,
        "country_mapping_audit": country_mapping_audit,
        "wdi_snapshots_coverage": {
            "economies_covered": sum(1 for v in wdi_coverage.values() if v["available"]),
            "economies_total": len(economy.NAMES),
            "per_economy": wdi_coverage,
        },
        "bilateral_source_coverage_sample": pair_coverage,
    }

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MANIFEST_DIR / "data_quality_audit.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Saved data quality audit manifest to %s", out_path)
    return manifest


def build_clean_training_v2() -> dict[str, Any]:
    """Create family-separated, case-separated, time-aware splits in training_v2 without touching original files."""
    rng = random.Random(SEED)
    duck_path = corpus.DATA / "geoecon.duckdb"
    fts_path = corpus.INDEX

    # 1. Expanded, Case-Separated Bilingual Intent Dataset (intent_v2)
    # Disjoint country pools per split, excluding benchmark holdout countries.
    intent_pools: dict[str, list[str]] = {
        "train": ["Brasil", "Chile", "Kanada", "Singapura", "Malaysia", "Jerman", "Prancis", "Thailand", "Filipina", "India", "Vietnam", "Meksiko"],
        "val": ["Argentina", "Kolombia", " Turki", "Mesir", "Afrika Selatan", "Norwegia"],
        "test": ["Peru", "Maroko", "Swiss", "Kosta Rika", "Pakistan", "Nigeria"],
    }
    intent_templates: dict[str, tuple[list[str], list[str], list[str]]] = {
        "legal": (
            [
                "Apa ketentuan asal barang dalam perjanjian perdagangan bebas {}?",
                "Pasal mana yang mengatur tindakan anti-dumping dan bea masuk di {}?",
                "Bagaimana kewajiban notifikasi hambatan teknis perdagangan bagi {} di WTO?",
                "Identify the sanitary and phytosanitary certificate obligations applicable to {}.",
                "Which treaty chapter governs dispute settlement consultations and panel procedures for {}?",
                "What exceptions apply to customs valuation and origin declarations under the agreement with {}?",
                "Apakah perjanjian dagang {} mengecualikan tindakan pengamanan darurat pada sektor jasa?",
                "Under WTO TRIPS rules, what patent and geographical indication commitments bind {}?",
            ],
            [
                "Kapan perjanjian perdagangan barang dan jasa {} resmi mulai berlaku?",
                "Jelaskan syarat pengecualian de minimis dalam bab aturan asal barang {}.",
                "What legal threshold triggers a safeguard investigation under the treaty involving {}?",
                "Specify the conformity assessment requirements in the TBT chapter for {}.",
            ],
            [
                "Apa batas nilai pembebasan surat keterangan asal barang dalam perjanjian {}?",
                "Pasal berapa yang mengatur penyelesaian sengketa investasi dan perdagangan dengan {}?",
                "Does the agreement with {} permit countervailing duties under the WTO SCM Agreement?",
                "When did the preferential trade agreement with {} enter into force for services?",
            ],
        ),
        "economic": (
            [
                "Berapa pertumbuhan PDB tahunan {} pada periode terbaru?",
                "Bandingkan rasio ekspor dan impor terhadap PDB {} menurut data World Bank.",
                "Bagaimana tren arus masuk FDI netto sebagai persentase PDB di {}?",
                "Report the annual GDP in USD and real GDP growth rate of {}.",
                "What share of GDP do merchandise and services exports represent for {}?",
                "How did net foreign direct investment inflows to {} change in the latest snapshot?",
                "Hitung selisih persentase ekspor dan impor terhadap PDB nasional {}.",
                "Summarize the macroeconomic indicator series recorded for {} in World Bank WDI.",
            ],
            [
                "Berapa nilai PDB nominal dalam dolar AS untuk {} pada tahun 2024?",
                "Tampilkan persentase impor barang dan jasa terhadap PDB {}.",
                "What was the annual GDP growth percentage of {} in the most recent year?",
                "Compare export share of GDP and FDI net inflows for {}.",
            ],
            [
                "Bagaimana perkembangan rasio FDI netto terhadap PDB {} selama lima tahun terakhir?",
                "Berapa persen kontribusi ekspor terhadap PDB {} pada data makro terakhir?",
                "Provide the World Bank WDI import-to-GDP and GDP growth figures for {}.",
                "What is the latest recorded nominal GDP of {} in USD?",
            ],
        ),
        "mixed": (
            [
                "Bagaimana dampak ketentuan perjanjian perdagangan bebas terhadap daya saing ekspor dan PDB {}?",
                "Analisis risiko hukum WTO dan implikasi ekonomi makro dari subsidi industri di {}.",
                "Usulkan strategi diplomasi ekonomi bagi {} menghadapi regulasi teknis impor baru.",
                "Assess both the WTO legal remedies and macroeconomic trade exposure of {} under new tariffs.",
                "How do rules of origin commitments and FDI inflow trends interact for {}?",
                "Brief the trade ministry on treaty market-access obligations and export growth in {}.",
                "Evaluasi keterkaitan kedalaman perjanjian DESTA dengan kinerja ekspor dan investasi {}.",
                "Examine the legal validity of safeguard duties and their economic impact on {}.",
            ],
            [
                "Jelaskan posisi hukum perjanjian dagang serta indikator PDB dan ekspor untuk {}.",
                "Bagaimana hambatan sanitasi SPS memengaruhi akses pasar hukum dan rasio ekspor {}?",
                "Evaluate treaty tariff-elimination rules alongside recent GDP and FDI trends in {}.",
                "What diplomatic and WTO legal options fit {} given its current export share of GDP?",
            ],
            [
                "Tinjau kewajiban pasal perjanjian dagang dan profil pertumbuhan ekonomi makro {}.",
                "Apa opsi kebijakan perdagangan dan dasar hukum WTO bagi {} untuk menjaga kinerja ekspor?",
                "Combine legal treaty compliance analysis and macroeconomic WDI indicators for {}.",
                "Assess countervailing duty exposure under SCM rules and macro trade openness in {}.",
            ],
        ),
    }

    intent_splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    split_names = ("train", "val", "test")
    for label_name, tpl_groups in intent_templates.items():
        for idx, split_name in enumerate(split_names):
            for country_raw in intent_pools[split_name]:
                country_clean = country_raw.strip()
                for tpl in tpl_groups[idx]:
                    intent_splits[split_name].append({"a": tpl.format(country_clean), "label": label_name})

    # 2. Diverse, Agreement-Family-Separated Bilingual NLI & Reranking Datasets (nli_v2 & rank_v2)
    with duckdb.connect(str(duck_path), read_only=True) as db:
        agreements_rows = db.execute(
            """
            SELECT
                a.wb_id,
                trim(a.agreement) AS treaty_name,
                a.date_of_entry_into_force_g::date AS goods_day,
                a.date_of_entry_into_force_s::date AS services_day,
                a.coverage,
                a.status,
                w.customs,
                w.sps,
                w.tbt
            FROM wb_dta_agreements a
            LEFT JOIN wb_dta_wto_plus_ac w ON a.wb_id = w.wbid
            WHERE a.date_of_entry_into_force_g IS NOT NULL
              AND a.date_of_entry_into_force_g::date <= CURRENT_DATE
            ORDER BY a.wb_id
            """
        ).fetchall()

    eligible_agreements = [r for r in agreements_rows if int(r[0]) not in BENCHMARK_HOLDOUT_WBIDS]

    with closing(sqlite3.connect(fts_path.as_uri() + "?mode=ro", uri=True)) as fts:
        tota_clause_rows = fts.execute(
            """
            SELECT doc, title, section, body
            FROM docs
            WHERE source = 'tota'
              AND length(body) BETWEEN 180 AND 950
            ORDER BY chunk
            """
        ).fetchall()

    eligible_clauses_by_doc: dict[str, list[tuple[str, str, str]]] = {}
    for doc_id, title, section, body in tota_clause_rows:
        if str(doc_id) in BENCHMARK_HOLDOUT_TOTA_DOCS:
            continue
        eligible_clauses_by_doc.setdefault(str(doc_id), []).append((str(title), str(section), str(body)))

    nli_splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    rank_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # Partition agreements by treaty family (wb_id & normalized treaty name) so train, val, and test are 100% mutually disjoint across DTA & ToTA.
    doc_ids_sorted = sorted(eligible_clauses_by_doc)
    tota_val_titles = {
        normalize_text(eligible_clauses_by_doc[d][0][0]) for idx, d in enumerate(doc_ids_sorted) if idx % 10 == 0
    }
    tota_test_titles = {
        normalize_text(eligible_clauses_by_doc[d][0][0]) for idx, d in enumerate(doc_ids_sorted) if idx % 10 == 9
    }
    all_test_treaty_names = {
        normalize_text(str(r[1])) for r in agreements_rows if int(r[0]) % 10 == 9
    } | tota_test_titles
    all_val_treaty_names = (
        {normalize_text(str(r[1])) for r in agreements_rows if int(r[0]) % 5 == 0} | tota_val_titles
    ) - all_test_treaty_names
    holdout_treaty_names = {
        normalize_text(str(r[1])) for r in agreements_rows if int(r[0]) in BENCHMARK_HOLDOUT_WBIDS
    }
    unmentioned_scopes_en = ("services", "government procurement", "digital trade", "cross-border investment")
    unmentioned_scopes_id = ("jasa", "pengadaan pemerintah", "perdagangan digital", "investasi lintas batas")
    for row in eligible_agreements:
        wbid, treaty, g_day, s_day, coverage, status_str, customs_f, sps_f, tbt_f = row
        norm_t = normalize_text(treaty)
        bucket = int(wbid) % 10
        if norm_t in all_test_treaty_names or bucket == 9:
            split_name = "test"
        elif norm_t in all_val_treaty_names or bucket in (0, 5):
            split_name = "val"
        else:
            split_name = "train"

        same_split_others = [x for x in eligible_agreements if x[1] != treaty and ((int(x[0]) % 10 in (0, 5)) == (bucket in (0, 5)))]
        distractor = rng.choice(same_split_others) if same_split_others else eligible_agreements[0]
        other_treaty = distractor[1]

        # Type A1: Goods-only premise testing scope-extrapolation abstention (must be neutral when scope is unstated)
        goods_only_premise = f"{treaty}. Entry into force for goods: {g_day}."
        scope_en = unmentioned_scopes_en[int(wbid) % len(unmentioned_scopes_en)]
        scope_id = unmentioned_scopes_id[int(wbid) % len(unmentioned_scopes_id)]
        wrong_year = g_day.year + rng.choice([-3, -2, -1, 1, 2, 3])
        nli_splits[split_name].extend(
            [
                {
                    "a": goods_only_premise,
                    "b": f"{treaty} took effect for goods in {g_day.year}.",
                    "label": "entailment",
                },
                {
                    "a": goods_only_premise,
                    "b": f"{treaty} took effect for goods in {wrong_year}.",
                    "label": "contradiction",
                },
                {
                    "a": goods_only_premise,
                    "b": f"{treaty} covers {scope_en}.",
                    "label": "neutral",
                },
                {
                    "a": goods_only_premise,
                    "b": f"{treaty} berlaku untuk barang sejak tahun {g_day.year}.",
                    "label": "entailment",
                },
                {
                    "a": goods_only_premise,
                    "b": f"{treaty} berlaku untuk barang sejak tahun {wrong_year}.",
                    "label": "contradiction",
                },
                {
                    "a": goods_only_premise,
                    "b": f"{treaty} mencakup {scope_id}.",
                    "label": "neutral",
                },
            ]
        )

        # Type A2: Full DTA metadata premise testing quantitative/tariff extrapolation abstention
        premise_en = f"{treaty} | WBID {wbid} | Status: {status_str}. Entry into force for goods: {g_day}."
        if s_day:
            premise_en += f" Entry into force for services: {s_day}."

        nli_splits[split_name].extend(
            [
                {
                    "a": premise_en,
                    "b": f"The {treaty} agreement entered into force for goods in {g_day.year}.",
                    "label": "entailment",
                },
                {
                    "a": premise_en,
                    "b": f"The {treaty} agreement entered into force for goods in {wrong_year}.",
                    "label": "contradiction",
                },
                {
                    "a": premise_en,
                    "b": f"The {treaty} agreement eliminated all bilateral automotive tariffs by {g_day.year + 2} and increased GDP by 2.5%.",
                    "label": "neutral",
                },
            ]
        )

        # Ranking positive + hard-negative pairs
        rank_splits[split_name].extend(
            [
                {"a": f"When did {treaty} enter into force for goods?", "b": premise_en, "label": 1},
                {"a": f"When did {other_treaty} enter into force for goods?", "b": premise_en, "label": 0},
                {"a": f"Kapan perjanjian {treaty} mulai berlaku untuk barang?", "b": premise_en, "label": 1},
                {"a": f"Kapan perjanjian {other_treaty} mulai berlaku untuk barang?", "b": premise_en, "label": 0},
            ]
        )

    # Type B: Real ToTA legal clause NLI & Reranking examples aligned by treaty title family
    doc_ids_sorted = sorted(eligible_clauses_by_doc)
    for doc_idx, doc_id in enumerate(doc_ids_sorted):
        clauses = eligible_clauses_by_doc[doc_id]
        norm_doc_title = normalize_text(clauses[0][0])
        if norm_doc_title in holdout_treaty_names:
            continue
        bucket = doc_idx % 10
        if norm_doc_title in all_test_treaty_names or bucket == 9:
            split_name = "test"
        elif norm_doc_title in all_val_treaty_names or bucket == 0:
            split_name = "val"
        else:
            split_name = "train"
        chosen_clauses = clauses[:2]
        other_doc_id = doc_ids_sorted[(doc_idx + 3) % len(doc_ids_sorted)]
        other_title = eligible_clauses_by_doc[other_doc_id][0][0]

        for title, section, body in chosen_clauses:
            snippet = " ".join(body.split()[:85])
            premise_clause = f"{title} | {section} | {snippet}"
            sec_topic = section.split("|")[0].replace("CHAPTER", "").strip(" -0123456789IVX") or "trade provisions"

            # Legal clause NLI trio: faithful summary, direct negation, and unstated economic impact (neutral)
            has_not = bool(re.search(r"\bshall not\b|\bneither party shall\b", snippet, re.IGNORECASE))
            if has_not:
                ent_claim = f"Under {title} ({section}), the provision restricts or prohibits the specified action by a Party."
                con_claim = f"Under {title} ({section}), each Party is unconditionally required to impose the restricted measure."
            else:
                ent_claim = f"{title} ({section}) sets out rules regarding {sec_topic.lower()} between the Parties."
                con_claim = f"{title} ({section}) states that {sec_topic.lower()} is completely excluded from the entire Agreement."
            neu_claim = (
                f"According to {title} ({section}), bilateral merchandise exports between the Parties grew by 14% in 2024."
                if doc_idx % 2 == 0
                else f"Berdasarkan {title} ({section}), nilai arus masuk FDI bilateral meningkat dua kali lipat setelah ratifikasi."
            )
            nli_splits[split_name].extend(
                [
                    {"a": premise_clause, "b": ent_claim, "label": "entailment"},
                    {"a": premise_clause, "b": con_claim, "label": "contradiction"},
                    {"a": premise_clause, "b": neu_claim, "label": "neutral"},
                ]
            )
            rank_splits[split_name].extend(
                [
                    {"a": f"What does {title} stipulate on {sec_topic.lower()}?", "b": premise_clause, "label": 1},
                    {"a": f"What does {other_title} stipulate on {sec_topic.lower()}?", "b": premise_clause, "label": 0},
                ]
            )

    # 3. Family-Separated & Time-Aware WTO Dataset (wto_v2)
    with duckdb.connect(str(duck_path), read_only=True) as db:
        wto_meta = {
            str(fid): (str(sym), int(yr) if yr is not None else None)
            for fid, sym, yr in db.execute("SELECT file_id, wto_symbol, doc_year FROM wto_documents_meta").fetchall()
        }

    all_lora_items: list[dict[str, Any]] = []
    seen_norm_texts: set[str] = set()
    for orig_split in ("train", "val", "test"):
        for raw_line in (corpus.DATA / "lora" / f"{orig_split}.jsonl").read_text(encoding="utf-8").splitlines():
            obj = json.loads(raw_line)
            user_msg = next(m["content"] for m in obj["messages"] if m["role"] == "user")
            excerpt = user_msg.split("Excerpt:\n", 1)[1].strip()
            norm_exc = normalize_text(excerpt)
            if not norm_exc or norm_exc in seen_norm_texts:
                continue
            seen_norm_texts.add(norm_exc)
            fid = str(obj["file_id"])
            sym, doc_year = wto_meta.get(fid, (fid, None))
            family = extract_wto_family(sym)
            all_lora_items.append(
                {
                    "file_id": fid,
                    "wto_symbol": sym,
                    "family": family,
                    "year": doc_year,
                    "label": str(obj["label"]),
                    "excerpt": excerpt,
                }
            )

    # Group strictly by base WTO document family so no family ever spans train/val/test.
    families_grouped: dict[str, list[dict[str, Any]]] = {}
    for item in all_lora_items:
        families_grouped.setdefault(item["family"], []).append(item)

    wto_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    # Stratified family assignment with temporal preference (newer >=2021 prioritized for test/val where available).
    by_label_families: dict[str, list[tuple[int, str, list[dict[str, Any]]]]] = {c: [] for c in CATEGORIES}
    for fam_key, members in families_grouped.items():
        dom_label = Counter(m["label"] for m in members).most_common(1)[0][0]
        max_yr = max((m["year"] or 0) for m in members)
        by_label_families[dom_label].append((max_yr, fam_key, members))

    for cat in sorted(by_label_families):
        # Sort by max_year ascending, then deterministic hash of family key
        fams = sorted(
            by_label_families[cat],
            key=lambda x: (x[0], hashlib.sha1(x[1].encode("utf-8")).hexdigest()),
        )
        n_fams = len(fams)
        n_test = max(1, round(0.10 * n_fams))
        n_val = max(1, round(0.10 * n_fams))
        train_fams = fams[: n_fams - n_val - n_test]
        val_fams = fams[n_fams - n_val - n_test : n_fams - n_test]
        test_fams = fams[n_fams - n_test :]
        for split_target, group_list in (("train", train_fams), ("val", val_fams), ("test", test_fams)):
            for _, _, members in group_list:
                for m in members:
                    prompt_short = " ".join(m["excerpt"].split()[:80])
                    wto_splits[split_target].append(
                        {
                            "file_id": m["file_id"],
                            "family": m["family"],
                            "year": m["year"],
                            "label": m["label"],
                            "excerpt": m["excerpt"],
                            "messages": [
                                {"role": "system", "content": "Return search terms for WTO documents in English."},
                                {"role": "user", "content": prompt_short},
                                {"role": "assistant", "content": json.dumps({"search": WTO_TOPIC_EXPANSIONS[m["label"]]})},
                            ],
                        }
                    )

    # Verify zero family overlap across wto_v2 splits before writing
    wto_fam_sets = {s: {r["family"] for r in rows} for s, rows in wto_splits.items()}
    assert wto_fam_sets["train"].isdisjoint(wto_fam_sets["val"])
    assert wto_fam_sets["train"].isdisjoint(wto_fam_sets["test"])
    assert wto_fam_sets["val"].isdisjoint(wto_fam_sets["test"])

    summary_manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "holdout_wbids": sorted(BENCHMARK_HOLDOUT_WBIDS),
        "holdout_tota_docs": sorted(BENCHMARK_HOLDOUT_TOTA_DOCS),
        "tasks": {},
    }

    for task_name, task_splits in (
        ("intent", intent_splits),
        ("rank", rank_splits),
        ("nli", nli_splits),
        ("wto", wto_splits),
    ):
        summary_manifest["tasks"][task_name] = {}
        for split_name, rows in task_splits.items():
            shuffled = list(rows)
            rng.shuffle(shuffled)
            out_file = TRAINING_V2_DIR / task_name / f"{split_name}.jsonl"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in shuffled),
                encoding="utf-8",
            )
            label_dist = dict(Counter(str(r.get("label", "")) for r in shuffled))
            summary_manifest["tasks"][task_name][split_name] = {
                "count": len(shuffled),
                "label_distribution": label_dist,
                "sha256": sha256_file(out_file),
            }

    summary_manifest["wto_family_disjoint_verified"] = True
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest_file = MANIFEST_DIR / "training_v2_manifest.json"
    manifest_file.write_text(json.dumps(summary_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Saved training_v2 manifest to %s", manifest_file)
    return summary_manifest


if __name__ == "__main__":
    audit_res = run_quality_audit()
    split_res = build_clean_training_v2()
    logger.info(
        "Audit & clean splits complete: WDI=%d/%d | training_v2=%s",
        audit_res["wdi_snapshots_coverage"]["economies_covered"],
        audit_res["wdi_snapshots_coverage"]["economies_total"],
        {k: {s: v["count"] for s, v in splits.items()} for k, splits in split_res["tasks"].items()},
    )
