# Dataset Documentation, Quality Audit & Provenance

All dataset statistics and SHA-256 provenance hashes in this document are generated reproducibly by `python -m src.v2.data_audit` and recorded in [data_quality_audit.json](file:///Users/juppar/Documents/GitHub/geoecon-agent/data/processed/v2/manifests/data_quality_audit.json) and [training_v2_manifest.json](file:///Users/juppar/Documents/GitHub/geoecon-agent/data/processed/v2/manifests/training_v2_manifest.json).

## 1. Primary Data Sources

| Dataset | Scope | Storage Artifact | Role in GeoEcon v2 |
|---|---|---|---|
| **Texts of Trade Agreements (ToTA)** | 450 XML preferential trade agreements -> **42,242 article chunks** | `data/processed/v2/passages-v1.sqlite` (`source="tota"`) + `geoecon.duckdb` (`tota_treaties`) | Primary binding treaty article retrieval filtered strictly by ISO-3 party codes. |
| **PleIAs/WTO-Text (Curated EN)** | 16,670 official English WTO documents across 11 categories -> **42,092 chunks** | `data/processed/v2/passages-v1.sqlite` (`source="wto"`) + `geoecon.duckdb` (`wto_documents_meta`) | Multilateral notifications, committee Q&A, Trade Policy Reviews, and dispute records. |
| **World Bank Deep Trade Agreements (DTA 1.0 v2)** | 400 agreements, 391 `WTO+`/`WTO-X` coverage rows, 294,165 bilateral rows | `data/processed/geoecon.duckdb` (`wb_dta_*`) | Verified goods & services entry-into-force dates and horizontal policy coverage flags. |
| **DESTA v02_03** | 1,410 treaties, 692 depth indices, 20,569 bilateral country dyads | `data/processed/geoecon.duckdb` (`desta_*`) | Independent agreement depth index (`0-7`) across bilateral dyads. |
| **World Bank WDI Snapshots** | **20/20 tracked economies**, 5 annual macroeconomic indicators (`2016-2025`) | `data/processed/v2/snapshots/*.json` | Dated offline macroeconomic series (GDP USD, GDP growth %, Exports % GDP, Imports % GDP, FDI net inflows % GDP). |

Tracked economies (`20/20` with verified WDI snapshots): `AUS`, `BRA`, `CAN`, `CHN`, `DEU`, `EUU`, `FRA`, `GBR`, `IDN`, `IND`, `JPN`, `KOR`, `MEX`, `MYS`, `NZL`, `PHL`, `SGP`, `THA`, `USA`, `VNM`.

## 2. Verified Data Quality Audit Findings & Remediations

### A. Metadata & Symbol Extraction Repairs (`rag_chunks.parquet` -> `passages-v1.sqlite`)
- **Outlier Years:** `rag_chunks.parquet` contained 5 WTO chunks with invalid years `> 2026` (such as `G/TBT/N/USA/2027` dated `2 August 2023` parsed as year `2027`, and `G/SG/Q1/BRA/3` dated `15 May 1997` parsed as `2029` from internal distribution code `(97-2029)`). `src/v2/corpus.py` parses full header dates (`DD Month YYYY <= current_year`), reducing future-year outliers in `passages-v1.sqlite` to **`0`**.
- **Truncated WTO Symbols:** `rag_chunks.parquet` truncated addenda such as `G/TBT/N/EU/542/Add.1` to `G/TBT/N/EU/542/A` and concatenated PDF headers like `WORLD TRADE ORGANIZATIONG/AG/NG/W/62` to `G/A` (12 chunks). Adding lookbehind support for `ORGANIZATION` in `corpus.SYMBOL` reduced truncated `G/A` documents in `passages-v1.sqlite` to **`0`**.

### B. Exact & Near Duplicates
- **Unique Chunk IDs:** `0` duplicate `chunk_id` entries across all 84,334 chunks.
- **ToTA Cross-Treaty Boilerplate (`2,222` repeated normalized texts):** Inspection confirmed these are distinct sovereign bilateral treaties sharing standard EFTA or US model FTA clauses (e.g., identical Financial Services exception or fiscal non-discrimination articles across separate treaties). They are preserved because party filtering (`parties:"ISO"`) requires each treaty's own clause.
- **Legacy LoRA Splits (`data/processed/lora/`):** Contained `3` exact normalized duplicates inside `train`, `1` exact train-val duplicate, `1` exact train-test duplicate, `43` near-duplicates (`5-gram` cosine `>= 0.80`) between `val` and `train`, and `52` near-duplicates between `test` and `train`.

### C. Train-Validation-Test Document-Family Leakage
- Grouping `data/processed/lora/` by base WTO document family (stripping `/Add.*`, `/Rev.*`, `/Corr.*`, `/Suppl.*`) revealed **`32` shared families** between `train` and `val`, **`46` shared families** between `train` and `test`, and **`11` shared families** between `val` and `test`. Furthermore, all `660` `lora/test.jsonl` file IDs appear in the retrieval corpus (`rag_chunks.parquet`).
- **Remediation:** Original files in `data/processed/lora/` and `data/processed/v2/training/` are preserved untouched for historical reproducibility, while `src/v2/data_audit.py` builds strictly **family-disjoint, case-disjoint, and time-aware** splits under `data/processed/v2/training_v2/` (`wto_family_disjoint_verified: true`) and holds out all 18 benchmark WBIDs and 16 ToTA treaty IDs.

### D. WTO Dual-Symbol Prefix Review (`198` Documents)
- Auditing `wto_documents_meta` identified `198` documents whose extracted first symbol prefix differed from `policy_category` (predominantly `187` `G/ADP/*` files labeled `SCM`, plus `8` `G/SCM/*` or `G/TBT/*` files labeled `DS`).
- **Root Cause:** WTO members frequently file joint Trade Remedies legislation notifications carrying both symbols on the cover page (e.g. `G/ADP/Q1/PER/35` and `G/SCM/Q1/PER/35`), and `WTO_CATEGORY_PATTERNS` matched `DS` and `SCM` ahead of `ADP`. In GeoEcon v2, Role 3 (Orchestrator) searches up to 3 reconciled categories simultaneously (`ADP`, `SCM`, etc.), preventing single-label exclusion during retrieval.

### E. Honest Missing Value & Source Coverage Boundaries
- **Agreement Dates:** `wb_dta_agreements` has `0` future or pre-1945 dates and `1/400` row missing both goods and services dates; `desta_treaties` has `78/1,410` missing signature years; `tota_treaties` has `3/450` missing entry-into-force strings. Missing dates remain `NULL` and are never imputed.
- **World Bank WDI 2025 Lag:** Several economies (e.g., `JPN` and `SGP` for `NE.EXP.GNFS.ZS` / `NE.IMP.GNFS.ZS` in `2025`) have not yet reported 2025 trade-share values to WDI. `economy.macro(iso, year=2025)` explicitly tags unreported indicators (`Unavailable in WDI 2025: ...`) rather than interpolating or substituting 2024 figures as 2025.
- **Bilateral Full-Text Coverage Gaps:** Pairs without a ratified bilateral FTA in ToTA (such as `USA-CHN`, `IDN-EUU`, or `GBR-BRA`) return `0` ToTA chunks by design and trigger an explicit corpus-coverage warning in Role 4.

## 3. Clean `training_v2` Split Summary

| Task | Train | Val | Independent Test | Separation Criterion |
|---|---:|---:|---:|---|
| `intent` | 288 | 72 | 72 | Disjoint country pools + disjoint bilingual templates; excludes benchmark countries. |
| `rank` | 2,598 | 328 | 320 | Disjoint treaty family (`wb_id` & ToTA `doc_id`); excludes all benchmark agreements. |
| `nli` | 3,897 | 492 | 480 | Disjoint treaty family (`wb_id` & ToTA `doc_id`), balanced 1:1:1 across EN/ID date & legal-clause claims. |
| `wto` | 5,229 | 660 | 706 | Strictly disjoint base WTO symbol family (`0` shared families across splits), temporally ordered. |
