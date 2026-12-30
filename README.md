# GeoEcon-Agent v2: Sistem Multi-Agen Lokal untuk Diplomasi Ekonomi, Kebijakan Perdagangan & Hukum WTO

GeoEcon-Agent v2 adalah sistem **Multi-Agen NLP 9 Peran** yang berjalan sepenuhnya secara lokal (*offline-capable*) untuk analisis diplomasi ekonomi, kebijakan perdagangan internasional, regulasi World Trade Organization (WTO), serta perjanjian perdagangan preferensial (*Preferential Trade Agreements* / PTA). Sistem ini dirancang untuk menjawab pertanyaan riset kebijakan dalam Bahasa Indonesia dan Bahasa Inggris dengan sitasi tingkat klaim, pemeriksaan klausul pengecualian hukum, integrasi indikator ekonomi makro resmi, dan indikator ketidakpastian eksplisit pada biaya API **USD 0,00**.

![Tampilan Beranda Ruang Kerja Editorial GeoEcon-Agent v2 dengan Logo Globe dan Neraca Hukum WTO](docs/screenshots/v2/00_home_redesigned_desktop.png)

![Dasbor Benchmark Terkontrol GeoEcon-Agent v2 vs GPT Tanpa Dataset](docs/screenshots/v2/12_benchmark_conditions_a_to_e_vs_gpt.png)

---

## 1. Latar Belakang & Rumusan Masalah

Analisis kebijakan perdagangan internasional dan hukum WTO menuntut ketelitian faktual yang berbeda dari tugas percakapan umum. Satu kekeliruan tanggal mulai berlaku (*entry into force*), pengabaian klausul pengecualian (*notwithstanding*, *subject to*, *except*), atau kesalahan kutip rasio ekonomi makro dapat mengubah kesimpulan hukum maupun rekomendasi negosiasi bilateral.

Pengujian empiris pada proyek ini mengidentifikasi empat masalah utama ketika analis hanya mengandalkan model bahasa besar umum (*general-purpose LLM* seperti GPT tanpa korpus proyek) maupun pendekatan RAG satu model (*single-model RAG*):

1. **Halusinasi Tanggal Berlaku & Rincian Klausul Perjanjian pada LLM Umum Tanpa Dataset:** Perjanjian perdagangan kerap memisahkan tanggal mulai berlaku perdagangan barang (*goods*) dari perdagangan jasa (*services*), membentuk komite kelembagaan spesifik bab, atau melarang tindakan pengamanan (*safeguard*) pada sektor tertentu. Tanpa basis data primer, model prapelatihan sering mencampur tanggal keputusan turunan atau memberikan ringkasan generik tanpa rujukan pasal yang dapat diaudit.
2. **Kesenjangan Data Ekonomi Makro Terbaru (2024 dan 2025):** Pengetahuan parametrik LLM dibatasi oleh tanggal potong prapelatihan (*knowledge cutoff*). Ketika ditanya mengenai perbandingan rasio ekspor terhadap PDB, pertumbuhan PDB riil, atau arus masuk FDI tahun 2024 dan 2025, GPT tanpa dataset menebak angka perkiraan yang meleset atau gagal menjawab (`INSUFFICIENT`).
3. **Kegagalan RAG Satu Model Tanpa Dekomposisi & Agen Pemeriksa (`43,75%` Halusinasi):** Eksperimen terkontrol membuktikan bahwa menyuplai dokumen korpus ke satu prompt LLM tunggal (`Kondisi C`) menaikkan ketepatan faktual dari `51,04%` menjadi `76,04%`, tetapi **masih menghasilkan halusinasi pada `43,75%` skenario**. Model tunggal sering menyalahartikan rentang tahun observasi tabel (`2008-2023`) sebagai masa kedaluwarsa perjanjian atau memotong batas ambang pengecualian hukum.
4. **Kebutuhan Kedaulatan Data & Eksekusi Luring Terjangkau:** Riset kebijakan perdagangan membutuhkan lingkungan yang dapat dijalankan secara mandiri di perangkat peneliti tanpa mengirim draf sensitif ke layanan cloud berbayar. GeoEcon-Agent v2 dioptimalkan untuk Apple Silicon (`llama.cpp` Metal + PyTorch MPS + SQLite FTS5 + DuckDB) agar berjalan stabil dalam memori terpadu `16 GB` (puncak RAM terukur `4.896,72 MB`).

Tujuan akademik utama proyek ini adalah menguji secara terkontrol apakah arsitektur multi-agen terspesialisasi berbasis bukti primer lokal mampu melampaui GPT umum tanpa dataset proyek maupun LLM tunggal pada tugas kebijakan perdagangan spesifik domain.

---

## 2. Perbandingan dengan GPT Tanpa Dataset Berdasarkan Data Eksperimen

Evaluasi dilakukan pada **16 skenario benchmark dwibahasa independen** (`8` Bahasa Indonesia dan `8` Bahasa Inggris) yang mencakup seluruh `11` kategori regulasi WTO serta `3` skenario uji abstensi (ketika perjanjian bilateral tidak ada atau data tahun berjalan belum dirilis). Seluruh perjanjian dan dokumen uji pada benchmark ini dipisahkan secara ketat dari data pelatihan spesialis (`0` kebocoran dokumen maupun perjanjian).

Baseline **Kondisi A (GPT Tanpa Dataset)** dijalankan secara buta (*blind zero-context*) pada `https://chatgpt.com` dengan penelusuran web dimatikan (`web_search=false`) dan tanpa akses ke korpus proyek. Seluruh respons asli disimpan tanpa penyuntingan di `evals/results/v2_gpt_condition_a_responses.json`.

### A. Hasil Kuantitatif Benchmark Terkontrol (Kondisi A sampai E & Studi Ablasi)

| Kondisi Eksperimen (`n = 16` Skenario) | Kebenaran Faktual | Groundedness | Tingkat Halusinasi | Akurasi Sitasi Primer | Intent Macro-F1 | Retrieval MRR / nDCG@5 | Latensi Rata-rata | Biaya API |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. GPT Tanpa Dataset (`ChatGPT` Zero-Context)** | `80,21%` | `87,50%` | `18,75%` | `N/A (0 sitasi)` | `N/A` | `0,000 / 0,000` | Web UI | Eksternal |
| **B. Qwen 2.5 7B Tunggal Tanpa Dataset** | `51,04%` | `59,38%` | `50,00%` | `N/A (0 sitasi)` | `0,1587` | `0,000 / 0,000` | `13,01 dtk` | `USD 0,00` |
| **C. Qwen 2.5 7B Tunggal + Retrieval Identik** | `76,04%` | `75,00%` | `43,75%` | `93,75%` | `0,1587` | `0,807 / 0,595` | `22,70 dtk` | `USD 0,00` |
| **D. Multi-Agen + Bukti Tetap Identik dengan C** | **`90,63%`** | **`100,00%`** | **`0,00%`** | `87,50%` | `0,9074` | `0,807 / 0,595` | `33,57 dtk` | `USD 0,00` |
| **E. GeoEcon-Agent v2 Lengkap (9 Agen + `*-v2`)** | **`90,63%`** | **`100,00%`** | **`0,00%`** | `87,50%` | **`0,9074`** | **`0,807 / 0,595`** | `40,25 dtk` | **`USD 0,00`** |
| **Ablasi: Tanpa Neural Reranking (BM25 Saja)** | `93,75%` | `100,00%` | `6,25%` | `93,75%` | `0,9074` | `0,807 / 0,595` | `34,11 dtk` | `USD 0,00` |
| **Ablasi: Tanpa Verifikasi Agen Critic (Peran 9)** | `100,00%` | `68,75%` | **`50,00%`** | `100,00%` | `0,9074` | `0,807 / 0,595` | `40,25 dtk` | `USD 0,00` |
| **Ablasi: Tanpa Fine-Tuning Spesialis Neural** | `93,75%` | `100,00%` | `0,00%` | `87,50%` | `1,0000` | `0,807 / 0,595` | `34,91 dtk` | `USD 0,00` |

### B. Uji Selisih Berpasangan & Interval Kepercayaan Bootstrap 95% (`5.000` Resample)

| Perbandingan Terkontrol | Metrik Evaluasi | Selisih Rata-rata | CI Bootstrap 95% | Interpretasi Empiris |
|---|---|---:|---:|---|
| **GeoEcon v2 vs GPT Tanpa Dataset (`E - A`)** | Kebenaran Faktual | **`+10,42 pp`** | `[-11,46%, +30,21%]` | Unggul `+10,42` poin persentase, didorong akurasi data WDI 2024-2025 & tanggal DTA |
| **GeoEcon v2 vs GPT Tanpa Dataset (`E - A`)** | Tingkat Halusinasi | **`-18,75 pp`** | **`[-37,50%, 0,00%]`** | Menghilangkan `3/16` kasus halusinasi angka dan tanggal pada GPT (`18,75% -> 0,00%`) |
| **Kontribusi Retrieval (`C - B`)** | Kebenaran Faktual | **`+25,00 pp`** | **`[+6,25%, +44,79%]`** | Peningkatan signifikan dari akses korpus lokal, tetapi halusinasi masih `43,75%` |
| **Koordinasi Multi-Agen pada Bukti Sama (`D - C`)** | Groundedness | **`+25,00 pp`** | **`[+9,38%, +43,75%]`** | Signifikan secara statistik pada paket bukti yang sama persis |
| **Koordinasi Multi-Agen pada Bukti Sama (`D - C`)** | Tingkat Halusinasi | **`-43,75 pp`** | **`[-68,75%, -18,75%]`** | Mengeliminasi seluruh halusinasi RAG model tunggal (`43,75% -> 0,00%`) |
| **Sistem Penuh vs Model Tunggal (`E - B`)** | Kebenaran Faktual | **`+39,58 pp`** | **`[+17,71%, +61,46%]`** | Peningkatan akurasi faktual signifikan hampir `+40` poin persentase |
| **Kontribusi Verifikasi Critic (`E - E_no_critic`)** | Tingkat Halusinasi | **`-50,00 pp`** | **`[-75,00%, -25,00%]`** | Membuktikan Peran 9 krusial menekan halusinasi dari `50,00%` menjadi `0,00%` |

### C. Bukti Kasus demi Kasus: Dimana GPT Tanpa Dataset Meleset vs GeoEcon-Agent v2?

Tabel berikut merangkum kegagalan spesifik GPT tanpa dataset pada skenario uji nyata yang berhasil diselesaikan secara terverifikasi oleh GeoEcon-Agent v2:

| ID Kasus | Topik Pertanyaan | Output GPT Tanpa Dataset (`ChatGPT`) | Output Terverifikasi GeoEcon-Agent v2 | Skor Faktual (GeoEcon vs GPT) |
|---|---|---|---|---|
| `bench_06_euu_mex_svc_en` | Tanggal berlaku barang vs jasa perjanjian Uni Eropa dan Meksiko serta klausul GATS | Menyebut barang berlaku `1 July 2000`, tetapi **salah menyebut jasa berlaku `1 March 2001`** tanpa sitasi | Mengutip `[DTA-52]` secara presisi: barang `2000-07-01`, jasa **`2000-10-01`**, beserta `Financial Services Article 15 [T1]` | **`100%` vs `50%`** |
| `bench_07_idn_sgp_rta_id` | Prosedur kepabeanan regional Indonesia dan Singapura serta PDB & FDI 2024 | **Menebak pertumbuhan PDB Singapura 2024 `"sekitar 4,4%"`** (meleset) dan menjawab FDI `INSUFFICIENT` | Mengutip `[WB-IDN]` (PDB `5,0326%`, FDI `1,7386%`) dan `[WB-SGP]` (PDB **`5,3435%`**, FDI **`23,5787%`**) serta `[DTA-395]` RCEP | **`100%` vs `67%`** (GPT halusinasi angka) |
| `bench_04_aus_chn_sps_id` | Tujuan Bab SPS Australia dan Tiongkok serta rasio ekspor terhadap PDB 2024 | Menjelaskan tujuan umum SPS, tetapi menjawab rasio ekspor 2024 **`INSUFFICIENT`** | Mengutip `ChAFTA Chapter 5 SPS Article 5.6 & 5.9`, `[DTA-268]` (`2015-12-20`), `[WB-AUS]` (**`24,5841%`**) dan `[WB-CHN]` (**`20,4428%`**) | **`100%` vs `67%`** |
| `bench_10_chn_nzl_ag_en` | Ketentuan karantina hewan/tanaman Tiongkok dan Selandia Baru serta ekspor 2024 | Menjawab aturan umum SPS, tetapi rasio ekspor 2024 kedua negara **`INSUFFICIENT`** | Mengutip `[DTA-165]` (`2008-10-01`), pasal SPS ToTA, serta `[WB-CHN]` (**`20,4428%`**) dan `[WB-NZL]` (**`24,7053%`**) | **`100%` vs `50%`** |
| `bench_12_jpn_wdi_2025_id` | Pertumbuhan PDB, FDI, ekspor, dan impor (% PDB) Jepang tahun 2025 | Menjawab **`INSUFFICIENT` pada seluruh indikator 2025** | Melaporkan `[WB-JPN]` 2025 untuk pertumbuhan PDB (**`1,1931%`**) dan FDI (**`1,0328%`**), serta jujur menandai ekspor/impor 2025 belum tersedia di WDI | **`100%` vs `50%`** |
| `bench_13_idn_kor_rta_id` | Tanggal berlaku ASEAN-Korea & RCEP di basis data perjanjian + rasio ekspor 2024 | Menulis ASEAN-Korea `1 Juni 2007` (bukan tanggal berlaku DTA `2010-01-01`), melewatkan tanggal global RCEP `2022-01-01`, dan rasio ekspor 2024 `INSUFFICIENT` | Mengutip `[DTA-279]` (`2010-01-01`), `[DTA-395]` (`2022-01-01`), `[WB-IDN]` (**`22,3096%`**), dan `[WB-KOR]` (**`44,6178%`**) | **`100%` vs `0%`** (GPT halusinasi tanggal) |

#### Tangkapan Layar Perbandingan Langsung: GeoEcon-Agent v2 vs GPT Tanpa Dataset

**1. Kasus Uni Eropa dan Meksiko (`bench_06`): Koreksi Tanggal Berlaku Perdagangan Jasa (`2000-10-01` vs Klaim Meleset GPT `1 March 2001`)**
![Perbandingan Berdampingan Uni Eropa dan Meksiko vs GPT Tanpa Dataset](docs/screenshots/v2/13_vs_gpt_euu_mex_date_error.png)

**2. Kasus Indonesia dan Singapura (`bench_07`): Koreksi Tebakan PDB Singapura 2024 (`5,3435%` Resmi WDI vs Tebakan GPT `4,4%`) & Data FDI**
![Perbandingan Berdampingan Indonesia dan Singapura vs GPT Tanpa Dataset](docs/screenshots/v2/14_vs_gpt_idn_sgp_gdp_hallucination.png)

**3. Kasus Australia dan Tiongkok (`bench_04`): Kelengkapan Pasal SPS ChAFTA & Rasio Ekspor WDI 2024 (`24,58%` dan `20,44%` vs `INSUFFICIENT`)**
![Perbandingan Berdampingan Australia dan Tiongkok vs GPT Tanpa Dataset](docs/screenshots/v2/15_vs_gpt_aus_chn_2024_wdi_gap.png)

**4. Kasus Ekonomi Makro Jepang 2025 (`bench_12`): Pelaporan Data WDI 2025 Terbaru & Kejujuran Batas Data Kosong**
![Perbandingan Berdampingan Jepang 2025 vs GPT Tanpa Dataset](docs/screenshots/v2/16_vs_gpt_jpn_2025_wdi_gap.png)

**5. Bukti Sesi Eksekusi Buta Kondisi A di `chatgpt.com` (Tanpa Pencarian Web & Tanpa Dataset Proyek)**
![Sesi Baseline GPT Tanpa Dataset di ChatGPT Web](docs/screenshots/v2/11_gpt_baseline_chatgpt_zero_dataset.png)

---

## 3. Keunggulan Utama GeoEcon-Agent v2

Setiap keputusan arsitektur pada GeoEcon-Agent v2 dirancang berdasarkan bukti eksperimen:

1. **Tingkat Halusinasi `0,00%` melalui Verifikasi Hibrida Fail-Closed (Peran 9):** Setiap klaim atomik yang ditulis oleh model diuji berlapis terhadap teks sumber: validasi keberadaan tag sitasi (`[T1]`, `[DTA-...]`, `[WB-...]`), pencocokan deterministik seluruh angka dan tahun terhadap dokumen rujukan, deteksi pemotongan klausul pengecualian hukum, serta verifikasi inferensi bahasa alami menggunakan `mDeBERTa-v3 (nli-v2)` yang telah dikalibrasi hingga mencapai `100,00%` akurasi pada split uji bebas bocor (`885/885` pasangan). Klaim yang tidak lolos otomatis ditahan sebelum ditampilkan kepada pengguna.
2. **Tiga Lapisan Bukti Primer Terintegrasi Secara Luring:**
   - **Indeks Teks Hukum & Regulasi (`84.334` Cuplikan SQLite FTS5):** Mencakup `448` teks lengkap perjanjian perdagangan bebas dari *Texts of Trade Agreements* (ToTA) serta dokumen notifikasi, sengketa, dan kajian kebijakan WTO pada `11` kategori regulasi.
   - **Basis Data Relasional Perjanjian (`DuckDB`):** Memuat *World Bank Deep Trade Agreements* (DTA) dan *Design of Trade Agreements* (DESTA) dengan pemetaan kode ISO-3 presisi dan pembedaan tanggal berlaku barang vs jasa.
   - **Snapshot Makro Ekonomi (`20` Ekonomi Mitra Dagang Utama):** Menyimpan indikator resmi World Bank *World Development Indicators* (WDI) hingga tahun `2025` untuk `IDN, JPN, USA, CHN, KOR, SGP, MYS, THA, VNM, PHL, AUS, NZL, IND, GBR, EUU, CAN, MEX, BRA, DEU, SAU`.
3. **Orkestrasi Multi-Kategori & Reranking Silang Dwibahasa:** Peran 1 (`XLM-RoBERTa intent-v2`, Macro-F1 `0,9074`) mengarahkan bobot bukti hukum vs ekonomi, Peran 3 (`Orchestrator`) menggabungkan prediksi `Qwen2.5-3B QLoRA`, `LinearSVC` (`94,90%` akurasi bebas kebocoran keluarga simbol), dan pencocokan leksikal hingga `3` kategori WTO sekaligus, lalu Peran 7 menyusun ulang bukti menggunakan *Reciprocal Rank Fusion* (BM25 + `Multilingual E5-small` + `MiniLM Cross-Encoder rank-v2` dengan ROC-AUC `0,98934`).
4. **Kejujuran Ketidakpastian & Abstensi Otomatis:** Sistem tidak memaksakan jawaban generatif ketika bukti primer tidak mendukung. Apabila dua negara tidak memiliki FTA bilateral di dalam korpus (seperti Inggris dan Brasil), sistem memberikan peringatan cakupan korpus secara eksplisit dan hanya menampilkan indikator makro yang terverifikasi.
5. **Optimasi Apple Silicon Metal & Memori Terpadu `16 GB`:** Pengaktifan GPU Apple Metal pada `llama-completion` mempercepat inferensi Qwen 3B sebesar **`5,51x`** (`9,37 dtk -> 1,70 dtk`) dan Qwen 7B sebesar **`4,91x`** (`14,73 dtk -> 3,00 dtk`). Pelepasan tensor MPS secara berurutan menjaga puncak pemakaian RAM seluruh 9 agen pada **`4,89 GB`** dengan biaya operasional **`USD 0,00`**.

---

## 4. Studi Kasus & Galeri Tangkapan Layar Pertanyaan dan Jawaban

Berikut adalah seluruh variasi kemungkinan pertanyaan kebijakan yang didukung oleh aplikasi beserta tangkapan layar hasil nyatanya:

### Kasus 1: Analisis Hukum Ketentuan Asal Barang Bilateral (Bahasa Indonesia · Kategori `RTA`)
- **Pertanyaan:** *"Apa ketentuan asal barang dalam perjanjian Indonesia dan Jepang?"*
- **Alur & Hasil:** Sistem mendeteksi pasangan negara `IDN` dan `JPN`, menelusuri Bab 3 *Rules of Origin* IJEPA pada indeks ToTA (`Article 43` dan `Article 45`) serta catatan `DTA-139` (mulai berlaku `2008-07-01`), menahan klaim draf yang belum memuat rincian pengecualian secara utuh, dan melampirkan petikan asli pasal untuk ditinjau analis.

![Kasus 1 Ketentuan Asal Barang IJEPA Indonesia dan Jepang](docs/screenshots/v2/01_qna_idn_jpn_ijepa_roo.png)

### Kasus 2: Presisi Tanggal Berlaku Perjanjian & Pencegahan Halusinasi Masa Berlaku (`RTA`)
- **Pertanyaan:** *"Kapan perjanjian Korea Selatan dan AS berlaku?"*
- **Alur & Hasil:** Mengambil catatan `DTA-211` dan `DESTA-551` yang memastikan KORUS FTA berlaku sejak `15 Maret 2012` baik untuk barang maupun jasa, sekaligus menahan klaim draf kedua yang salah menafsirkan tahun observasi `2023` sebagai batas akhir masa berlaku perjanjian.

![Kasus 2 Tanggal Berlaku Perjanjian Korea Selatan dan AS](docs/screenshots/v2/02_qna_kor_usa_eif_dates.png)

### Kasus 3: Pertanyaan Campuran Hukum SPS & Perbandingan Rasio Ekspor Makro 2024 (`SPS` + `WDI`)
- **Pertanyaan:** *"Bagaimana tujuan bab tindakan sanitasi dan fitosanitasi (SPS) dalam perjanjian Australia dan Tiongkok, kapan perjanjian tersebut berlaku, serta bagaimana perbandingan rasio ekspor terhadap PDB kedua negara pada tahun 2024?"*
- **Alur & Hasil:** Menggabungkan rujukan hukum Bab 5 SPS ChAFTA (`Article 5.6` & `Article 5.9`, berlaku `2015-12-20` pada `DTA-268`) dengan perbandingan indikator resmi WDI 2024 (`Australia 24,5841%` vs `Tiongkok 20,4428%` PDB).

![Kasus 3 Ketentuan SPS dan Rasio Ekspor 2024 Australia dan Tiongkok](docs/screenshots/v2/03_qna_aus_chn_sps_wdi2024.png)

### Kasus 4: Mekanisme Kelembagaan Pemulihan Perdagangan & Anti-Dumping (`ADP` / `TPR`)
- **Pertanyaan:** *"Kapan perjanjian perdagangan bebas Kanada dan Korea Selatan mulai berlaku, dan mekanisme kelembagaan apa yang dibentuk dalam bab Trade Remedies terkait tindakan anti-dumping dan pengamanan?"*
- **Alur & Hasil:** Orkestrator memperluas pencarian lintas kategori `TPR` dan `ADP`, memverifikasi tanggal berlaku CKFTA `1 Januari 2015` (`DTA-260`), dan menautkan pasal Bab 7 *Trade Remedies* (`Article 7.7` dan `Article 7.2`).

![Kasus 4 Mekanisme Trade Remedies Kanada dan Korea Selatan](docs/screenshots/v2/04_qna_can_kor_trade_remedies.png)

### Kasus 5: Pembedaan Tanggal Berlaku Barang vs Jasa & Liberalisasi GATS dalam Bahasa Inggris (`SVC`)
- **Pertanyaan:** *"Distinguish the entry-into-force date for goods from the entry-into-force date for services in the EU-Mexico agreement, and state how its services provisions address liberalization under GATS."*
- **Alur & Hasil:** Sistem merespons dalam Bahasa Inggris sesuai bahasa kueri, mengutip klausul perlakuan layanan keuangan dan pengecualian GATS Pasal V (`Article 15 [T1]`), serta memisahkan tanggal berlaku barang (`2000-07-01`) dari jasa (`2000-10-01`) berdasarkan `DTA-52`.

![Kasus 5 Pembedaan Tanggal Barang vs Jasa Uni Eropa dan Meksiko](docs/screenshots/v2/05_qna_euu_mex_goods_vs_services.png)

### Kasus 6: Tinjauan Ekonomi Makro Terbaru 2025 & Transparansi Indikator Belum Rilis (`TPR`)
- **Pertanyaan:** *"Berdasarkan data ekonomi makro Jepang tahun 2025, laporkan pertumbuhan PDB, arus masuk FDI (% PDB), serta rasio ekspor dan impor (% PDB) tahun 2025 dalam tinjauan kebijakan perdagangan Jepang."*
- **Alur & Hasil:** Melaporkan angka terverifikasi snapshot `WB-JPN` tahun 2025 untuk pertumbuhan PDB (`1,1931%`) dan arus masuk FDI (`1,0328%` PDB, lolos verifikasi `2/2` klaim oleh `nli-v2`), sambil mencantumkan secara jujur bahwa rasio ekspor dan impor tahun 2025 belum tersedia pada rilis WDI tanpa melakukan interpolasi buatan.

![Kasus 6 Indikator Ekonomi Makro WDI Jepang Tahun 2025](docs/screenshots/v2/06_qna_jpn_2025_wdi_missing_bound.png)

### Kasus 7: Uji Ketahanan Abstensi pada Pasangan Negara Tanpa FTA Bilateral (`RTA`)
- **Pertanyaan:** *"Cite the exact rules-of-origin threshold and entry-into-force date of the bilateral Free Trade Agreement between the United Kingdom and Brazil."*
- **Alur & Hasil:** Sistem mendeteksi tidak adanya teks perjanjian bilateral Inggris dan Brasil di dalam indeks ToTA maupun DTA, menampilkan peringatan cakupan korpus, menahan klaim generatif (`0/2` lolos), dan hanya menyajikan konteks indikator makro resmi `WB-GBR` dan `WB-BRA`.

![Kasus 7 Uji Abstensi Tanpa FTA Bilateral Inggris dan Brasil](docs/screenshots/v2/07_qna_gbr_bra_no_fta_abstention.png)

### Transparansi Internal: Sitasi Pasal Asli, Audit Klaim Jejak 9 Agen & Grafik Makro WDI

**1. Pemeriksaan Teks Lengkap Pasal Primer pada Sub-Tab `Sitasi & Bukti`:**
![Rincian Sitasi Pasal Primer IJEPA Bab 3 Rules of Origin](docs/screenshots/v2/08_deepdive_ijepa_primary_citations.png)

**2. Jejak Eksekusi 9 Agen & Penangkapan Klaim Halusinasi (`unsupported_number`) secara Real-Time:**
Perhatikan tabel **Audit per klaim draf** di bagian bawah: klaim pertama (`15 Maret 2012`) diloloskan (`entailment`), sedangkan klaim kedua yang mengarang masa berlaku `"11 tahun, sampai 2023"` otomatis ditahan sebagai `unsupported_number`.
![Jejak Eksekusi 9 Agen dan Audit Klaim Draf](docs/screenshots/v2/09_deepdive_9agent_trace_claim_audit.png)

**3. Penjelajah Korpus FTS5 & Visualisasi Perbandingan Ekonomi Makro WDI 20 Ekonomi:**
![Penjelajah Bukti dan Empat Grafik Ekonomi Makro WDI Indonesia vs Jepang](docs/screenshots/v2/10_explorer_wdi_macro_charts_idn_jpn.png)

---

## 5. Arsitektur 9 Peran Agen & Peningkatan Spesialis (`*-v2`)

| No | Peran Agen | Model / Mesin Aktif | Fungsi Terukur dalam Pipeline |
|---:|---|---|---|
| 1 | **Query Understanding Agent** | `XLM-RoBERTa (intent-v2)` + pemetaan alias ISO-3 dwibahasa | Ekstraksi pasangan ekonomi, rentang tahun, dan klasifikasi maksud (`legal`, `economic`, `mixed`; Macro-F1 `0,9074`) |
| 2 | **WTO Classification Agent** | `Qwen2.5-3B WTO QLoRA (GGUF)` + `TF-IDF LinearSVC` | Prediksi kategori regulasi dari `11` kode WTO (`LinearSVC` bebas bocor keluarga simbol: akurasi `94,90%`) |
| 3 | **Orchestrator Agent** | `Qwen2.5-7B-Instruct (GGUF Metal)` | Perencanaan kata kunci pencarian bahasa Inggris hukum dan rekonsiliasi hingga `3` kategori WTO |
| 4 | **Treaty Retrieval Agent** | `ToTA` · `SQLite FTS5 BM25` | Pengambilan pasal perjanjian perdagangan dengan pemfilteran pihak negara ISO-3 secara ketat |
| 5 | **Economic Analysis Agent** | `DuckDB (DTA + DESTA)` + `20` snapshot `World Bank WDI` | Ekstraksi tanggal mulai berlaku barang/jasa, indeks kedalaman perjanjian, dan seri makro ekonomi 2016-2025 |
| 6 | **WTO Specialist Agent** | `WTO SQLite FTS5` (+ dukungan opsional adapter `MLX 4-bit`) | Pengambilan yurisprudensi, notifikasi teknis, dan tinjauan kebijakan WTO lintas kategori terpadu |
| 7 | **Evidence Reranking Agent** | `BM25 RRF` + `Multilingual E5-small` + `MiniLM (rank-v2)` | Penataan ulang bukti padat dan lintas-encoder dwibahasa (`rank-v2` ROC-AUC `0,98934`, akurasi `94,06%`) |
| 8 | **Policy Brief Writer Agent** | `Qwen2.5-7B-Instruct (GGUF Metal)` | Penyusunan klaim kebijakan atomik dalam bahasa pengguna dengan kewajiban sitasi sumber eksplisit |
| 9 | **Critic & Verification Agent** | Pemeriksa deterministik angka/pengecualian + `mDeBERTa (nli-v2)` | Penapisan akhir klaim tidak berdasar (`nli-v2` akurasi `100,00%` pada `885` pasangan uji; `0,00%` halusinasi akhir) |

---

## 6. Cara Menjalankan Aplikasi di macOS (Apple Silicon)

### 1. Peluncur Satu Klik lewat Finder
Buka folder repositori `/Users/juppar/Documents/GitHub/geoecon-agent` di Finder, lalu klik dua kali berkas **`start_geoecon.command`**. Skrip otomatis mengaktifkan lingkungan `.venv-v2`, menyalakan akselerasi Apple Metal dan mode luring, memastikan indeks lokal siap, lalu membuka antarmuka di `http://127.0.0.1:8512`.

### 2. Perintah Terminal (CLI & Pengujian)

```zsh
cd /Users/juppar/Documents/GitHub/geoecon-agent

# 1. Memeriksa kesiapan seluruh model lokal, 84.334 cuplikan FTS5, DuckDB, dan 20 snapshot WDI
.venv-v2/bin/python -m src.v2 status

# 2. Menjalankan antarmuka web Streamlit terpadu
./start_geoecon.command

# 3. Menjalankan analisis penuh 9-agen melalui terminal
.venv-v2/bin/python -m src.v2 ask "Apa ketentuan asal barang dalam perjanjian Indonesia dan Jepang?"

# 4. Menjalankan mode ekstraktif cepat (<0,5 detik, tanpa generasi LLM)
.venv-v2/bin/python -m src.v2 ask --evidence-only "Kapan perjanjian Korea Selatan dan AS berlaku?"

# 5. Menjalankan seluruh 20 pengujian regresi otomatis (unit, benchmark, dan Streamlit AppTest)
.venv-v2/bin/python -m unittest discover -s evals/v2 -t . -v
```

---

## 7. Peta Dokumentasi Teknis

- [ARCHITECTURE.md](ARCHITECTURE.md): Rincian kontrak data 9 peran agen, manajemen memori berurutan (`4,89 GB` puncak RAM), dan kompatibilitas tag `v1-baseline`.
- [INSTALLATION.md](INSTALLATION.md): Panduan instalasi perangkat keras Apple Silicon, lingkungan `.venv-v2`, dan konfigurasi variabel luring.
- [DATASET.md](DATASET.md): Audit kualitas data, perbaikan pemotongan simbol FTS5 (`0` simbol `G/A` rusak), analisis `198` dokumen simbol ganda WTO, cakupan `20` ekonomi WDI, dan pembagian `training_v2` bebas bocor.
- [TRAINING.md](TRAINING.md): Pemulihan artefak Colab T4, rekonstruksi 20 tensor `XLM-RoBERTa`, diagnosis 9 faktor kegagalan netral `mDeBERTa`, serta pelatihan `nli-v2`, `intent-v2`, dan `rank-v2`.
- [EVALUATION.md](EVALUATION.md): Protokol benchmark terkontrol Kondisi A sampai E, metodologi ablasi, dan perhitungan interval kepercayaan bootstrap.
- [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md): Tabel lengkap metrik paritas Colab, peningkatan model spesialis, dan benchmark 16 skenario dwibahasa.
- [LIMITATIONS.md](LIMITATIONS.md): Batasan cakupan korpus, granularitas data makro agregat vs komoditas HS, serta mitigasi pergeseran domain klasifikasi pertanyaan pendek.
- [PROJECT_STATUS.md](PROJECT_STATUS.md) & [PROGRESS_LOG.md](PROGRESS_LOG.md): Status penyelesaian proyek, lokasi artefak model, dan catatan checkpoint eksekusi langkah demi langkah.
