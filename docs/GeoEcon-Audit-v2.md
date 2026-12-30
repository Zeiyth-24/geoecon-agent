# GeoEcon-Agent | Audit dan rencana eksperimen v2

29 Desember 2026 · Sesi 1 · Diagnosis lokal dan uji awal

**Tujuan penelitian.** Pada pertanyaan kebijakan perdagangan Indonesia dan mitranya, apakah GeoEcon dengan spesialis terlatih dan akses sumber terkurasi lebih akurat daripada satu model GPT yang hanya menerima soal? Ukur pula seberapa besar perubahan skor berasal dari data, pelatihan dan koordinasi agen. GPT masih membawa pengetahuan pralatih. Yang bisa dikendalikan ialah akses saat pengujian.

**Keputusan awal.** Pertahankan aplikasi lama sebagai pembanding. Pisahkan klasifikasi dokumen dari penulisan analisis. Prioritaskan validitas data dan pengukuran sebelum memakai GPU untuk melatih ulang Qwen. Belum ada hasil pertandingan dengan GPT.

## 1. Temuan yang berhasil direproduksi

| Prioritas | Bukti lokal | Dampak dan tindak lanjut |
|---|---|---|
| Kritis | Dari 5 skenario lama, multi-agent menang 4. JSON classifier valid 5/5, kategorinya tepat 3/5. Indonesia–UE dan Indonesia–Jepang sama-sama diprediksi TPR, sementara acuan masing-masing TBT dan RTA. Keduanya tetap menang. | Skor kemenangan tidak menunjukkan apakah classifier membantu. Nilai kategori, klaim faktual dan rekomendasi secara terpisah. |
| Kritis | Pada kasus subsidi AS–Tiongkok, Critic memberi 1,00 dan juri memberi grounding 3/5. Juri menyebut angka 2.000 dokumen SCM sebagai halusinasi. DuckDB lokal memang berisi 2.000 dokumen SCM dan referensi juri tidak menyertakan statistik itu. | Itu jumlah dalam korpus yang dibatasi per kategori. Klaim tentang total global tetap perlu bukti lain. Alasan kekalahan perlu ditinjau, hasil lama tetap disimpan. |
| Kritis | Dengan respons Critic tiruan berupa objek kosong, sistem memberi 0,90 dan lolos dengan 0 klaim. Teks `"false"` juga lolos meski skornya 0,12. | Wajibkan tipe boolean ketat, jumlah klaim positif dan konsisten, dukungan bukti dan perhitungan skor di kode. Tandai respons cacat sebagai gagal diverifikasi. Uji simulasi ini tidak membuktikan kejadian itu terjadi di lima laporan lama. |
| Kritis | Kueri Korea Selatan–AS memberi 8 baris dengan WBID 211. Kolom `entry_year` berisi 2016–2023, sementara tabel induk menyimpan 15 Maret 2012 untuk barang dan jasa. Hasil Indonesia–Jepang berisi 3 WBID unik dari 8 baris. | Kueri mengelompokkan observasi menurut `entry` yang berubah per tahun. Gabungkan per WBID sebelum membatasi jumlah hasil. Pisahkan tanggal berlaku, tahun observasi dan aksesi tiap anggota. |
| Tinggi | Tahun G/TBT/N/USA/2027 tersimpan 2027 meski kepala dokumen bertanggal 2 Agustus 2023. G/SG/Q1/BRA/3 bertanggal 15 Mei 1997 tersimpan 2029 dari kode 97-2029. Simbol G/TBT/N/EU/542/Add.1 terpotong menjadi G/TBT/N/EU/542/A. | Ekstrak tanggal dan simbol lengkap di satu tempat. Validasi terhadap kepala dokumen dan bangun ulang metadata serta indeks secara terpisah dari versi lama. |
| Tinggi | Fungsi pemetaan negara menghasilkan JEP untuk Jepang, TIO untuk Tiongkok dan AME untuk Amerika Serikat. Pencarian DESTA Indonesia–China memasukkan ASEAN–Hong Kong karena teks negara memuat kata China. | Gunakan tabel alias dua bahasa dengan ID yang konsisten, cocokkan pihak secara tepat dan tolak negara tak dikenal. Ini pengujian fungsi langsung. Orchestrator bisa menerjemahkan sebagian nama lebih dulu. |
| Tinggi | Match pada cache kelima prompt baseline mengarah ke gemini-3.5-flash-lite. Teks alasan juri cocok dengan dua model Gemini, 4 Lite dan 1 Flash. Rerata latensi single-agent tercatat 0,38 ms. | Cache memberi petunjuk historis, log final tidak merekam identitas model tiap panggilan. Uji ulang dengan versi terkunci, tanpa cache dan tanpa perpindahan backend otomatis. |
| Tinggi | ID ketiga split terpisah. Ada 3 salinan tambahan pada train, 1 cuplikan val dan 1 test identik dengan train setelah normalisasi. Semua 660 ID test muncul di Parquet RAG. | Inferensi LoRA langsung tidak mencari dokumen. Irisan ini berisiko jika retrieval dengan label diaktifkan pada tes klasifikasi. Pisahkan keluarga dokumen, revisi dan templat sebelum melatih ulang. |
| Tinggi | Label berasal dari regex pada nama berkas atau 300 karakter awal. Ada 193 dokumen dengan awalan G/ADP/ atau G/SCM/ yang kategorinya berbeda dari awalan tersebut. | Tinjau sampel konflik beserta isi dokumen. Angka ini menunjukkan kandidat pemeriksaan, bukan jumlah pasti label salah. Bedakan seri dokumen, instrumen kebijakan dan sengketa. |

## 2. Gap desain yang terlihat di kode

- **Pelatihan.** Notebook 01 melatih Qwen 2.5 3B untuk mengklasifikasikan cuplikan WTO. Orchestrator, penulis dan Critic dipandu prompt. Di aplikasi, classifier menerima ringkasan pendek buatan orchestrator. Perubahan bentuk input dapat memengaruhi akurasi.
- **Koordinasi.** Di `src/agents/orchestrator.py`, RAG, MCP dan LoRA bekerja paralel. Filter kategori WTO mengikuti `plan.wto_category_hint`. Hasil LoRA masuk ke penulis sesudah pencarian. Jika prediksi berbeda, belum ada aturan rekonsiliasi atau pencarian ulang. Coba pencarian dua kategori bila ragu dan ukur dampaknya.
- **Cakupan bukti.** RAG menyimpan sampai 8 cuplikan. Penulis menerima maksimal 6 dan masing-masing dipotong pada 500 karakter. Hitung apakah pasal yang dibutuhkan ditemukan dan benar-benar mendukung kalimat yang disitasi. Untuk argumen hukum, bedakan teks perjanjian, notifikasi dan putusan. Untuk dampak ekspor per produk, lima indikator makro agregat belum cukup. Tambahkan data bilateral per produk dan tahun atau batasi kesimpulan.
- **Juri.** Di `evals/run_agent_evals.py`, referensi dibentuk dari hasil multi-agent. Juri hanya melihat sebagian data dan metadata sitasi. Jika nilai rubrik hilang, rerata memakai 4 untuk multi dan 3 untuk single. Hapus nilai bawaan itu dan catat kegagalan penilaian. Tidak ada bukti nilai bawaan dipakai dalam lima kasus tersebut.
- **Isolasi.** `save_to_memory=False` tetap membaca arsip. Cache router tidak menyertakan nama model dalam kuncinya. Jika Ollama gagal, classifier dapat beralih ke model umum. Evaluasi berikutnya perlu menonaktifkan pembacaan memori, mengunci model dan mencatat backend, token, latensi serta percobaan gagal untuk setiap soal. Ollama lokal tidak merespons saat audit.
- **Indikator keberhasilan.** Respons basis data yang berisi daftar kosong masih dapat dihitung berhasil. Satu indikator tersedia pada negara fokus sudah cukup untuk status sukses makro. Bedakan keberhasilan teknis, kecukupan bukti dan kebenaran isi.

## 3. Eksperimen lokal sesi 1

Dua classifier TF-IDF dan LinearSVC dilatih di memori pada 5.277 cuplikan unik. Fitur hanya berasal dari teks. Dari 660 cuplikan validasi, satu duplikat persis dan 45 cuplikan serupa disaring. Penyaringan memakai kosinus minimal 0,80 pada himpunan urutan lima kata dengan angka dinormalisasi, dibandingkan dengan train dan baris validasi sebelumnya. Ini pendekatan awal yang belum menjamin setiap keluarga dokumen terpisah.

| Metode | Validasi dokumen | Macro-F1 | Sepuluh pertanyaan lama |
|---|---:|---:|---:|
| Kata 1–2 gram | 603/614 (98,21%) | 0,98201 | 8/10 |
| Karakter 3–5 gram dalam batas kata | 604/614 (98,37%) | 0,98366 | 5/10 |
| Rata-rata skor kedua classifier | 603/614 (98,21%) | 0,98204 | 7/10 |

Pertanyaan lama diberikan langsung, sebagian mengandung singkatan target. Jumlahnya kecil, bahasanya campuran dan inputnya berbeda dari ringkasan orchestrator. Uji ini hanya mendiagnosis perbedaan tugas. Belum ada dasar untuk membandingkan angka di atas dengan LoRA pada 660 test, GPT, atau kualitas laporan akhir. Bobot percobaan tidak disimpan. Skrip bisa melatih ulang secara lokal.

## 4. Rencana per sesi

| Sesi | Pekerjaan dan titik berhenti |
|---|---|
| 1 · selesai | Audit, dua pembanding lokal, uji pertanyaan lama, 11 batch manual dan pemeriksaan penyimpanan progres. |
| 2 · berikutnya | Perbaiki Critic, pemetaan negara, duplikasi dan tahun. Buat uji regresi dari contoh di bagian 1. Simpan data hasil perbaikan dalam versi terpisah. |
| 3 | Susun acuan independen untuk skenario berbahasa Indonesia dan Inggris. Pisahkan latih, validasi dan tes berdasarkan keluarga, kasus dan waktu. Kunci rubrik dan sumber bertanggal sebelum melihat keluaran model. |
| 4 | Latih classifier pada pertanyaan kebijakan dan cuplikan. Uji peringkat ulang pasal dengan contoh relevan dan contoh mirip yang salah. Bandingkan pencarian memakai prediksi LoRA, prediksi orchestrator dan gabungan. |
| 5 | Integrasikan spesialis, cek angka dan pasal per klaim, izinkan jawaban “bukti belum cukup”. Jalankan pilot buta untuk mengestimasi selisih dan menentukan jumlah skenario final. |
| 6 | Jalankan tes terkunci per batch. Simpan hasil per soal, biaya, latensi dan kegagalan. Sajikan selisih berpasangan beserta interval kepercayaan serta contoh benar dan salah. |

## 5. Cara menguji klaim kemenangan

**Contoh soal untuk pengembangan.** “Dalam analisis kerja sama Indonesia–Jepang, bedakan perjanjian bilateral dari kerangka ASEAN–Jepang. Kapan masing-masing mulai berlaku, apa perbedaan ketentuan kepabeanannya, dan bukti apa yang masih dibutuhkan untuk menyimpulkan dampaknya pada ekspor?” Kunci jawaban harus memuat sumber, tanggal, kutipan pasal yang diterima, serta batas kesimpulan. Jangan jadikan contoh yang sudah dibahas sebagai tes final.

| Kondisi | Akses dan tujuan |
|---|---|
| A · GPT tanpa sumber proyek | Hanya soal dan petunjuk format. Tanpa web, file, memori, contoh atau retrieval. Pembanding utama. |
| B · Model penulis tunggal | Model penulis GeoEcon, tanpa data. Mengukur titik awal model yang dipakai aplikasi. |
| C · Model penulis tunggal dengan bukti | Model yang sama dengan B, menerima paket bukti yang sama dengan D. Mengukur kontribusi data dan menjadi kontrol koordinasi. |
| D · Multi-agent dengan bukti tetap | Model penulis dan paket bukti sama dengan C. Bandingkan C dan D dengan batas token yang sepadan. |
| E · Sistem penuh | Pencarian dinamis, spesialis terlatih dan verifikasi. Jalankan ulang tanpa spesialis terlatih, dengan semua komponen lain tetap sama. |

Bandingkan E dan A untuk klaim kegunaan sistem. Bandingkan D dan C untuk kontribusi koordinasi, lalu E dengan dan tanpa spesialis untuk kontribusi pelatihan. Laporkan bila satu agen dengan bukti setara atau lebih baik.

**Usulan metrik utama.** Bagi jumlah fakta wajib yang dijawab benar dengan jumlah fakta wajib per soal, lalu rata-ratakan per kasus. Periksa pula jumlah klaim salah tambahan, kualitas rekomendasi secara buta dan kemampuan menahan diri saat sumber tidak cukup. Nilai fakta yang benar walau GPT tidak menggunakan kode sitasi internal. Ukur ketepatan sitasi secara terpisah. Gunakan selisih skor berpasangan per kasus dan interval bootstrap 95% dengan pengelompokan keluarga kasus. Klaim unggul hanya bila batas bawah selisih di atas nol pada tes terkunci dan tingkat klaim salah memenuhi kriteria yang disepakati sebelum tes. Laporkan ketidakpastian jika hasil belum meyakinkan.

## 6. Melanjutkan pekerjaan

Jalankan dari direktori utama proyek dengan lingkungan Python yang tersedia.

```sh
.venv/bin/python -m evals.v2.audit
.venv/bin/python -m unittest evals.v2.test_pilot -v
.venv/bin/python -m evals.v2.pilot
.venv/bin/python -m evals.v2.transfer
.venv/bin/python -m evals.v2.score a973b2380290
```

Run `a973b2380290` menyimpan ringkasan dan 11 berkas prompt berisi 3 soal per batch di `data/processed/v2/a973b2380290/prompts`. Skor GPT saat ini belum tersedia. Subset 33 soal berasal dari validasi untuk menguji alur kerja. Gunakan hanya berkas prompt pada sesi GPT terpisah tanpa konteks proyek. Jangan berikan direktori proyek, kunci jawaban atau laporan. Catat model dan mode yang sama di setiap batch. Bila model tidak dapat dikunci, tandai hasil sebagai eksplorasi manual.

Contoh format pencatatan setelah menerima jawaban asli, dengan variabel shell berisi nama model dan respons JSON mentah. Bentuk jawaban berupa objek dengan ID q001, q002, q003 untuk batch pertama dan satu kode kategori per ID.

```sh
.venv/bin/python -m evals.v2.score a973b2380290 --batch 1 --model "$MODEL" --response "$RESPONSE"
```

Skrip menolak ID ganda, ID hilang, perubahan nama model dan penimpaan jawaban yang berbeda. Kategori tak dikenal dihitung salah. Skor ditampilkan sesudah semua batch lengkap. Tidak ada penggunaan API berbayar dalam sesi 1.

**Catatan untuk sesi berikutnya.** Mulai dari sesi 2 dengan menjalankan audit lebih dulu. Bandingkan keluaran sesudah perbaikan. Pertahankan berkas hasil lama agar klaim awal tetap bisa ditelusuri.
