# GeoEcon v2 · Validasi Colab pada 29 Desember 2026

[Notebook beserta hasil eksekusi](https://colab.research.google.com/drive/1k4JV9QCzG68F7AmJGWrjsY4k90Y5ZzjM)

| Komponen | Validasi | Interpretasi |
|---|---|---|
| SVM WTO | 608/635 benar, macro-F1 0,9574 | Prediksi 11 topik dari 70 kata pertama. Sebanyak 22 input yang juga ada di data latih dikeluarkan dari validasi. |
| XLM-R | 6, 8, 11, lalu 12 benar dari 12 | Empat epoch pada 96 pertanyaan bertemplat. Perlu uji pertanyaan baru. |
| E5 | ROC-AUC 0,99520 | 320 pasangan pertanyaan dan teks tanggal berlaku. |
| MiniLM | ROC-AUC 0,99516 | Pasangan sama dengan E5. Selisih kecil belum cukup untuk memilih model. |
| mDeBERTa | 296/480 benar, macro-F1 0,4955 | Tidak mengenali satu pun dari 160 klaim netral. Hindari persetujuan otomatis atas klaim berbasis NLI saja. |

## Pemeriksaan klaim

| Label asli | Diprediksi didukung | Diprediksi netral | Diprediksi bertentangan |
|---|---:|---:|---:|
| Didukung | 160 | 0 | 0 |
| Netral | 103 | 0 | 57 |
| Bertentangan | 24 | 0 | 136 |

Prediksi diukur pada klaim sintetis. Uji ini belum membandingkan GeoEcon dengan GPT. Hanya XLM-R yang dilatih di antara empat Transformer. QLoRA WTO dan pelatihan tambahan MiniLM serta mDeBERTa tidak dijalankan.

## Data ekonomi

Dua snapshot [World Bank WDI](https://data.worldbank.org/) diambil ulang di Colab melalui api.worldbank.org/v2/country/IDN;JPN/indicator/ dengan kode indikator di setiap JSON. Indonesia mencakup 50 nilai. Jepang mencakup 48 nilai karena rasio ekspor dan impor 2025 belum tersedia. Pilih 2024 jika membutuhkan kelima indikator untuk kedua negara. Angka ekspor dan impor adalah persentase terhadap PDB nasional. Jangan menafsirkannya sebagai arus bilateral.

Arsip ini memuat dua snapshot, ringkasan metrik dan catatan evaluasi. Bobot model tersimpan terpisah di sesi Colab.
