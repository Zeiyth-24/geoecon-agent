# GeoEcon v2 | Panduan menjalankan versi lokal

**Checkpoint 29 Desember 2026.** Versi ini memakai data proyek LLM dan model yang sudah ada di Mac. Aplikasi lama tetap tersedia. Untuk menjalankan v2, buka folder proyek LLM di Finder dan klik dua kali `start_geoecon_v2.command`. Halaman Streamlit memakai port 8512 di komputer sendiri. Tutup proses melalui Control+C di Terminal.

## Pilih alur sesuai kebutuhan

| Mode | Yang berjalan | Batasan |
|---|---|---|
| Bukti saja | Pencarian teks, klasifikasi leksikal, DuckDB, daftar sumber dan petikan | Tidak menulis analisis generatif. Audit semantik tidak berjalan. |
| Analisis Qwen | Classifier WTO 3B, perencanaan dan penulisan 7B, pencarian lokal, pemeriksaan klaim | Mode CPU hemat memori. Waktu tiap soal dapat mencapai beberapa menit. |
| Model tambahan | Memakai checkpoint Transformer yang sudah tersedia dan siap | Memerlukan pemasangan terpisah. Lihat indikator di panel samping dan jejak eksekusi. |

Alur inferensi tidak memanggil Gemini, Groq, OpenAI, Qdrant Cloud, atau server Ollama. Aplikasi menggunakan llama-completion dari llama.cpp dan membaca file Qwen 7B yang sudah disimpan Ollama. Model classifier dibaca langsung dari GGUF proyek. Komponen dijalankan berurutan. Untuk mencoba GPU di luar lingkungan pengujian, jalankan `GEOECON_METAL=1 ./start_geoecon_v2.command`. Kinerja Metal belum diukur.

## Status sembilan peran

| Peran | Implementasi teruji | Perlu disiapkan |
|---|---|---|
| Pemahaman pertanyaan | Nama dan kode negara, tahun, kosakata Indonesia–Inggris | XLM-RoBERTa untuk prediksi jenis pertanyaan |
| Klasifikasi | Qwen2.5 3B QLoRA lama, SVM baru dari 5.277 cuplikan unik, petunjuk leksikal | Validasi pada pertanyaan pengguna baru |
| Orchestrator | Qwen2.5 7B, pencarian beberapa kategori bila prediksi berbeda | Pengukuran manfaat routing |
| Perjanjian | Filter pihak dan pencarian SQLite FTS5 untuk ToTA | E5 untuk pemeringkatan ulang kandidat |
| Ekonomi | DuckDB, World Bank DTA dan DESTA | Snapshot WDI aktual perlu koneksi |
| WTO | Pencarian korpus WTO dengan kategori hasil klasifikasi | Adapter Qwen 3B terpisah untuk ekspansi kueri |
| Pemeringkatan | BM25, relevansi negara dan bab | E5 dan mMiniLMv2 |
| Penulisan | Qwen2.5 7B, dua klaim singkat dengan sumber dan satu usulan bersyarat | Uji kualitas laporan yang lebih panjang |
| Verifikasi | Pemeriksaan ID, angka, pengecualian, rujukan silang dan pemeriksaan internal Qwen | mDeBERTa NLI dan evaluasi independen |

Pencarian memakai indeks lokal 84.334 cuplikan yang dibangun dari Parquet lama. Metadata diperbaiki pada salinan indeks. Tanggal atau nomor dokumen yang tidak dapat dipastikan perlu diperiksa pada sumber. Catatan DTA ditampilkan langsung dari basis data dan tidak dihitung sebagai klaim hasil generasi. Dokumen WTO terkait dapat membahas negara lain. Periksa konteks sebelum menjadikannya dasar hukum. Bendera cakupan DTA tidak menjelaskan isi kewajiban hukum.

## Perintah lokal

Dari folder proyek, jalankan perintah yang dibutuhkan.

```sh
.venv/bin/python -m src.v2 status
.venv/bin/python -m src.v2 prepare
.venv/bin/python -m src.v2 ask "Kapan perjanjian Korea Selatan dan AS berlaku?" --mode evidence
.venv/bin/python -m src.v2 ask "Apa ketentuan asal barang dalam perjanjian Indonesia dan Jepang?"
.venv/bin/python -m unittest discover -s evals/v2 -t . -v
```

Perintah prepare membuat indeks dan SVM bila belum tersedia. Untuk memaksa bangun ulang setelah memperbarui korpus atau split latih, jalankan `python -m src.v2.corpus` atau `python -m src.v2.learn` dalam lingkungan proyek. Gunakan `GEOECON_QWEN7_GGUF` untuk menunjuk ke file Qwen 7B lain dengan format chat yang sama. Hanya gunakan file model dan joblib lokal tepercaya.

## Langkah yang memerlukan koneksi

Jaringan keluar terblokir saat pengembangan. Skrip unduhan dan pelatihan neural belum berhasil dijalankan dalam sesi ini. Semua langkah berikut opsional untuk menjalankan versi lokal yang teruji.

1. Jalankan `./setup_geoecon_models.command` untuk membuat lingkungan terpisah `.venv-v2`, mengunduh E5, MiniLM, mDeBERTa dan XLM-R, lalu melatih kepala klasifikasi intent dan satu lapisan atas XLM-R. Unduhan dapat berukuran beberapa GB. Launcher memakai lingkungan ini setelah seluruh proses berhasil.
2. Jalankan `.venv/bin/python -m src.v2 refresh IDN JPN` untuk menyimpan snapshot indikator makro dari World Bank. Hanya kode negara dan indikator yang dikirim. Snapshot berhasil disimpan per negara dengan penanda waktu. Sistem memilih snapshot terakhir dan tidak mengisi tahun yang hilang dengan tebakan.
3. Untuk percobaan spesialis WTO, jalankan `./train_wto_v2.command` pada Mac dengan MLX dan Metal. Kode mengunduh Qwen2.5-3B-Instruct, mengonversinya ke MLX 4-bit dan melatih adapter 200 iterasi. Bobot classifier lama tetap utuh. Proses menyimpan checkpoint tiap 50 iterasi. Jika diulang dari checkpoint sebelum selesai, jumlah iterasi merupakan anggaran tambahan. Adapter ini memperluas kata kunci berdasarkan topik. Jangan menganggapnya ahli penalaran hukum.
4. Untuk melatih kandidat tambahan secara terpisah, gunakan `.venv-v2/bin/python -m src.v2.setup_models rank --tune` dan `.venv-v2/bin/python -m src.v2.setup_models nli --tune`. Keduanya menghasilkan direktori kandidat yang tidak dipromosikan otomatis. Bandingkan dengan model awal pada contoh nyata sebelum mengubah model aktif.

Data pengembangan ada di `data/processed/v2/training`. Jumlah contoh latih dan validasi untuk intent adalah 96 dan 12, untuk pemeringkatan 1.268 dan 320, untuk NLI 1.902 dan 480, serta untuk ekspansi WTO 5.277 dan 659. Label menggunakan templat, tanggal perjanjian dan kategori dokumen lama. Ini data percobaan dengan risiko bias templat. Cakupannya perlu diperluas dan ditinjau sebelum dipakai untuk klaim penelitian.

## Evaluasi bertahap

```sh
.venv/bin/python -m evals.v2.replay --mode evidence --limit 3
.venv/bin/python -m evals.v2.replay --mode local --limit 1
```

Setiap perintah membatasi jumlah kasus baru. Hasil disimpan per soal di `data/processed/v2/replays`. Ulangi perintah untuk melanjutkan. Perubahan data, kode atau model dapat menghasilkan ID run baru. Replay menonaktifkan Transformer tambahan agar jalur dasar dapat dibandingkan. Sepuluh skenario lama memuat petunjuk kategori. Kesamaan label pada skenario ini tidak mengukur kemenangan melawan GPT.

**Pengujian sesi ini.** Enam belas tes otomatis lulus, termasuk simulasi Streamlit, validasi tanggal, pengenalan pihak, isolasi jaringan dalam mode bukti dan pemeriksaan klaim. Pencarian berhasil dilanjutkan dari tiga kasus hingga sepuluh kasus. Lima skenario memiliki kandidat pasal ToTA. Uji CPU untuk Indonesia–Jepang menahan kedua klaim setelah menemukan pengecualian yang belum dijelaskan lengkap dan rujukan pasal lain. Aplikasi menyediakan petikan sumber agar hasil dapat diperiksa. Pemeriksa internal masih dapat keliru dan belum menggantikan evaluasi pakar.

**Batas paket.** Arsip ini adalah tambahan untuk folder proyek LLM yang sudah ada. Tidak ada API key, bobot model, data mentah, isi cache percakapan atau indeks berukuran besar di dalam arsip. Pengujian dengan GPT, klaim superioritas dan pengukuran performa semua model neural masih tertunda.


## Dua contoh uji CPU

| Pertanyaan | Durasi | Hasil pemeriksaan internal |
|---|---:|---|
| Asal barang Indonesia–Jepang | 119.6 detik | Dua klaim ditahan karena pengecualian dan rujukan silang. |
| Tanggal berlaku Korea Selatan–AS | 157.6 detik | Satu klaim diterima sesuai DTA-211. Satu ditahan karena angka tidak cocok. |

Ini observasi proses lokal selama pengembangan. Setiap soal hanya dicoba pada mesin ini. Waktu tersebut tidak mewakili hasil pengukuran lintas perangkat.
