# Oratio v0.9.19 · Evaluasi dialog lokal

**Keputusan** — Tutup evaluasi ini. Pertahankan Qwen 2.5 3B dan RAG untuk persiapan. Pembuatan pendalaman langsung belum layak diandalkan saat sidang. Kode aplikasi tetap pada [v0.9.18](https://github.com/Amaburi/oratio-backend/commit/392305db987ab3afa0201afd2a60319f13dd507c).

[Data 25 putaran](trials.json) · [Tinjauan akademis](review.md) · [Eksekusi inferensi](https://github.com/Amaburi/oratio-backend/actions/runs/51018139897)

| Materi | Pembuka | Pendalaman siap dan terkirim | Timeout | Pasangan langsung dari model | Pembuka identik setelah kemunculan pertama |
|---|---:|---:|---:|---:|---:|
| speech | 5 | 0 | 5 | 0 | 0 |
| transit | 5 | 1 | 4 | 1 | 1 |
| advert | 5 | 5 | 0 | 1 | 3 |
| borrower | 5 | 2 | 3 | 2 | 3 |
| churn | 5 | 3 | 2 | 3 | 0 |
| **Total** | **25** | **11** | **14** | **7** | **7** |

## Hasil

- 21 pembuka berasal langsung dari model dan 4 dari aturan. Sebanyak 7 pasangan utuh berasal langsung dari model dan 4 pasangan tambahan memakai bantuan aturan.
- Persiapan pembuka memakan median 18,85 detik, p95 31,46 detik dan maksimum 35,10 detik. Tiga pembuka masih bisa digunakan saat aliran keluaran mencapai tenggat.
- Semua 11 pendalaman yang terkirim (44%) memakai kandidat tervalidasi tanpa inferensi tambahan. Median waktu pemilihan 3,3 ms, rentang 2,5–5,8 ms. Semua 14 putaran yang memerlukan inferensi langsung melewati batas 5 detik. Median seluruh giliran pendalaman termasuk kegagalan 5.006,4 ms dan p95 5.008 ms.
- BM25 menemukan materi di 25 putaran. Kecocokan substansi tetap perlu dinilai. Dalam materi yang sama, 20 dari 50 perbandingan pembuka dan 6 dari 14 perbandingan pendalaman mencapai ambang kemiripan kata kunci 72%, termasuk yang identik. Ada 3 pengulangan persis pendalaman setelah normalisasi. Perbandingan ini lintas putaran terpisah.
- Dalam tinjauan asisten, hanya 5 dari 25 pembuka menguji batas, bukti, atau alternatif spesifik. Empat di antaranya mengulang pertanyaan yang sama. Belum ada yang jelas menuntut sintesis beberapa bukti.

## Metode dan batas

Lima dari sepuluh PPTX publik memenuhi penyaringan teks. Sumber [speech](https://github.com/FaishalBayuPratama/Project_UAS_PSD_KELOMPOK17) dan [empat proyek data](https://github.com/datascienceid/data-science-indonesia-bootcamp-2016). Sebagian teks bercampur bahasa Inggris. Setiap materi diuji lima putaran terpisah dengan satu pembuka dan jawaban tetap “Menurut saya sudah pasti begitu.” Batas persiapan 45 detik dan pendalaman 5 detik. Lihat [skrip](../../benchmark_real.py) dan [konfigurasi](../../.github/workflows/real-decks.yml).

Ollama berjalan di dua runner GitHub Actions dengan Qwen 2.5 3B (awalan digest 357c53fb659c). Angka waktu hanya berlaku untuk lingkungan tersebut. Pengujian tidak memakai PPT pribadi, Mac pengguna, mikrofon, SER, TTS, atau antarmuka. Hasil belum mengukur respons terhadap variasi jawaban atau latensi suara ujung ke ujung.

Untuk menghitung ulang statistik dari akar repo tanpa menjalankan model, gunakan `python review_real.py evaluation/0919/trials.json`.

## Tindakan yang disarankan

Saat presentasi, siapkan pasangan pertanyaan dan pendalaman yang lolos validasi. Pilih pendalaman hanya jika relevan dengan jawaban. Bila tidak ada yang cocok, pindah topik atau tutup sidang dengan wajar tanpa menunggu Qwen. Uji jalur ini dengan jawaban samar dan spesifik sebelum melanjutkan evaluasi SER. Ini rekomendasi yang belum diterapkan pada aplikasi.
