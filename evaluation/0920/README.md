# Oratio v0.9.20 · Penalaran dan pendalaman sidang

**Keputusan** — Pertahankan di cabang evaluasi. Keandalan pendalaman membaik untuk jawaban samar, tetapi variasi lintas sesi dan kontribusi langsung Qwen turun terhadap v0.9.19. Hasil ini belum mendukung klaim bahwa model lebih cerdas atau bahwa versi ini bebas regresi.

| Ukuran | [v0.9.19](../0919/trials.json) | [Perbaikan awal](first-pass.json) | [Revisi](trials.json) |
|---|---:|---:|---:|
| Pembuka terkirim | 25 | 25 | 25 |
| Pendalaman siap dan terkirim | 11 | 25 | 25 |
| Timeout pendalaman | 14 | 0 | 0 |
| Pasangan asli Qwen | 7 | 7 | 3 |
| Pembuka berulang setelah kemunculan pertama | 7 | 13 | 11 |
| Pasangan pembuka mirip dari 50 perbandingan | 20 | 31 | 20 |
| Median persiapan pembuka | 18,85 dtk | 11,75 dtk | 9,06 dtk |
| Median keputusan pendalaman, termasuk kegagalan | 5.006,4 ms | 3,1 ms | 3,7 ms |
| p95 keputusan pendalaman | 5.008 ms | 4,6 ms | 5,3 ms |

[Run acuan](https://github.com/Amaburi/oratio-backend/actions/runs/51018139897) · [Run awal](https://github.com/Amaburi/oratio-backend/actions/runs/51021831347) · [Run revisi](https://github.com/Amaburi/oratio-backend/actions/runs/51023044971) · [Regresi](https://github.com/Amaburi/oratio-backend/actions/runs/51023045056)

## Cara kerja

Qwen 2.5 3B dan BM25 tetap dipakai untuk perencanaan. Untuk materi yang dikenali, backend juga menyusun pasangan dari istilah pada slide. Aturan memeriksa pembanding, urutan waktu, dampak variabel lain, kesalahan acuan, atau kontribusi prediktor. Kandidat diuji dengan pemilih pendalaman yang dipakai saat sesi. Pemeriksaan tambahan menolak beberapa premis keliru yang terlihat di evaluasi sebelumnya. Ini pemeriksaan pola terbatas.

Pada jawaban samar, backend mengutamakan kandidat yang tervalidasi. Jika tidak cocok, backend dapat beralih ke topik siap berikutnya atau selesai saat materi habis. Panggilan langsung masih mungkin untuk konflik, jawaban di luar topik, rencana pengujian tertentu, atau topik tersisa tanpa bank. Rotasi sudut uji menggunakan penghitung per kategori di proses backend. Penghitung direset saat proses dimulai ulang dan tidak menyimpan isi jawaban.

## Tinjauan isi revisi

| Materi | Pendalaman | Pembuka unik setelah normalisasi | Catatan |
|---|---:|---:|---|
| speech | 5/5 | 4 | Pertanyaan menguji perbedaan transkripsi penilai. Di putaran 3, pembuka membahas kegagalan tetapi pendalaman bergeser ke keberhasilan tanpa penjelasan. |
| transit | 5/5 | 2 | Pengaruh jam pengamatan dipisahkan dari intervensi. Pertanyaan tentang jam lain muncul empat kali. |
| advert | 5/5 | 3 | Kontribusi genre diuji dengan penghapusan fitur, korelasi, dan informasi tambahan dari durasi. |
| borrower | 5/5 | 2 | Pembanding periode sebelumnya relevan tetapi muncul empat kali. Pertanyaan tentang confidence level masih terlalu umum. |
| churn | 5/5 | 3 | Memeriksa urutan waktu dan kontribusi DWE setelah mempertimbangkan DWG. Tidak mengasumsikan durasi minimal. |

Pada revisi, 22 pembuka berasal dari aturan dan tiga pasangan merupakan keluaran langsung Qwen. Semua pendalaman terpilih dari cadangan tanpa panggilan generasi baru. Pengulangan dihitung antarpercobaan independen per PPT, bukan dalam satu sesi. Tinjauan ini dilakukan oleh asisten tanpa penilaian independen. Satu jawaban uji yang sama tidak membuktikan kemampuan adaptasi pada percakapan nyata.

## Verifikasi

Jalankan dari akar repo dengan dependensi proyek dan python-pptx terpasang.

```sh
python -m unittest discover -s tests
python compare_reasoning.py
python review_real.py evaluation/0920/trials.json
```

Sebanyak 193 tes lolos. [Tes keputusan](../../tests/test_reasoning.py) juga memeriksa variasi jawaban, penyangkalan, batas pendalaman dan perpindahan topik. Contoh pada satu pembuka tentang headway, jawaban yang menyebut rata-rata memicu pertanyaan tentang nilai ekstrem, sedangkan perbandingan sebelum dan sesudah memicu permintaan pembanding untuk tren waktu.

Protokol mengikuti [v0.9.19](../0919/README.md), lima PPT publik yang sama dengan lima putaran per PPT di GitHub Actions. Setiap putaran menguji satu pembuka dan satu jawaban samar. PPT ini juga dipakai untuk merancang aturan sehingga uji ini mengukur regresi pada materi yang sudah dikenal. Tidak ada pengujian mikrofon, SER, sintesis suara, atau latensi di Mac. Waktu runner bisa berbeda dan model bersifat stokastik. Perbandingan mengukur sistem secara keseluruhan. Sebelum promosi ke main, nilai variasi dan konsistensi premis pada materi baru dan jawaban natural.
