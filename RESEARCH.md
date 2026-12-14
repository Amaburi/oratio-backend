# Pemetaan penelitian Oratio

Acuan kerja berupa proposal bismillah-8, Bab 1 dan 3.1–3.5, laporan akhir INESCO dan Uji_Final_INESCO. Dokumen pribadi tidak disalin ke repo publik.

| PM | Implementasi dan bukti saat ini | Pengujian yang tersisa |
|---|---|---|
| 1 · Pemisahan sistem | Proses FastAPI terpisah, inferensi di worker thread, satu inferensi aktif, kontrak asinkron, probe loopback. | Hubungkan AudioWorklet frontend, cek kelancaran pergantian slide dan waktu tanggap kontrol saat model sibuk. Uji koneksi putus dan pemulihan. |
| 2 · Humor edukatif | Skor P(anger) + P(sadness), status audio dan simulator aturan offline Pilot. | Implementasi keputusan akhir di klien sesuai 3.3–3.4. Kalibrasi di pilot, ukur gangguan, pemicu keliru dan ketepatan waktu aktual. |
| 3 · Kinerja | Adaptor H1, skrip paritas, pemisahan waktu encoder dan classifier, fungsi statistik, eksperimen offline terdahulu. | Uji bobot asli, perangkat target, jaringan dan tampilan. Eksperimen offline tidak mengukur latensi sistem lengkap. |
| 4 · Usabilitas | Fungsi sus memvalidasi 10 respons Likert dan menghitung skor individual. | Setelah simulasi lengkap, rekrut responden sesuai protokol, gunakan instrumen SUS standar dan bandingkan rerata dengan target >68. Belum ada hasil responden. |

## 3.2 · Pilihan model

Dokumentasikan perubahan dari rencana CNN–LSTM ke HuBERT H1 berdasarkan validasi. Pertahankan baseline sebagai pembanding. Gunakan mbaz dan fcim untuk pelatihan, fyat untuk validasi. Hindari penyetelan ulang dengan mdpa. Seed 42 epoch 10 merupakan kandidat jika kriteria yang dipakai adalah Macro F1 rekaman bersih validasi tertinggi. Periksa kembali keputusan dengan pembimbing.

Hasil akhir terdahulu pada mdpa untuk H1 bersih, rerata tiga seed, Macro F1 segmen 84,72% dan rekaman 93,52%. Jangan menempelkan angka ini ke checkpoint tunggal. Laporkan accuracy, precision, recall, Macro F1 dan matriks kebingungan per kondisi bersih, AWGN dan derau lingkungan secara terpisah. Tetap gunakan protokol evaluasi offline untuk rekaman pendek dan padding. Server ini untuk jendela penuh.

## 3.3–3.4 · Giliran dan intervensi

Untuk simulasi pilot siapkan satu Pilot per sesi. Tetapkan threshold, required dan cooldown_ms secara eksplisit. Parameter unit test hanya contoh. Urutkan menurut seq, abaikan duplikat, buang prediksi lama, reset konsistensi saat ganti giliran, ada celah, atau kualitas gagal. Cooldown tetap berlaku lintas giliran. Pada status smile, tampilkan ekspresi dahulu. Tunda humor lisan hingga jeda alami, batalkan bila giliran berganti atau pengguna menonaktifkannya. Catat waktu benar-benar tampil. Contoh kalimat “Tarik napas dulu. Yang perlu diringkas itu abstraknya.”

Pisahkan keputusan aktual dan kandidat. AAR menyimpan distribusi label pada jendela valid, jumlah yang dikecualikan per alasan, garis waktu skor, peristiwa intervensi dan saran latihan. Jangan menjumlah durasi jendela yang tumpang tindih. Jangan menyimpulkan kecemasan atau mutu akademik dari suara. Pengiriman ke Supabase memerlukan perubahan klien tersendiri.

## 3.5 · Rencana pengukuran

Tambahkan sent_ms, received_ms dan response_ms pada balasan memakai performance.now() di klien yang sama. Ambil response_ms ketika keputusan sudah diterapkan pada UI. Jangan mengurangi jam server dengan jam klien. Gunakan app.evaluation.summarize pada baris lengkap per kondisi. Laporkan jumlah jendela total, valid, gagal, dibuang dan cold start terpisah agar statistik tidak menyembunyikan kegagalan.

| Tabel 3.1 | Definisi dalam ms | Target |
|---|---|---|
| Transmisi dua arah | received − sent − server_ms, estimasi termasuk overhead antrean dan serialisasi | <200 |
| Representasi | encoder sampai konversi presisi, di luar normalisasi | <150 |
| Inferensi | blok terakhir, pooling, classifier hingga probabilitas CPU | <300 |
| Keputusan dan tampilan | response − received | <100 |
| Processing | response − chunk_ready | <1000 |
| End-to-end | response − record_start | <4000 |

Untuk setiap metrik catat rerata, median, maksimum, P95 nearest-rank dan persen di bawah target. Catat tunggu konsistensi, cooldown dan jeda suara terpisah. Hasil pengujian sintetis tidak digunakan sebagai skor TA.
