# Oratio v0.9.19 · Tinjauan isi per percobaan

Penilaian kualitatif oleh asisten atas teks yang muncul pada [25 percobaan](trials.json). Belum ada penilai manusia independen. Nomor putaran merujuk ke `iteration`. Satu baris dapat mewakili beberapa putaran bila masalahnya sama.

Relevansi **kuat** berarti terkait langsung dengan metode atau temuan yang dibahas. **Sebagian** berarti ada kaitan, tetapi konteksnya kabur, terlalu luas, atau mencampur konsep. **Lemah** berarti menambahkan premis yang tidak jelas asalnya. Skor kedalaman berlaku untuk pembuka. Skor 0 mencakup pertanyaan keliru atau tanpa sasaran jelas, 1 meminta penjelasan umum, 2 menguji batas, bukti atau alternatif tertentu, dan 3 menuntut sintesis beberapa bukti. Tanda — berarti tidak ada pendalaman yang berhasil sebelum tenggat. Risiko premis diperiksa terpisah. Pertanyaan hipotetis yang jelas ditandai tidak otomatis dianggap halusinasi.

| PPT | Putaran | Relevansi | Skor | Catatan pembuka dan pendalaman |
|---|---|---|---:|---|
| speech | 1 | Sebagian | 1 | Performa model dibandingkan dengan isi audio. Yang dapat dibandingkan langsung adalah hasil transkripsi dengan referensi. — |
| speech | 2 | Sebagian | 0 | Ketidaksesuaian arsitektur dan isi audio tidak punya definisi operasional. — |
| speech | 3 | Kuat | 1 | Menanyakan dampak ketidakakuratan tanpa membedakan jenis kesalahan. — |
| speech | 4 | Kuat | 2 | Menguji kondisi audio kurang jelas. Kata “tidak terstruktur” masih kabur. — |
| speech | 5 | Sebagian | 1 | Kegagalan metode terlalu umum. — |
| transit | 1, 4, 5 | Kuat | 1 | Dampak intervensi pada jarak waktu antarbus bisa dijawab dari ringkasan. Belum meminta pemisahan efek jam sibuk dan intervensi. — |
| transit | 2 | Lemah | 0 | Beban kerja setara perlu ditelusuri. Ada istilah serupa di instruksi internal. — |
| transit | 3 | Kuat | 1 | Pembuka mengulang putaran 1. Pendalaman meminta bukti tetapi mengarahkan jawaban ke satu kesimpulan. |
| advert | 1–4 | Sebagian | 2 | Pertanyaan meminta pengujian untuk kasus langka. Kondisinya hipotetis, tetapi pasangan yang sama diulang empat kali dan tidak merujuk prediktor spesifik. Pendalaman menguji pergeseran distribusi. |
| advert | 5 | Sebagian | 1 | Membedakan tujuan dan fungsi terlalu abstrak untuk evaluasi CART. Pendalaman meminta pembanding tanpa menyebut metrik. |
| borrower | 1, 2, 4 | Kuat | 1 | Dampak kegagalan prediksi di rentang waktu tertentu diulang. — |
| borrower | 3 | Kuat | 1 | Menanyakan dampak prediksi salah. Pendalaman meminta bukti kesalahan tanpa mengusulkan data aktual pembanding. |
| borrower | 5 | Kuat | 1 | Sama dengan putaran 1. Pendalaman menggeser kemungkinan kegagalan menjadi ketidakmampuan model. |
| churn | 1 | Sebagian | 1 | Menanyakan kenaikan aktivitas tanpa menetapkan kelompok pembanding. — |
| churn | 2 | Sebagian | 0 | Makna durasi dan periode perlu diverifikasi. Pendalaman menyiratkan pengaruh kausal. |
| churn | 3 | Sebagian | 1 | Arah hubungan antara aktivitas dan status pelanggan kabur. Pendalaman menyebut jenis aktivitas yang dapat diamati. |
| churn | 4 | Sebagian | 1 | Hubungan aktivitas dan churn tidak dirumuskan tegas. Pendalaman meminta bukti untuk kesimpulan negatif. |
| churn | 5 | Sebagian | 0 | Besaran “durasi minimal” dan perbandingan dengan peluang tidak jelas. — |

**Kesimpulan isi.** Tidak ada pembuka yang jelas membutuhkan sintesis beberapa bukti. Prioritaskan satu pembanding terukur dan satu cara memeriksanya. Catatan di atas menilai keluaran untuk jawaban samar yang tetap. Kemampuan menyesuaikan pendalaman terhadap jawaban mahasiswa yang berbeda belum diuji di rangkaian ini.

## Pemeriksaan sumber

[Audit teks seluruh slide](https://github.com/Amaburi/oratio-backend/actions/runs/51020071205) menemukan nol kemunculan “beban kerja” di transit, sedangkan [instruksi internal](../../app/academic.py#L108) memuat “beban kerja setara”. Ini indikasi pengaruh instruksi. Di churn, DWE dan DWG masing-masing muncul sekali, tetapi “durasi minimal” tidak muncul. Jumlah hari dengan aktivitas tidak otomatis setara dengan durasi minimal. Pencarian frasa tidak mencakup isi gambar atau semua parafrasa sehingga hasil ini belum membuktikan halusinasi. Pada advert, “kasus yang jarang” juga tidak ditemukan, tetapi sah sebagai skenario hipotetis jika tidak dinyatakan sebagai fakta.

Distribusi skor pembuka dari 25 percobaan adalah 4 pada skor 0, 16 pada skor 1, 5 pada skor 2, dan 0 pada skor 3. Empat skor 2 berasal dari pengulangan yang sama pada advert.
