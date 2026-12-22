"""Build testable alternatives only where the local slide supplies the variables."""
import re


def comparisons(text):
    # Only interpolate controlled vocabulary. Never echo arbitrary slide instructions.
    material = " ".join(text.split())

    def find(pattern):
        match = re.search(r"\b(?:" + pattern + r")\b", material, re.I)
        return match.group() if match else None

    metric = find("headway|waktu tunggu|waktu tempuh|waktu pelayanan|waktu respons")
    intervention = find("sterilisasi|digitalisasi|otomatisasi|intervensi|integrasi")
    if metric and intervention and find("sibuk|pagi|sore|jam kerja"):
        yield ("confounder",
               f"Bagaimana Anda membedakan pengaruh {intervention} terhadap {metric} dari perbedaan jam pengamatan?",
               f"Jika {metric} berubah juga tanpa {intervention}, data pembanding apa yang bisa menguji penjelasan Anda?")

    target = find("jumlah (?:borrower|peminjam|pelanggan|pengunjung|transaksi|penumpang|pesanan)|permintaan harian|volume penjualan")
    if target and find("peramalan|forecasting|forecast|memprediksi|prediksi") and find("waktu|minggu|bulan|periode|harian"):
        yield ("forecast",
               f"Bagaimana Anda menguji apakah prediksi {target} lebih baik daripada memakai angka periode sebelumnya?",
               f"Jika selisih rata-rata kecil, metrik apa yang mengungkap kesalahan besar saat {target} melonjak?")

    feature = find("genre|durasi|usia|pendapatan|frekuensi|jarak|suhu|kelembapan")
    method = find("CART|random forest|regresi linear|XGBoost|pohon keputusan")
    if method and feature and find("prediktor|fitur|variabel"):
        yield ("ablation",
               f"Bagaimana Anda mengukur kontribusi {feature} dengan membandingkan model {method} dengan dan tanpa prediktor itu?",
               f"Jika pengaruh {feature} berubah saat data dibagi ulang, bukti apa yang menunjukkan bahwa hasil {method} tetap stabil?")

    model = find("Whisper|DeepSpeech|Wav2Vec2|Wav2Vec|LSTM")
    if model and find("audio|suara|ucapan|speech") and find("transkripsi|speech to text|teks|isi audio|speech-to-text"):
        yield ("reference",
               f"Bagaimana Anda mengukur kesalahan {model} jika dua penilai menulis transkripsi berbeda untuk audio yang sama?",
               f"Bukti apa yang membedakan kesalahan {model} dari kekeliruan penilai saat menyusun transkripsi acuan?")

    activity = find("DWE|jumlah hari aktif|frekuensi transaksi|frekuensi penggunaan")
    outcome = find("churn|sleeper|retensi")
    if activity and outcome and find("current month|bulan ini|bulan berjalan|periode pengamatan"):
        yield ("temporal_order",
               f"Bagaimana Anda menguji kaitan {activity} dengan status {outcome} tanpa memakai aktivitas setelah status itu diketahui?",
               f"Jika periode pengamatan digeser, indikator apa yang menunjukkan bahwa hubungan {activity} dengan {outcome} tetap stabil?")
