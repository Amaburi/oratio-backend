"""Build testable alternatives only where the local slide supplies the variables."""
import re
from itertools import count

# Rotate equally eligible tests across practice sessions on this worker.
# Store no deck identifiers, user data or questions. Restarts reset rotation.
_ROTATION = {k: count() for k in ("confounder","forecast","ablation","reference","temporal_order")}


def variants(text, offsets):
    candidates = list(comparisons(text))
    if candidates:
        kind = candidates[0][0]
        if kind not in offsets:
            offsets[kind] = next(_ROTATION[kind])
        index = offsets[kind] % len(candidates)
        yield from candidates[index:] + candidates[:index]


def comparisons(text):
    # Only interpolate controlled vocabulary. Never echo arbitrary slide instructions.
    material = " ".join(text.split())

    def find(pattern):
        match = re.search(r"\b(?:" + pattern + r")\b", material, re.I)
        return match.group() if match else None

    metric = find("headway|waktu tunggu|waktu tempuh|waktu pelayanan|waktu respons")
    intervention = find("sterilisasi|digitalisasi|otomatisasi|intervensi|integrasi")
    if metric and intervention and find("sibuk|pagi|sore|jam kerja"):
        intervention = intervention.lower()
        yield ("confounder",
               f"Bagaimana Anda membedakan pengaruh {intervention} terhadap {metric} dari perbedaan jam pengamatan?",
               f"Jika {metric} berubah juga tanpa {intervention}, data pembanding apa yang bisa menguji penjelasan Anda?")

        yield ("confounder",
               f"Jika {metric} membaik pada jam tertentu saja, bagaimana Anda menguji batas manfaat {intervention} pada jam lain?",
               f"Data pembanding apa yang Anda butuhkan agar perbedaan {metric} antarjam tidak bias akibat jumlah pengamatan?")

        if find("pagi") and find("sore"):
            yield ("confounder",
                   f"Jika {metric} turun pada pagi hari tetapi naik pada sore hari, bagaimana Anda menilai dampak keseluruhan {intervention}?",
                   f"Bagaimana Anda menguji risiko bias bila jumlah pengamatan {metric} pada pagi dan sore hari berbeda?")

    target = find("jumlah (?:borrower|peminjam|pelanggan|pengunjung|transaksi|penumpang|pesanan)|permintaan harian|volume penjualan")
    if target and find("peramalan|forecasting|forecast|memprediksi|prediksi") and find("waktu|minggu|bulan|periode|harian"):
        yield ("forecast",
               f"Bagaimana Anda menguji apakah prediksi {target} lebih baik daripada memakai angka periode sebelumnya?",
               f"Jika selisih rata-rata kecil, metrik apa yang mengungkap kesalahan besar saat {target} melonjak?")

        yield ("forecast",
               f"Bagaimana Anda mencegah informasi masa depan ikut menentukan prediksi {target} saat membagi data uji?",
               f"Bukti apa yang menunjukkan bahwa setiap masukan prediksi {target} sudah tersedia sebelum periode yang diprediksi?")

    feature = find("genre|durasi|usia|pendapatan|frekuensi|jarak|suhu|kelembapan")
    method = find("CART|random forest|regresi linear|XGBoost|pohon keputusan")
    if method and feature and find("prediktor|fitur|variabel"):
        yield ("ablation",
               f"Bagaimana Anda mengukur kontribusi {feature} dengan membandingkan model {method} dengan dan tanpa prediktor itu?",
               f"Jika pengaruh {feature} berubah saat data dibagi ulang, bukti apa yang diperlukan untuk menilai kestabilan {method}?")

        yield ("ablation",
               f"Bagaimana Anda membedakan pengaruh {feature} terhadap prediksi {method} dari pengaruh fitur lain jika keduanya berkorelasi?",
               f"Bukti apa yang Anda butuhkan sebelum menyimpulkan bahwa {feature} lebih penting daripada fitur lain dalam {method}?")

        features = list(dict.fromkeys(re.findall(r"\b(?:genre|durasi|usia|pendapatan|frekuensi|jarak|suhu|kelembapan)\b",material.lower())))
        if len(features)>1:
            other = features[1]
            yield ("ablation",
                   f"Jika {feature} dan {other} dipakai bersama, bagaimana Anda menguji apakah keduanya memberi informasi berbeda bagi {method}?",
                   f"Data pembanding apa yang bisa mengungkap apakah {method} hanya memanfaatkan salah satu dari {feature} dan {other}?")

    model = find("Whisper|DeepSpeech|Wav2Vec2|Wav2Vec|LSTM")
    if model and find("audio|suara|ucapan|speech") and find("transkripsi|speech to text|teks|isi audio|speech-to-text"):
        yield ("reference",
               f"Bagaimana Anda mengukur kesalahan {model} jika dua penilai menulis transkripsi berbeda untuk audio yang sama?",
               f"Bukti apa yang membedakan kesalahan {model} dari kekeliruan penilai saat menyusun transkripsi acuan?")

        yield ("reference",
               f"Jika {model} melewatkan satu kata penting, bagaimana Anda menguji perubahan makna meski transkripsinya hampir sama?",
               f"Indikator apa yang membedakan kesalahan {model} pada kata kunci dari kesalahan pada kata pelengkap?")

    activity = find("DWE|jumlah hari aktif|frekuensi transaksi|frekuensi penggunaan")
    outcome = find("churn|sleeper|retensi")
    if activity and outcome and find("current month|bulan ini|bulan berjalan|periode pengamatan"):
        yield ("temporal_order",
               f"Bagaimana Anda menguji kaitan {activity} dengan status {outcome} tanpa memakai aktivitas setelah status itu diketahui?",
               f"Jika periode pengamatan digeser, indikator apa yang Anda pakai untuk menilai kestabilan hubungan {activity} dengan {outcome}?")

        yield ("temporal_order",
               f"Jika {activity} rendah, bagaimana Anda membedakan risiko {outcome} dari penurunan aktivitas sementara?",
               f"Data pembanding apa yang menunjukkan apakah pola {activity} pada kelompok {outcome} juga muncul pada kelompok lain?")

        if find("DWG") and activity.lower()=="dwe":
            yield ("temporal_order",
                   f"Bagaimana Anda menguji apakah DWE masih memberi informasi tentang {outcome} setelah memperhitungkan DWG?",
                   f"Jika DWE dan DWG bergerak bersamaan, data pembanding apa yang diperlukan untuk menilai kontribusi masing-masing?")


def answer_checks(text, question, answer):
    """Ask about the student's method only if it attaches to this exact topic."""
    subject = (r"headway|waktu tunggu|latensi|waktu respons|prediksi|transkripsi|"
               r"akurasi|recall|presisi|churn|DWE|CART|pengenalan emosi|penutur|survei|"
               r"persetujuan|nomor dokumen|pengujian|kontrol akses")
    for hit in re.finditer(r"\b(?:" + subject + r")\b",answer,re.I):
        key = hit.group()
        pattern = r"\b" + re.escape(key) + r"\b"
        if not all(re.search(pattern,part,re.I) for part in (text,question)):
            continue
        # A method mentioned only to reject it is not a commitment.
        clause = re.split(r"[.;!?]",answer[:hit.start()])[-1] + re.split(r"[.;!?]",answer[hit.start():])[0]
        if re.search(r"\b(?:tidak|belum|bukan|tanpa|jika|seandainya)\b",clause,re.I):
            continue
        for cue, gap, kind, probe in (
            (r"rata[- ]rata|rerata", r"sebaran|pencilan|persentil|ekstrem", "dispersion",
             f"Jika rata-rata {key} tetap sama, indikator apa yang dapat mengungkap perubahan pada kasus ekstrem?"),
            (r"sebelum dan sesudah|sebelum dan setelah",r"kontrol|pembanding|tren", "control",
             f"Untuk {key}, data pembanding apa yang bisa memisahkan pengaruh intervensi dari tren waktu?"),
            (r"secara acak|random split",r"kebocoran|tumpang tindih|unit yang sama", "leakage",
             f"Dalam evaluasi {key}, bukti apa yang Anda periksa untuk mendeteksi kebocoran antara data latih dan data uji?"),
        ):
            if kind == "control" and not re.search(
                    r"\b(?:sterilisasi|intervensi|otomatisasi|digitalisasi|integrasi|penerapan|perlakuan)\b",text,re.I):
                continue
            if kind == "leakage" and not (re.search(r"\b(?:latih|pelatihan|training)\b",text,re.I) and re.search(r"\b(?:uji|test)\b",text,re.I)):
                continue
            if re.search(r"\b(?:"+cue+r")\b",clause,re.I) and not re.search(gap,answer,re.I):
                yield kind,probe
