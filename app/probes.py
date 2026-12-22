"""Small, auditable evidence-based probes. Never infer a result from a topic."""
import re

# Both the opening and the source must mention the same object.
# The second cue is verified in the source. Scenarios stay hypothetical.
RULES = (
    (r"pengujian fungsional|penolakan akses",r"aturan bisnis|penolakan akses",
     "Bukti apa dari {key} yang menunjukkan permintaan tanpa izin tidak mengubah data?",
     "Skenario batas apa yang belum terwakili dalam {key}?"),
    (r"pengenalan emosi|emosi suara",r"rekaman|penutur",
     "Eksperimen apa yang dapat membedakan pengaruh identitas penutur dari intonasi dalam {key}?",
     "Bagaimana Anda mengukur risiko bias {key} pada penutur baru?"),
    (r"survei|kuesioner",r"responden|sampel|partisipan",
     "Apa risiko bias jika responden yang tidak menyelesaikan {key} memiliki karakteristik berbeda?",
     "Data pembanding apa yang dapat menunjukkan apakah peserta {key} mewakili populasi sasaran?"),
    (r"biaya|anggaran",r"estimasi|proyeksi|perkiraan",
     "Asumsi apa yang paling berpengaruh terhadap estimasi {key} jika permintaan berubah?",
     "Indikator apa yang menunjukkan bahwa perkiraan {key} perlu diperbarui?"),
    (r"change request|cr",r"tahap berikutnya|ditolak",
     "Bukti apa yang menunjukkan bahwa tahap berikutnya dalam alur {key} tetap terkunci selama keputusan tertunda?",
     "Jika satu tahap {key} ditolak, catatan apa yang perlu diperiksa sebelum pengajuan ulang?"),
    (r"rest api|mysql",r"mysql|database|basis data|transaksi",
     "Jika koneksi terputus saat penyimpanan, bukti apa dari {key} yang memastikan perubahan tidak tercatat dua kali?",
     "Indikator apa yang membedakan kegagalan koneksi dari kegagalan penyimpanan pada {key}?"),
    (r"jendela audio|tumpang tindih",r"detik|persen",
     "Pembanding apa yang Anda gunakan untuk mengisolasi dampak {key} terhadap hasil pengenalan?",
     "Bagaimana Anda mengukur risiko kehilangan informasi akibat perubahan {key}?"),
    (r"musim hujan|musim kemarau",r"uji|sensor",
     "Bagaimana Anda membedakan dampak perubahan musim dari pengaruh lokasi pengamatan pada data uji {key}?",
     "Data pembanding apa yang diperlukan untuk menilai hasil di luar {key}?"),
    (r"kasus uji",r"lulus|pengujian",
     "Atas dasar risiko apa Anda memilih kasus uji tambahan untuk bagian yang belum terwakili?",
     "Indikator apa yang menunjukkan bahwa kasus uji tambahan benar-benar menemukan kesalahan baru?"),

    (r"penomoran|nomor", r"transaksi\w*|bersamaan|mysql|pengajuan|nomor unik",
     "Jika permintaan yang gagal dikirim ulang, bukti apa yang menunjukkan bahwa {key} tidak menghasilkan duplikasi?",
     "Catatan apa yang perlu diperiksa untuk mendeteksi duplikasi {key} setelah koneksi terputus?"),
    (r"persetujuan|approval",r"ditolak|peran|tahap|akses",
     "Bukti apa yang menunjukkan bahwa perubahan data setelah {key} tidak meloloskan versi yang belum diperiksa?",
     "Jika dua orang mengambil keputusan berbeda, catatan apa yang menentukan status {key} terakhir?"),
    (r"akses|otorisasi",r"peran|server|izin",
     "Bukti apa yang menunjukkan bahwa pembatasan {key} tetap berlaku jika permintaan dikirim langsung ke server?",
     "Apa risiko jika hak {key} berubah saat sesi masih aktif?"),
    (r"frontend|shared",r"kasus uji|coverage|pengujian",
     "Indikator apa yang Anda gunakan untuk memilih bagian {key} yang paling mendesak diuji ulang?",
     "Bukti apa yang dibutuhkan sebelum hasil pengujian {key} dapat digeneralisasi ke komponen lain?"),
    (r"macro f1|akurasi|recall|presisi",r"kelas|emosi|evaluasi|pengujian|banjir",
     "Jika {key} meningkat, bukti apa yang menunjukkan bahwa peningkatan itu juga berlaku untuk kasus yang jarang muncul?",
     "Bagaimana Anda menguji batas keandalan {key} saat distribusi data berubah?"),
    (r"penutur|pembicara",r"latih|uji|rekaman",
     "Bukti apa yang memastikan rekaman dari satu {key} tidak tersebar di data latih dan data uji?",
     "Bagaimana Anda mengukur dampak variasi antar{key} terhadap hasil evaluasi?"),
    (r"sensor|curah hujan",r"hujan|banjir",
     "Bagaimana Anda mengukur risiko bias jika data {key} yang hilang justru terjadi saat hujan ekstrem?",
     "Data pembanding apa yang Anda gunakan untuk menguji ketepatan estimasi {key} saat pengamatan terputus?"),
    (r"latensi",r"perangkat|waktu|pengukuran|diukur",
     "Indikator apa yang memperlihatkan lonjakan {key} yang tersembunyi dalam nilai rata-rata?",
     "Bagaimana Anda memisahkan dampak beban perangkat dari waktu pemrosesan saat mengukur {key}?"),
    (r"pdf",r"template|templat|ekspor|impor|browser",
     "Bukti apa yang menunjukkan bahwa isi {key} sama dengan data sumber saat teks melebihi satu halaman?",
     "Bagaimana Anda membedakan kegagalan ekspor {key} dari kesalahan pada data masukan?"),
)


def options(source, opening):
    if "per segmen" in opening.lower() and "per rekaman" in opening.lower() and "pengenalan emosi" in source.lower():
        yield "Bagaimana Anda menguji risiko bias pada pengenalan emosi jika rekaman panjang menyumbang lebih banyak segmen?"
    if re.search(r"macro f1",opening,re.I) and "penutur baru" in opening.lower() and "macro f1" in source.lower():
        yield "Bukti apa yang membedakan perubahan Macro F1 akibat komposisi kelas dari pengaruh pergantian penutur?"
    for objects,cue,*prompts in RULES:
        if not re.search(cue,source,re.I):
            continue
        for hit in re.finditer(r"\b(?:"+objects+r")\b",opening,re.I):
            key=hit.group()
            if key.lower()=="nomor":
                yield "Bukti apa yang menunjukkan bahwa nomor tetap unik jika permintaan yang gagal dikirim ulang?"
                continue
            if key.lower()=="cr":
                key="CR"
            if key.lower()=="penomoran" and re.search(r"\bnomor unik",source,re.I):
                yield "Bukti apa dari pengujian yang menunjukkan bahwa nomor tetap unik saat permintaan yang gagal dikirim ulang?"
            if not re.search(r"\b"+re.escape(key)+r"\b",source,re.I):
                continue
            for template in prompts:
                yield template.format(key=key)
            break


def malformed(q):
    return bool(re.search(
        r"\b(?:bukti|indikator|risiko|dampak|data|ukuran|cara) apa\b.{1,140}\bapa\??$|"
        r"^bukti apa (?!yang\b|saja\b|untuk\b|dari\b|bila\b|jika\b|agar\b|paling\b).{1,90}\bakan\b|"
        r"\btidak dapat dibuktikan tidak\b|\bapa dampak dari dampak\b|"
        r"\b(?:bagaimana|mengapa)\b.{1,130}\bdan (?:bagaimana|mengapa)\b",q))


def repeated_core(old,new):
    def core(q):
        q = re.split(r"[.!]\s+",q.lower())[-1]
        return set(re.findall(r"\w{3,}",q))-set(
            "apa yang jika bila ketika apakah bagaimana cara anda tersebut ini itu dari dalam untuk "
            "menunjukkan memastikan membuktikan bukti indikator dapat akan adalah dengan pada "
            "menguji risiko dampak secara terjadi agar".split())
    a,b=core(old),core(new)
    return len(a)>=2 and len(b)>=2 and len(a&b)>=.8*max(len(a),len(b))


def disputes_premise(answer):
    return bool(re.search(
        r"\b(?:bukan (?:begitu|itu|demikian|yang saya maksud)|"
        r"(?:pertanyaan|premis|asumsi|anggapan)(?:nya| anda| bapak| itu| tersebut)? "
        r"(?:keliru|salah|tidak (?:tepat|benar|sesuai))|"
        r"(?:saya|kami) (?:tidak pernah|tidak) (?:menyatakan|mengatakan|mengklaim)|"
        r"(?:izin|izinkan saya) (?:mengoreksi|meluruskan)|maksud saya bukan)\b",answer,re.I))


# Only compare measurements with an explicit metric and unit. A delta is not a level.
METRIC = re.compile(
    r"\b(macro[ -]?f1|akurasi|presisi|recall|latensi|waktu respons|statement coverage|"
    r"branch coverage|cakupan kode|durasi|tingkat kesalahan)\b",re.I)
MEASURE = re.compile(
    METRIC.pattern +
    r"(?:\s+(?:sebesar|adalah|mencapai|sebenarnya|sekitar|tercatat|hanya|kami))*"
    r"\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*(%|persen\b|ms\b|milidetik\b|detik\b|hz\b)", re.I)


# A plan is not evidence that an experiment was performed.
PROSPECTIVE = re.compile(
    r"\b(?:akan (?:kami |saya |kita )?(?:diuji|uji|ukur|diukur|menguji|mengukur|"
    r"menggunakan|membandingkan|melakukan|mencatat|menilai)|berencana|direncanakan|"
    r"rencananya|merencanakan|ditargetkan|menargetkan|"
    r"target(?:nya)?|sasaran|diharapkan|belum (?:kami |saya |pernah )?(?:uji|diuji|"
    r"menguji|mengukur|diukur|melakukan pengujian|ada hasil|ada data))\b", re.I)
OBSERVED = re.compile(
    r"\b(?:tercatat|terukur|ditemukan|menunjukkan|hasilnya|(?:sudah|telah) (?:kami |saya )?"
    r"(?:diuji|menguji|uji|diukur|mengukur|ukur)|kami (?:mengukur|menguji|mencatat))\b", re.I)


def plan_only(answer):
    """Keep an independent observation even when another experiment is planned."""
    planned = False
    for clause in re.split(r"[;!?\n]|\.(?!\d)|\b(?:tetapi|namun|sedangkan|sementara)\b", answer, flags=re.I):
        marker = PROSPECTIVE.search(clause)
        if marker:
            planned = True
            clause = clause[:marker.start()]
        if OBSERVED.search(clause) or MEASURE.search(clause):
            return False
    return planned


def measurements(text):
    from decimal import Decimal
    result = {}
    text = text.lower()
    for match in MEASURE.finditer(text):
        prefix = re.split(r"[!?;\n]|\.(?!\d)|\b(?:tetapi|namun|sedangkan|sementara)\b",
                          text[max(0,match.start()-160):match.start()])[-1]
        if PROSPECTIVE.search(prefix) or re.search(r"\b(?:jika|bila|misalnya|contohnya|ambang|batas|seandainya|andaikan)\b", prefix):
            continue
        name,value,unit = match.groups()
        name = re.sub(r"macro[ -]?f1","macro f1",name)
        number = Decimal(value.replace(",","."))
        if unit=="detik":
            number *= 1000
        unit = {"detik":"ms","milidetik":"ms","persen":"%"}.get(unit,unit)
        result.setdefault((name,unit),set()).add(number)
    return result


def different_measurement(answer,material):
    actual=measurements(answer)
    if not actual:
        return None
    expected=measurements(material)
    for k,values in actual.items():
        if len(values)==1 and len(expected.get(k,()))==1 and values.isdisjoint(expected[k]):
            return k[0]


def shared_phrases(question,material):
    """Use only reviewed noun phrases found verbatim in both texts."""
    pattern = (r"\b(?:waktu respons|pemisahan penutur|hak akses|kontrol akses|nomor dokumen|"
               r"pengujian otomatis|data uji|data latih|pengumpulan data|ukuran sampel|"
               r"penutur|pembicara|curah hujan|latensi|akurasi|presisi|penomoran|persetujuan|kuesioner|"
               r"survei|biaya|anggaran|sensor|metode interpolasi|kelembapan tanah|"
               r"macro f1|recall|pdf|huBERT|excel|mysql)\b")
    return [m.group() for m in re.finditer(pattern,material,re.I)
            if re.search(r"\b"+re.escape(m.group())+r"\b",question,re.I)]


def metric_answer(question, answer):
    """For a single metric, exclude independent clauses about another metric.

    Leave comparisons, inseparable claims and explicit corrections intact.
    A following unit-only result belongs to the last explicitly named metric.
    """
    def names(text):
        return {m.group().lower().replace("-", " ") for m in METRIC.finditer(text)}

    target = names(question)
    if (len(target) != 1 or not target < names(answer) or disputes_premise(answer)
            or re.search(r"\b(?:dibandingkan dengan|berbanding|trade.off|sebaliknya|berkorelasi)\b",answer,re.I)):
        return answer
    clauses = re.split(r"[;!?\n]|[.,](?!\d)|\b(?:tetapi|tapi|namun|sedangkan|sementara)\b",answer,flags=re.I)
    keep = []
    active = set()
    matched = False
    for clause in clauses:
        found = names(clause)
        if len(found)>1:
            return answer
        if found:
            active = found
            matched |= found == target
        if active == target and clause.strip():
            keep.append(clause.strip())
    selected = ". ".join(keep)
    return selected if matched and len(selected) <= 600 else answer


def declared_threshold(answer):
    return bool(re.search(
        r"\b(?:target(?:nya)?|ambang|batas|maksimal|minimal|kurang dari|lebih dari|paling lama)"
        r"[^.;!?]{0,55}?\d+(?:[.,]\d+)?\s*(?:%|persen\b|ms\b|milidetik\b|detik\b|hz\b)",
        answer,re.I))
