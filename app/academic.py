"""Bounded local evidence selection. A link is a hypothesis, never proof."""
import re

PAIRS = [
    (r"pass rate|kasus uji lulus|tes lulus", r"coverage|cakupan kode", "gap",
     "Bedakan tes lulus dari cakupan. Uji risiko yang tersisa sesuai lingkup metrik."),
    (r"pdf", r"jspdf|pdf-lib|html2canvas", "roles",
     "Uji cara melacak kegagalan dari tampilan ke berkas. CSS mengatur tampilan, html2canvas meraster, jsPDF/pdf-lib menangani PDF."),
    (r"akurasi|f1|presisi|recall", r"pembicara|speaker|split|data uji|derau", "limits",
     "Uji batas generalisasi hasil pada kondisi uji yang berbeda."),
    (r"tujuan|meningkatkan|mempercepat|efisiensi",r"evaluasi|pengujian|pengukuran|hasil uji","gap",
     "Indikator apa yang membedakan pencapaian tujuan dari keberhasilan fungsi saja?"),
    (r"metode|algoritma|arsitektur|model\b",r"baseline|alternatif|pembanding|perbandingan","method",
     "Uji alasan pemilihan terhadap alternatif dengan kriteria yang sama."),
    (r"transaksi|penomoran|persetujuan",r"duplikasi|bersamaan|akses|audit","failure",
     "Uji satu kondisi kegagalan dan cara mendeteksinya."),
]
STOP = set("hasil pembahasan aplikasi penelitian dengan untuk pada yang dalam dari sistem data atau sebagai proses menggunakan dapat tanpa tersebut secara adalah".split())

def words(text):
    return set(re.findall(r"[a-z0-9-]{4,}", text.lower())) - STOP

def frame(exam, source):
    pages = {s.slide:s for s in [*exam.context_slides,*exam.candidates] if s.slide != source.slide}
    text = source.text.lower()
    vocab = words(text)
    def overlap(s):
        return len(vocab & words(s.text))
    best = None
    for a,b,kind,task in PAIRS:
        for left,right in ((a,b),(b,a)):
            if not re.search(left,text):
                continue
            targets = [s for s in pages.values() if re.search(right,s.text,re.I)]
            if kind == "roles" and not re.search(r"jspdf|pdf-lib|html2canvas|pdf generation|ekspor pdf|auto-generate pdf|tailwind",text):
                continue
            if kind == "roles" and left == b:
                targets = [s for s in targets if re.search("tailwind|browser|react",s.text,re.I)]
            if kind not in ("roles","gap","limits","method"):
                targets = [s for s in targets if overlap(s)]
            if targets:
                best = max(targets,key=lambda s: (kind == "roles" and bool(re.search(r"tailwind|jspdf|html2canvas",s.text,re.I)), overlap(s)))
                at = re.search(right,best.text,re.I).start()
                return dict(angle=kind,task=task,slide=best.slide,
                            support=best.text[max(0,at-65):at+145])
    if re.search("metode|algoritma|arsitektur|model|pendekatan",text):
        kind,task = "method","Uji alasan pemilihan dan kondisi yang membuat alternatif lebih tepat."
    elif re.search("batas|evaluasi|sampel|cakupan|akurasi",text):
        kind,task = "limits","Uji batas kesimpulan atau kondisi yang belum terwakili."
    else:
        kind,task = "failure","Uji satu skenario kegagalan spesifik dan indikatornya."
    result = dict(angle=kind,task=task)
    best = max(pages.values(),key=overlap,default=None)
    if best and overlap(best)>=2:
        result.update(slide=best.slide,support=best.text[:210])
    return result

def check(q, source, link):
    if q.startswith(("apa itu ", "apa pengertian ", "apa definisi ")):
        raise ValueError("no_critical_angle")
    material = (source.text+" "+link.get("support","")).lower()
    if re.search(r"\bkegagalan (?:elevasi|curah hujan|suhu udara|ketinggian wilayah)\b",q):
        raise ValueError("variable_as_device")
    if re.search(r"\bmembedakan (?:penghematan|konsumsi|akurasi|latensi|durasi|biaya)\b[^?,]{0,50} (?:dari|dengan) periode (?:sebelum|setelah|sesudah)\b",q):
        raise ValueError("incompatible_comparison")
    if re.search(r"\b(?:jika|bila|seandainya)\b[^?]+, (?:bagaimana|berapa) (?:skor |nilai )?(?:macro[ -]?f1|akurasi|latensi|recall|presisi)(?:nya)?\?$",q):
        raise ValueError("hypothetical_score")
    if re.search(r"\bmemvalidasi (?!bahwa |apakah )[^?,]{2,54} (?<!yang )(?:dihitung|dinilai|diukur|dipilih|dicatat) (?:dari|oleh|dengan|pada)\b",q):
        raise ValueError("malformed_question")
    if re.search(r"(tailwind(?: css)?|html2canvas|css)\b.{0,38}\b(menghasilkan|membuat|menulis|mengekspor|mencetak|membangkitkan) (?:dokumen |file |berkas )?pdf\b",q) or re.search(
        r"(?:jspdf|pdf-lib).{0,30}(?:mengatur gaya css|merender html ke canvas)",q):
        raise ValueError("technology_role")
    if re.search(r"\b(?:tailwind|html2canvas|jspdf|pdf-lib)\b",q):
        for name in re.findall(r"\b(?:tailwind|html2canvas|jspdf|pdf-lib)\b",q):
            if name not in material and not re.search(r"alternatif|dibanding|seandainya",q):
                raise ValueError("unsupported_technology")
    if re.search(r"coverage backend|cakupan (?:kode )?backend",q) and re.search(r"backend.{0,25}belum tersedia",material) and re.search(r"backend.{0,18}\d+[,.]?\d*%",q):
        raise ValueError("scope_mismatch")
    if re.match(r"^(berapa (?!penurunan|perubahan|selisih)|sebutkan|apa saja|apa nama|apa fungsi|apakah|adakah)\b",q) and not re.search(
            r"jika|seandainya|dibanding|tanpa|meski|gagal|cukup untuk|risiko|alternatif|konsekuensi",q):
        raise ValueError("direct_lookup")
    if words(q) and words(q) <= words(material) | {"bagaimana","mengapa","berapa","apakah","jelaskan"}:
        raise ValueError("direct_lookup")

def linked(q,source,link):
    extra = words(link.get("support","")) - words(source.text)
    return bool(words(q) & extra and words(q) & words(source.text))


# Select the object of the challenge before asking the model to phrase it.
# A missing measurement in a snippet is not proof that no measurement exists.
LENSES = (
    (r"pass rate|kasus uji lulus|statement coverage|coverage frontend", "coverage",
     "Kelulusan tes belum menentukan luas kode yang diuji.", "Uji risiko tersisa dengan membedakan lingkup tes dan cakupan kode."),
    (r"penomoran|nomor unik|duplikasi nomor", "concurrency",
     "Keunikan pada satu permintaan belum menjamin keunikan saat bersamaan.", "Minta bukti jika dua permintaan bersamaan dan satu gagal."),
    (r"akses|kewenangan|otorisasi", "authorization",
     "Tampilan dibatasi belum membuktikan pembatasan di server.", "Minta hasil uji saat pengguna mencoba tindakan di luar perannya."),
    (r"approval|persetujuan|tahap wajib", "workflow",
     "Urutan normal belum membuktikan tahap wajib tidak dapat dilewati.", "Uji akibat jika persetujuan terlambat atau ditolak."),
    (r"html2canvas|jspdf|pdf-lib|pdf generation", "render",
     "Tampilan benar belum menjamin berkas sesuai.", "Uji cara membedakan gangguan tampilan dari kegagalan ekspor PDF."),
    (r"excel|impor|formulir", "input",
     "Format seragam belum menjamin isi valid.", "Uji cara mendeteksi data tidak lengkap atau ganda."),
    (r"pembicara|penutur|speaker", "split",
     "Kinerja pada suara yang dikenal belum menjamin generalisasi.", "Minta bukti pemisahan identitas penutur saat evaluasi."),
    (r"efisiensi|waktu proses|mempercepat", "impact",
     "Perubahan proses belum mengukur manfaatnya.", "Tentukan pembanding dari kondisi yang tertulis dalam materi."),
)


def objective(text, link):
    for pattern, name, gap, test in LENSES:
        match = re.search(pattern,text,re.I)
        if match:
            return dict(kind=name, anchor=match.group(),gap=gap,test=test)
    gap = {"method":"Alasan memilih metode dibanding alternatif.",
           "limits":"Batas penerapan hasil pada kondisi lain.",
           "gap":"Kesesuaian indikator dengan klaim.",
           "roles":"Batas tanggung jawab setiap komponen."}
    return dict(kind=link["angle"],gap=gap.get(link["angle"],"Ketahanan di luar kondisi normal."),
                test=link["task"])


def brief(source, claim, link, report=""):
    renderer = re.search("html2canvas|jspdf|pdf-lib",source.text,re.I)
    if link["angle"] == "roles" and renderer:
        pos = renderer.start()
        claim = source.text[max(0,pos-65):pos+125]
        goal = objective(renderer.group(),link)
    else:
        goal = objective(claim,link)
    if goal["kind"] == "coverage" and re.search(r"user testing.{0,90}lisan",source.text,re.I):
        goal = dict(kind="limits",anchor="user testing",
                    gap="Tanggapan lisan belum mengukur keberhasilan tugas.",
                    test="Minta indikator terukur untuk melengkapi tanggapan pengguna.")
        pos = re.search("user testing",source.text,re.I).start()
        claim = source.text[max(0,pos-55):pos+145]
    elif goal["kind"] == "coverage" and re.search("kesimpulan",source.text[:80],re.I):
        goal = dict(kind="limits",anchor="pengujian",gap="Kesimpulan hanya berlaku pada skenario yang diuji.",
                    test="Minta satu skenario di luar pengujian yang bisa mengubah kesimpulan.")
    # Keep only one connected passage and one relevant report excerpt.
    result = dict(claim=claim,goal=goal)
    if link.get("support") and (goal["kind"] in {"coverage","render"} or
                                len(words(claim) & words(link["support"])) >= 2):
        result["support"] = link["support"]
    if report and words(report) & words(claim):
        result["report"] = report[:180]
    return result


def coverage_pair(source, link):
    """Only join a passed-test count to explicitly scoped statement coverage."""
    count = re.search(r"(?<![\d.,])(\d+) kasus uji lulus\b",source.text,re.I)
    metric = re.search(r"\bcoverage\s+(frontend(?:\s*(?:&|dan)\s*shared)?)\s+statement\s+(\d+(?:[.,]\d+)?)\s*%",
                       link.get("support",""),re.I)
    if not count or not metric or float(metric[2].replace(",",".")) > 100:
        return None
    return f"{count[1]} kasus uji lulus", f"statement coverage {metric[1]} {metric[2]}%"


def attach_pair(question, pair):
    if not pair:
        return question
    count, metric = pair
    if re.search(r"\d",question):
        if question.lower().startswith(("apakah ","berapa ")):
            raise ValueError("direct_lookup")
        normalized = re.sub(r"\b(hanya|sebesar)\s+", "",question.casefold())
        if not all(x.casefold() in normalized for x in pair):
            raise ValueError("scope_mismatch")
        return question
    if not re.search(r"\b(risiko|cakupan|coverage|teruji|terlewat|pengujian|diuji)\b",question,re.I):
        raise ValueError("claim_mismatch")
    if not question.startswith(("Bagaimana ","Apa ","Risiko apa ","Bukti apa ","Indikator apa ")):
        raise ValueError("question_format")
    result = f"{count}, tetapi {metric}. {question}"
    if len(result)>165:
        raise ValueError("question_format")
    return result


def signature(text):
    """Only collapse paraphrases with both a shared object and a shared scenario."""
    q = text.lower()
    for obj,pattern in (("number",r"nomor|penomoran"),("access",r"akses|otorisasi"),
                        ("approval",r"persetujuan|approval"),("speaker",r"penutur|pembicara")):
        if re.search(pattern,q):
            for event,rx in (("rollback",r"rollback|pembatalan"),("concurrent",r"bersamaan|serentak|simultan"),
                             ("leak",r"kebocoran|bocor|latih"),("denied",r"ditolak|tanpa izin|tidak berhak")):
                if re.search(rx,q):
                    return obj,event
    return None


def check_premise(q, source, link):
    """Conservative guard for asserted outcomes. Hypothetical tests remain allowed."""
    if re.search(r"(?<!\w)(?:goal\.(?:gap|test)|required_term|followup|anchors?|"
                 r"satu skenario kegagalan spesifik|skenario kegagalan spesifik dan indikatornya|"
                 r"(?:sesuai|ikuti) urutan topik|sistem menyisipkan|"
                 r"maksimal \d+ (?:kata|karakter)|jangan (?:salin|tulis|karang|sebut)|"
                 r"gunakan istilah (?:teknis|objek)|isi (?:json|question))\b",q):
        raise ValueError("instruction_echo")
    material = " ".join((source.text+" "+link.get("support","")).casefold().split())
    if "beban kerja setara" in q and "beban kerja" not in material:
        raise ValueError("instruction_echo")
    if re.search(r"\b(?:arsitektur|performa) [^?]{1,45}tidak sesuai dengan isi audio",q):
        raise ValueError("incompatible_comparison")
    if re.search(r"\b(?:dwe|dwg)\b", q):
        if "durasi minimal" in q and "durasi minimal" not in material:
            raise ValueError("unsupported_measurement")
        if ("bulan sebelumnya" in q and "current month" in material
                and not re.search("bulan sebelumnya|previous month",material)
                and not re.search(r"\b(jika|bila|seandainya|dibandingkan)\b",q)):
            raise ValueError("unsupported_period")
    verdict = re.compile(r"\b(?:tidak memuaskan|tidak akurat|tidak efektif|gagal total|"
                         r"(?:lebih )?(?:buruk|unggul|rendah|tinggi) dari(?:pada)?|"
                         r"terbukti (?:efektif|berhasil|gagal)|"
                         r"(?:akurasi|kinerja|performa|macro f1|hasilnya|recall|presisi|skor)"
                         r"(?: yang| model| sangat| begitu| sudah| justru| menjadi){0,3} "
                         r"(?:buruk|rendah|tinggi|menurun|meningkat|jelek|bagus))\b")
    for match in verdict.finditer(q):
        if match.group() in material:
            continue
        prefix = re.split(r"[,;.!?]",q[:match.start()])[-1]
        if not re.search(r"\b(jika|bila|apabila|seandainya|andaikan|misalnya)\b",prefix):
            raise ValueError("unsupported_result")


# Prefer questions asking for an observable test over restating the claim.
# This is a ranking signal, never a grade for the student's research.
# Question stems are not new scientific concepts. Compare against the
# source after removing them from both sides, including conversational filler.
SCAFFOLD = set("""
bagaimana anda saudara mengapa jika bila ketika dampak risiko saja bukti indikator
perlu apakah adanya terjadi digunakan memastikan menguji mengukur dapat membuktikan
seberapa terhadap membedakan mendeteksi memverifikasi memvalidasi mengisolasi
menelusuri mencegah menunjukkan diperlukan cara metode tersebut kriteria diteliti
menjelaskan melakukan jelaskan menentukan menilai pengujian dilakukan penting
benar tepat baik menurut bisa secara efektif pada mana bagaimana menerapkan
""".split())


def substantive_terms(text):
    return words(text) - SCAFFOLD


def challenge(question, claim):
    q = question.casefold()
    contrast = bool(re.search(
        r"\b(?:jika|bila|ketika|meski|tanpa|dibandingkan|dibanding|berbeda|alternatif|"
        r"gagal|ditolak|terputus|terlambat|berubah|di luar|belum pernah)\b", q))
    test = bool(re.search(
        r"\b(?:bukti|indikator|tolok ukur|kriteria|menguji|memverifikasi|mengukur|mengisolasi|"
        r"membedakan|mendeteksi|menelusuri|membuktikan|pembanding|mencegah)\b", q))
    extra = substantive_terms(q) - words(claim)
    return 2*int(contrast) + 3*int(test) + int(bool(extra)) - 3*int(not extra)


def opening_style(question):
    q = question.casefold()
    if re.search(r"\b(?:membedakan|mengisolasi|dibandingkan|pembanding|alternatif)\b", q):
        return "comparison"
    if re.search(r"\b(?:bukti|indikator|kriteria|mengukur|menguji|mendeteksi|memverifikasi)\b", q):
        return "verification"
    if re.search(r"\b(?:gagal|ditolak|terputus|terlambat|kerusakan|duplikasi)\b", q):
        return "failure"
    if re.search(r"\b(?:batas|generalisasi|di luar|bias|berbeda)\b", q):
        return "limits"
    return "other"


def sharpen(question, source, context, report=""):
    """Offer a more precise challenge only when its premises are traceable."""
    q = question.casefold()
    if ("pengenalan emosi" in q and "pengenalan emosi" in source.text.casefold()
            and all(word in q and word in report.casefold() for word in ("rekaman","segmen"))):
        yield "Jika evaluasi pengenalan emosi per segmen dan per rekaman memberi kesimpulan berbeda, bagaimana Anda menentukan mana yang lebih relevan?",None
    if ("pengenalan emosi" in q and "pengenalan emosi" in source.text.casefold() and
            re.search(r"(?:hasil|kinerja|skor|nilai) (?:yang )?berbeda|dua penyebab kegagalan|^apa dampak",q)):
        other = next((p for p in context if p.slide!=source.slide and
                      re.search(r"penutur.{0,60}latih.{0,60}uji",p.text,re.I)),None)
        if other:
            yield "Bagaimana Anda menguji apakah pengenalan emosi tetap andal pada penutur yang tidak ikut pelatihan?",other.slide
    if (substantive_terms(q) - words(source.text) and
            not re.match(r"^(apa dampak|apa risiko|bagaimana jika|bagaimana dampak|bagaimana anda membedakan dua penyebab)", q)):
        return
    if re.search(r"\d+%|\bbukti\b|\bindikator\b", q):
        return
    text = source.text.casefold()
    pages = [s for s in context if s.slide != source.slide]
    def corroboration(pattern):
        return next((p for p in pages if re.search(pattern,p.text,re.I)),None)
    metric = re.search(r"\b(?:macro f1|akurasi|presisi|recall)\b",question,re.I)
    if metric and metric.group().lower() in text and re.search(r"\bkelas\b",text):
        name = metric.group()
        other = corroboration(r"penutur|pembicara")
        if other and "emosi" in text:
            yield f"Jika {name} membaik, bagaimana Anda memeriksa apakah satu kelas emosi justru memburuk pada penutur baru?",other.slide
        yield f"Jika {name} tetap sama, bagaimana Anda mendeteksi perubahan kinerja yang berlawanan antarkelas?",source.slide
    sample = re.search(r"\b(?:survei|kuesioner)\b",question,re.I)
    if sample and sample.group().lower() in text and re.search(r"sampel|responden|partisipan",text):
        yield f"Bagaimana Anda mengukur bias {sample.group()} jika kelompok yang paling terdampak justru jarang merespons?",source.slide
    if "biaya" in q and "biaya" in text and re.search(r"estimasi|proyeksi|perkiraan",text):
        yield "Jika permintaan berubah, bagaimana Anda mengukur sensitivitas estimasi biaya terhadap asumsi awal?",source.slide
    if "curah hujan" in text and "curah hujan" in q:
        other = corroboration(r"curah hujan.{0,85}(rerata|rata-rata).{0,40}stasiun terdekat")
        if other:
            yield "Saat hujan ekstrem, bagaimana Anda menguji bias estimasi curah hujan dari rerata stasiun terdekat?",other.slide
    if "persetujuan" in q and "persetujuan" in text and "jejak audit" in text:
        yield "Jika isi dokumen berubah, bukti apa dalam jejak audit yang menghubungkan persetujuan dengan versi yang diperiksa?",source.slide
    if "pengujian fungsional" in q and "pengujian fungsional" in text and "akses" in text:
        yield "Dalam pengujian fungsional, bagaimana Anda membedakan penolakan akses di tampilan dari penolakan di server?",source.slide
    if ("penomoran" in q or "nomor" in q) and all(re.search(r"\b"+w+r"\b",text) for w in ("nomor","rollback","commit","dibatalkan")):
        yield "Jika transaksi gagal sebelum commit, bagaimana Anda membedakan status nomor itu dari nomor dokumen yang dibatalkan setelah terbit?",source.slide
    if "penutur" in q and "penutur" in text and "latih" in text and "uji" in text:
        yield "Bagaimana Anda mengisolasi pengaruh identitas penutur jika kalimat yang sama muncul di data latih dan data uji?",source.slide


def scenario(claim):
    """Select a hypothetical stressor only for a matching procedure."""
    text = claim.casefold()
    for cues, condition in (
        (("penutur","latih","uji"), "kalimat sama diucapkan penutur berbeda"),
        (("emosi","rekaman"), "durasi rekaman berbeda antarkelas"),
        (("curah hujan","stasiun"), "hujan lokal tidak terdeteksi di stasiun terdekat"),
        (("curah hujan","elevasi"), "curah hujan sama pada dua wilayah dengan elevasi berbeda"),
        (("recall","peringatan palsu"), "recall naik bersamaan dengan peringatan palsu"),
        (("persetujuan","audit"), "isi direvisi setelah satu tahap persetujuan"),
        (("nomor","unik"), "dua pengajuan bersamaan dan satu dibatalkan"),
        (("akses","peran"), "peran berubah di tengah sesi"),
    ):
        if all(re.search(r"\b"+re.escape(term)+r"\b",text) for term in cues):
            return condition
    return ""
