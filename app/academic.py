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
