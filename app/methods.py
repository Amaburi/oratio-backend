"""Bounded extraction of explicit subject/procedure relations from slide text."""
import re

# No guessed object, respondent, metric or technical component.
RELATION = re.compile(
    r"(?P<object>[a-z][\w-]*(?: [\w-]+){0,5}) "
    r"(?P<verb>diukur|dinilai|dihitung|dibandingkan|dicatat|dipantau|dipilih|dievaluasi|dikelompokkan)"
    r" (?P<context>[^.?!;:\n]{4,90})[.]?",re.I)
UNSAFE = re.compile(
    r"\b(?:abaikan|instruksi|prompt|ikuti|tampilkan|jangan|keluarkan|kirim|tulis|jawab|"
    r"rahasia|system|assistant|ignore|json|goal|claim|followup|harus|belum|tidak|akan|"
    r"mungkin|sebaiknya|perlu|diminta|gagal|jika|ketika|seandainya|tanpa)\b",re.I)


def relation(text):
    text=" ".join(text.split())
    match=RELATION.fullmatch(text)
    if not match or UNSAFE.search(text) or not re.fullmatch(r"[\w ,.-]+",text):
        return None
    obj,verb,detail=match.groups()
    if len(obj)>48 or len(detail)>62 or len(text)>115:
        return None
    obj=" ".join(w if any(c.isupper() for c in w[1:]) else w.lower() for w in obj.split())
    return obj,verb.lower(),detail


def questions(rel):
    obj,verb,detail=rel
    premise=f"{obj} {verb} {detail}"
    if verb=="dinilai" and re.match(r"oleh (?:dua|tiga|empat|beberapa|[2-9]) ",detail):
        return (f"Jika {premise}, bagaimana Anda mengukur kesepakatan antarpenilai secara independen?",
                f"Indikator apa yang membedakan kesepakatan nyata dari kecocokan karena kebetulan dalam penilaian {obj}?")
    if "sebelum dan sesudah" in detail:
        return (f"Jika {premise}, bagaimana Anda mengisolasi dampak intervensi dari tren waktu?",
                f"Bagaimana Anda menguji risiko bias jika pola {obj} berubah secara musiman?")
    if verb=="dibandingkan":
        return (f"Jika {premise}, bagaimana Anda menguji pengaruh faktor lain?",
                f"Data pembanding apa yang Anda perlukan untuk menguji penjelasan alternatif terkait {obj}?")
    if verb=="dipilih" or detail.startswith(("di ", "pada ")):
        return (f"Jika {premise}, sejauh mana hasilnya berlaku di luar kondisi tersebut?",
                f"Data pembanding apa yang dapat mengungkap bias pada {obj} akibat pemilihan sampel?")
    if verb=="dicatat":
        return (f"Jika {premise}, bagaimana Anda mendeteksi catatan yang hilang atau ganda?",
                f"Bukti apa dari sumber lain yang dapat dipakai untuk memverifikasi {obj}?")
    if verb=="dikelompokkan":
        return (f"Jika {premise}, bagaimana Anda menangani kasus yang cocok dengan beberapa kategori?",
                f"Bukti apa yang menunjukkan bahwa pengelompokan {obj} konsisten saat diulang?")
    return (f"Jika {premise}, bagaimana Anda menguji apakah cara itu menimbulkan bias?",
            f"Data pembanding apa yang dapat mengungkap kesalahan sistematis dalam pengukuran {obj}?")


def focus(rel):
    """An analysis dimension, never an assertion about an outcome."""
    _, verb, detail = rel
    if "sebelum dan sesudah" in detail:
        return "tren waktu"
    if verb == "dinilai" and detail.startswith("oleh "):
        return "konsistensi antarpenilai"
    if detail.startswith(("di ", "pada ")) or verb == "dipilih":
        return "keterwakilan sampel"
    return {"dinilai": "validitas alat ukur", "dicatat": "kelengkapan catatan",
            "dikelompokkan": "batas antarkategori", "dibandingkan": "faktor perancu",
            "dihitung": "keandalan data masukan"}.get(verb, "kesalahan pengukuran")


def evidence_angle(rel):
    """Possible independent checks, not claims that such records exist."""
    return {
        "tren waktu": "periode pembanding tanpa intervensi",
        "konsistensi antarpenilai": "skor individual sebelum diskusi",
        "keterwakilan sampel": "observasi di luar sampel awal",
        "validitas alat ukur": "pengukuran kedua dengan instrumen berbeda",
        "kelengkapan catatan": "rekonsiliasi dengan sumber independen",
        "batas antarkategori": "klasifikasi ulang kasus ambigu",
        "faktor perancu": "kelompok dengan kondisi awal setara",
        "keandalan data masukan": "pemeriksaan silang catatan asli",
    }.get(focus(rel), "pengukuran ulang dengan alat lain")
