from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from app import academic, examiner as ex
from benchmark import fixture


class Depth(IsolatedAsyncioTestCase):
    def test_contrast_over_restatement(self):
        for source, generic, specific in [
            ("Macro F1 digunakan untuk membandingkan kinerja pengenalan tiga kelas emosi.",
             "Apa dampak jika Macro F1 digunakan untuk membandingkan kinerja pengenalan tiga kelas emosi?",
             "Bagaimana Anda menguji apakah Macro F1 menutupi penurunan pada kelas yang jarang muncul?"),
            ("Sampel survei dipilih dari pengunjung perpustakaan pada jam kerja.",
             "Apa dampak jika sampel survei dipilih pada jam kerja?",
             "Bukti apa yang menunjukkan sampel survei mewakili pengunjung di luar jam kerja?"),
            ("Perkiraan biaya dihitung berdasarkan harga rata-rata bulanan.",
             "Apa dampak jika perkiraan biaya menggunakan harga rata-rata bulanan?",
             "Bagaimana Anda mengukur kesalahan perkiraan biaya jika harga berubah mendadak?")]:
            with self.subTest(source=source):
                self.assertGreater(academic.challenge(specific,source),academic.challenge(generic,source))

    async def test_rank_without_losing_other_source(self):
        sources = [ex.Source(id=i,slide=i,text=t) for i,t in enumerate([
            "Sampel survei dipilih dari pengunjung perpustakaan pada jam kerja.",
            "Perkiraan biaya dihitung berdasarkan harga rata-rata bulanan."],1)]
        exam = fixture("plan").model_copy(update=dict(context_slides=sources,candidates=sources))
        async def generate(e,stats,system,data,schema,budget):
            return {"cards":[dict(question=(
                "Apa dampak jika sampel survei dipilih dari pengunjung perpustakaan pada jam kerja?"
                if "survei" in t["claim"] else
                "Bagaimana Anda mengukur kesalahan perkiraan biaya jika harga berubah mendadak?"
            )) for t in data["topics"]]}
        with patch.object(ex,"generate",side_effect=generate):
            stats={}
            result=await ex.decide(exam,stats)
        self.assertEqual(result.source,2)
        self.assertEqual(stats["ranking"][0]["style"],"verification")
        self.assertEqual([card["source"] for card in stats["bank"]],[1])

    async def test_style_does_not_override_validation(self):
        exam=fixture("specific")
        exam.context_slides=[exam.current,*exam.candidates]
        exam.prepared=[ex.Card(source=3,question="Bukti apa yang menunjukkan bias pada sensor curah hujan?"),
                       exam.prepared[0]]
        with patch.object(ex,"generate",side_effect=AssertionError):
            result=await ex.decide(exam,{})
        self.assertEqual(result.source,2)
