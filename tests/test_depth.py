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

    def test_require_context_and_followup_before_replacing(self):
        from benchmark_0913 import DECKS_13
        for deck, source_id, original, expected in [
            ("SER",1,"Mengapa pengenalan emosi suara menggunakan HuBERT pada INESCO menghasilkan kinerja yang berbeda per rekaman dan per segmen?","penutur"),
            ("SER",1,"Bagaimana Anda membedakan dua penyebab kegagalan dalam pengenalan emosi suara menggunakan HuBERT pada INESCO?","penutur"),
            ("SER",4,"Apa dampak jika Macro F1 digunakan untuk membandingkan kinerja tiga kelas emosi?","penutur baru"),
            ("Banjir",1,"Apa dampak sensor curah hujan yang gagal pada pemetaan risiko banjir?","stasiun terdekat"),
            ("Dokumen",2,"Apa dampak jika persetujuan tidak bertahap dalam jejak audit?","versi yang diperiksa"),
        ]:
            with self.subTest(deck=deck):
                sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(DECKS_13[deck],1)]
                exam=fixture("plan").model_copy(update=dict(context_slides=sources,candidates=sources))
                old=ex.grounded(exam,ex.Card(question=original,source=source_id))
                accepted=[old]
                with patch.object(ex.probes,"options",return_value=[]):
                    ex.refine_openings(exam,accepted,{}, {})
                    self.assertEqual(accepted[0],old)
                stats={"reserves":[]}
                ex.refine_openings(exam,accepted,{},stats)
                self.assertIn(expected,accepted[0].question)
                self.assertEqual(accepted[0].source,source_id)
                self.assertEqual(stats["refinements"][0]["source"],source_id)
                ex.prepare_selected(exam,accepted,{},stats)
                self.assertTrue(stats["lead_ready"])
                self.assertTrue(ex.deepens(accepted[0].question,stats["reserves"][0]["question"]))

    def test_missing_support_is_not_invented(self):
        source=ex.Source(id=1,slide=1,text="Curah hujan dan elevasi digunakan dalam pemetaan risiko banjir.")
        q="Apa dampak sensor curah hujan yang gagal pada pemetaan risiko banjir?"
        other=ex.Source(id=2,slide=2,text="Curah hujan diganti dengan rerata stasiun di seluruh wilayah.")
        self.assertEqual(list(academic.sharpen(q,source,[source,other])),[])
        self.assertFalse(list(academic.sharpen("Bukti apa yang bisa mendeteksi bias curah hujan?",source,[source])))

    async def test_next_card_changes_style(self):
        exam=fixture("specific")
        exam.context_slides=[exam.current,*exam.candidates]
        exam.prepared=[
            ex.Card(source=2,question="Jika isi dokumen berubah, bagaimana Anda memastikan persetujuan masih berlaku?"),
            ex.Card(source=3,question="Bagaimana Anda membedakan kesalahan impor Excel dari kegagalan ekspor PDF?")]
        with patch.object(ex,"generate",side_effect=AssertionError):
            result=await ex.decide(exam,{})
        self.assertEqual(result.source,3)

    async def test_report_compares_units_without_claiming_a_difference(self):
        from benchmark_0913 import DECKS_13, PASSAGES
        from unittest.mock import patch
        source=ex.Source(id=1,slide=1,text=DECKS_13["SER"][0])
        exam=fixture("plan").model_copy(update=dict(candidates=[source],context_slides=[source],
            passages=[ex.Passage(page=9,text=PASSAGES["SER"])],retrieval="bm25"))
        raw="Mengapa pengenalan emosi suara menggunakan HuBERT pada INESCO menghasilkan hasil yang berbeda per rekaman dan per segmen?"
        with patch.object(ex,"generate",return_value={"cards":[{"question":raw}]}):
            stats={}
            output=await ex.decide(exam,stats)
        self.assertTrue(output.question.startswith("Jika "),output.question)
        self.assertEqual(stats["refinements"],[dict(source=1,report_page=9)])
        self.assertEqual(stats["decision_origin"],"model_with_evidence")
        self.assertIn("rekaman panjang",stats["reserves"][0]["question"])
        self.assertNotIn(PASSAGES["SER"],str(stats))
