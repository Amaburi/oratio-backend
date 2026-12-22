"""Counterfactual dialogue tests. Same deck, different answers, no inference."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from app import examiner as ex
from benchmark import fixture


def latency(answer):
    source = ex.Source(id=1, slide=1, text="Latensi diukur pada perangkat uji. Latensi 250 ms. Akurasi 92%.")
    nxt = ex.Source(id=2, slide=2, text="Kontrol akses membatasi persetujuan dokumen sesuai peran pengguna.")
    return ex.Exam(title="Sistem", adaptive=True, current=source, context_slides=[source,nxt],
        history=[ex.Turn(source=1,question="Bagaimana Anda mengukur latensi pada perangkat uji?",answer=answer)],
        candidates=[nxt], manuscript="", more=False, probe_allowed=True,
        prepared=[ex.Card(source=2,question="Jika peran pengguna berubah saat sesi aktif, bagaimana Anda menguji kontrol akses?")],
        reserves=[ex.Card(source=1,question="Bukti apa yang menunjukkan lonjakan latensi pada perangkat uji?")])


class ContextTurns(IsolatedAsyncioTestCase):
    async def route(self, exam, action, phrase):
        stats={}
        with patch.object(ex,"generate",side_effect=AssertionError("Unexpected live inference")):
            result=await ex.decide(exam,stats)
        self.assertEqual((result.action,result.source),(action,1 if action=="probe" else 2))
        self.assertIn(phrase,result.question.lower())
        return stats

    async def test_other_metric_cannot_certify_plan(self):
        for answer in [
            "Akurasi 90%, tetapi kami akan mengukur latensi pada perangkat uji menggunakan timer.",
            "Kami akan mengukur latensi pada perangkat uji menggunakan timer. Akurasi 92%.",
            "Pengujian akurasi menunjukkan 92%, tapi kami belum mengukur latensi pada perangkat uji.",
        ]:
            with self.subTest(answer=answer):
                stats=await self.route(latency(answer),"probe","kriteria")
                self.assertFalse(stats["evidence_signal"])

    async def test_result_beats_unrelated_future_work(self):
        for answer in [
            "Kami mengukur latensi pada perangkat uji menggunakan timer dan tercatat 250 ms. Akurasi akan kami ukur.",
            "Target akurasi 95%, tetapi kami mengukur latensi pada perangkat uji menggunakan timer dan tercatat 250 ms.",
            "Akurasi 90%. Kami mengukur latensi pada perangkat uji menggunakan timer dan tercatat 250 ms.",
        ]:
            with self.subTest(answer=answer):
                await self.route(latency(answer),"ask","kontrol akses")

    async def test_criterion_already_supplied(self):
        for answer in ["Target latensi 200 ms pada perangkat uji.",
                       "Kami akan menguji latensi pada perangkat uji dengan batas maksimal 300 ms."]:
            with self.subTest(answer=answer):
                stats=await self.route(latency(answer),"probe","menetapkan")
                self.assertTrue(stats["planned_only"])

    async def test_not_measured_despite_slide_value(self):
        stats=await self.route(latency("Akurasi tercatat 92% sedangkan latensi pada perangkat uji belum diukur."),"probe","angka latensi")
        self.assertTrue(stats["clarification"])
        self.assertEqual(stats["policy_reason"],"conflict")

    async def test_current_conflict_both_metrics(self):
        stats=await self.route(latency("Akurasi 87%, sedangkan latensi 350 ms."),"probe","angka latensi")
        self.assertTrue(stats["clarification"])

    async def test_partial_answer_does_not_reask_same_detail(self):
        e=fixture("vague")
        e.history[0].answer="Nomor dokumen memakai indeks unik pada transaksi paralel."
        e.reserves=[ex.Card(source=1,question=q) for q in [
            "Bukti apa yang menunjukkan nomor dokumen memakai indeks unik pada transaksi paralel?",
            "Bukti apa yang menunjukkan nomor dokumen tetap unik saat transaksi gagal?"]]
        await self.route(e,"probe","gagal")

    async def test_complete_answer_ignores_reserve(self):
        await self.route(latency("Kami mengukur latensi pada perangkat uji dengan timer, tercatat 250 ms."),"ask","kontrol akses")

    async def test_partial_prefers_new_check_over_keyword_overlap(self):
        e=fixture("vague")
        e.history[0].answer="Nomor dokumen memakai indeks unik pada transaksi paralel."
        e.reserves=[ex.Card(source=1,question=q) for q in [
            "Indikator apa yang mendukung nomor dokumen memakai indeks unik pada transaksi paralel?",
            "Bukti apa yang menunjukkan nomor dokumen tetap unik saat transaksi gagal?"]]
        await self.route(e,"probe","gagal")

    async def test_same_reply_different_question_and_unchanged_history(self):
        answer="Akurasi 84%, sedangkan latensi 350 ms."
        for metric in ["akurasi","latensi"]:
            exam=latency(answer)
            exam.history[0].question=f"Bagaimana Anda mengukur {metric}?"
            stored=exam.model_dump()
            stats=await self.route(exam,"probe","angka "+metric)
            self.assertTrue(stats["metric_scoped"])
            self.assertEqual(stored,exam.model_dump())

    def test_keep_mixed_comparisons_corrections_and_decimals(self):
        for question,answer in [
            ("Bagaimana mengukur latensi dan akurasi?","Latensi 250 ms. Akurasi 92%."),
            ("Bagaimana mengukur latensi?","Akurasi naik ketika latensi meningkat."),
            ("Bagaimana mengukur latensi?","Izin meluruskan, Pak. Akurasi 90%. Latensi 250 ms."),
            ("Bagaimana mengukur latensi?","Latensi 200 ms, berbanding terbalik dengan akurasi.")]:
            self.assertEqual(ex.probes.metric_answer(question,answer),answer)
        self.assertEqual(ex.probes.metric_answer("Bagaimana mengukur latensi?",
            "Akurasi 90,3%. Latensi 0,25 detik."),"Latensi 0,25 detik")
