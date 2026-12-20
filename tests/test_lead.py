import unittest
from unittest.mock import patch
from app import examiner as ex
from app import probes


class Lead(unittest.IsolatedAsyncioTestCase):
    def exam(self, *texts):
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(texts,1)]
        return ex.Exam(title="Penelitian",adaptive=True,candidates=sources,context_slides=sources,
             current=None,history=[],manuscript="",probe_allowed=False,more=False)

    def test_broken_syntax(self):
        with self.assertRaisesRegex(ValueError,"malformed_question"):
            ex.check_language("bukti apa sensor curah hujan gagal merekam akan mengakibatkan dampak apa?")
        self.assertEqual(ex.clean_question("Bagaimana dampak penolakan?"),"Apa dampak penolakan?")
        ex.check_language("bukti apa yang menunjukkan kegagalan sensor saat hujan ekstrem?")

    def test_paraphrase(self):
        self.assertTrue(probes.repeated_core("Apa dampak jika sensor gagal merekam?",
            "Apa risiko jika sensor gagal merekam?"))
        self.assertFalse(probes.repeated_core("Apa dampak jika sensor gagal merekam?",
            "Bukti apa yang bisa membedakan kerusakan sensor dari gangguan jaringan?"))

    async def test_winner_first(self):
        exam=self.exam("Latensi diukur pada perangkat baru selama pengujian.",
                       "Pengujian penomoran unik ketika dua transaksi berjalan bersamaan.")
        async def fake(e,stats,system,data,schema,budget):
            self.assertNotIn("followup",schema["properties"]["cards"]["items"]["required"])
            questions=["Bagaimana menguji latensi pada perangkat baru?" if "latensi" in t["claim"].lower()
                       else "Bagaimana mencegah duplikasi penomoran jika dua transaksi berjalan bersamaan?"
                       for t in data["topics"]]
            return {"cards":[{"question":q} for q in questions]}
        stats={}
        with patch.object(ex,"generate",side_effect=fake) as gen:
            lead=await ex.decide(exam,stats)
            gen.assert_awaited_once()
        self.assertEqual(stats["reserves"][0]["source"],lead.source)
        self.assertTrue(stats["lead_ready"])
        self.assertEqual(stats["reserve_origins"][str(lead.source)],"rule")

    async def test_new_domain_timeout_keeps_question(self):
        exam=self.exam("Kelembapan tanah diukur pada beberapa lokasi kebun.",
                       "Penguapan air diukur menggunakan wadah terbuka.")
        async def fake(e,stats,system,data,schema,budget):
            if budget==85:
                raise TimeoutError()
            return {"cards":[{"question": "Bagaimana menguji kelembapan tanah jika lokasi berubah?" if "tanah" in t["claim"]
                               else "Bagaimana mengukur penguapan air jika wadah terbuka terkena hujan?"}
                                for t in data["topics"]]}
        stats={}
        with patch.object(ex,"generate",side_effect=fake) as gen:
            lead=await ex.decide(exam,stats)
        self.assertEqual(gen.await_count,2)
        self.assertEqual(stats["lead_retry_error"],"TimeoutError")
        self.assertFalse(stats["lead_ready"])
        self.assertEqual(lead.action,"ask")

    async def test_non_matching_answer_never_uses_reserve(self):
        exam=self.exam("Latensi diukur pada perangkat yang berbeda.")
        exam.current=exam.candidates.pop()
        exam.history=[ex.Turn(source=1,question="Bagaimana menguji latensi perangkat?",
                              answer="Kami menggunakan metode wawancara untuk mengetahui kebutuhan petani.")]
        exam.probe_allowed=True
        exam.reserves=[ex.Card(source=1,question="Indikator apa yang menunjukkan risiko lonjakan latensi perangkat?")]
        with patch.object(ex,"generate",side_effect=TimeoutError()) as gen, self.assertRaises(TimeoutError):
            await ex.decide(exam,{})
        gen.assert_awaited_once()
