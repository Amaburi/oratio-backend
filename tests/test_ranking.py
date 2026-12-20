from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from app.examiner import Card, decide, quality, deepens
from benchmark import fixture, QUESTION


class Ranking(IsolatedAsyncioTestCase):
    def setUp(self):
        self.detail = "Bukti apa yang menunjukkan nomor dokumen tetap unik ketika transaksi gagal?"
        self.e = fixture("vague")
        self.e.reserves = [Card(source=1,question=self.detail)]

    async def test_rank_and_keep_alternative(self):
        first = "Bagaimana sistem mencegah nomor dokumen ganda jika dua pengajuan masuk bersamaan?"
        second = "Bagaimana Anda menguji bukti keunikan nomor dokumen?"
        stats = {}
        with patch("app.examiner.generate",return_value={"cards":[{"question":second},{"question":first}]}):
            d = await decide(fixture("plan"),stats)
        self.assertEqual(d.question,first)
        self.assertEqual(stats["candidate_count"],2)
        self.assertEqual(stats["bank_size"],1)
        self.assertEqual(stats["reserves"][0]["question"],second)
        self.assertGreater(quality(first,self.e.current)["total"],quality(second,self.e.current)["total"])

    async def test_revalidate_reserve(self):
        stats={}
        with patch("app.examiner.generate",return_value={"action":"probe","question":QUESTION}) as generate:
            result=await decide(self.e,stats)
        self.assertEqual(result.question,self.detail)
        self.assertEqual(stats["decision_origin"],"validated_reserve")
        generate.assert_not_awaited()
        self.assertEqual(stats["attempts"],0)
        self.assertNotIn("generation_failure",stats)

    async def test_forbid_wrong_source_and_repeat(self):
        for card in [Card(source=2,question=self.detail),Card(source=1,question=QUESTION)]:
            self.e.reserves=[card]
            with patch("app.examiner.generate",side_effect=TimeoutError()), self.assertRaises(TimeoutError):
                await decide(self.e,{})

    async def test_conflict_requires_clarification(self):
        self.e.history[-1].answer="Nomor dokumen tidak harus unik."
        with patch("app.examiner.generate",side_effect=TimeoutError()), self.assertRaises(TimeoutError):
            await decide(self.e,{})

    def test_new_angle(self):
        self.assertFalse(deepens(QUESTION,QUESTION))
        self.assertTrue(deepens(QUESTION,self.detail))
