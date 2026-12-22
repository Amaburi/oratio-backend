import unittest
from unittest.mock import patch
from benchmark_real import select, LOCK, trial
from review_real import validate, report


class RealDecks(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.slides=[dict(id=i,slide=i,text=f"Pengujian latensi pada perangkat {i} menggunakan beberapa kondisi jaringan dengan beban yang berbeda.")
                     for i in range(1,11)]

    def exam(self):
        with patch("benchmark_real.extract",return_value=self.slides):
            return select(None)

    def test_no_self_retrieval(self):
        exam=self.exam()
        self.assertEqual(len(exam.candidates),5)
        self.assertFalse({s.id for s in exam.candidates}&{p.page for p in exam.passages})
        self.assertEqual(exam.retrieval,"bm25")
        self.assertFalse(exam.cloud)

    async def test_timeout_is_counted(self):
        with patch("benchmark_real.ex.decide",side_effect=TimeoutError) as call:
            row=await trial(self.exam())
        self.assertEqual(row["lead"]["status"],"timeout")
        self.assertEqual(row["probe"]["status"],"blocked")
        self.assertFalse(row["original"])
        call.assert_awaited_once()

    def sample(self):
        return dict(model="357c53fb659c",locks=LOCK,rows=[
            dict(deck=d,iteration=n,lead=dict(status="ok",question="Bagaimana mengukur latensi?",source=1,ms=12),
                 probe=dict(status="ok",question="Bukti apa yang memperlihatkan lonjakan latensi?",source=1,
                 origin="validated_reserve",attempts=0,ms=2),prepared=True,original=False)
            for d in LOCK for n in range(1,6)])

    def test_compare_only_within_decks(self):
        summary=report(validate([self.sample()]))
        self.assertEqual(summary["repetition"]["lead"],dict(exact_extras=20,near_pairs=50,comparisons=50))
        self.assertEqual(summary["raw_pairs"],0)
        self.assertEqual(summary["prepared"],25)

    def test_bad_runs_do_not_pass(self):
        for case in ("duplicate","missing","cross","provenance"):
            r=self.sample()
            if case=="duplicate":
                r["rows"][0]=r["rows"][1]
            if case=="missing":
                r["rows"].pop()
            if case=="cross":
                r["rows"][1]["probe"]["source"]=3
            if case=="provenance":
                r["rows"][1]["original"]=True
            with self.assertRaises(ValueError):
                validate([r])
