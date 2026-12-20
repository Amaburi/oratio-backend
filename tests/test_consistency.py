import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from benchmark_consistency import DECKS, make_deck, report
from benchmark_ppt import extract
from app.examiner import Exam, decide


class Stable(unittest.IsolatedAsyncioTestCase):
    def test_unrated(self):
        result=report([dict(case="ppt",status="valid",question="Uji?",elapsed_ms=10,round=1,
                            single_suite=True,academic_review={"depth":None})])
        self.assertIsNone(result["mean_depth"])
        self.assertEqual(result["planned_pairs"],1)
        self.assertEqual(result["successful_pairs"],0)

    def test_decks(self):
        with TemporaryDirectory() as d:
            for name,text in DECKS.items():
                path=Path(d)/(name+".pptx")
                make_deck(path,text)
                self.assertEqual([x["text"] for x in extract(path)],text)

    async def test_refill(self):
        slides=[dict(id=1,slide=1,text="Penomoran dokumen unik pada transaksi bersamaan."),
                dict(id=2,slide=2,text="Pengukuran latensi pada perangkat berbeda.")]
        exam=Exam(title="KP",candidates=slides,context_slides=slides,adaptive=True,current=None,
                  history=[],manuscript="",probe_allowed=False,more=False)
        for fail in [True,False]:
            stats={}
            async def model(exam,stats,prompt,data,schema,budget):
                if budget==100 and fail:
                    raise TimeoutError()
                text=data["topics"][0]["claim"]
                q=("Bagaimana menguji penomoran dokumen jika transaksi gagal?" if "Penomoran" in text
                   else "Bagaimana mengukur latensi jika beban perangkat meningkat?")
                return {"cards":[{"question":q}]}
            with patch("app.examiner.generate",model):
                result=await decide(exam,stats)
            self.assertTrue(result.question)
            self.assertEqual(len(stats["bank"]),int(not fail))
            if not fail:
                self.assertNotEqual(stats["bank"][0]["source"],result.source)
