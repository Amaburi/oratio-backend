from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
import numpy as np
from app.examiner import Passage, decide, assess
from app.rag import rank
from benchmark import fixture


class Retrieval(IsolatedAsyncioTestCase):
    def setUp(self):
        self.docs = [Passage(page=4,text="Pengujian keluaran PDF"),
                     Passage(page=9,text="Nomor dokumen unik memakai penguncian baris.")]

    def test_ranking(self):
        for mode in ["bm25","hybrid"]:
            with patch("app.rag.embed",side_effect=OSError()):
                actual,hits = rank({1:"nomor unik"},self.docs,mode)
                self.assertEqual(actual,"bm25" if mode=="bm25" else "bm25_fallback")
                self.assertEqual(hits[1][0].page,9)
        self.assertEqual(rank({1:"penutur"},self.docs,"bm25")[1][1],[])

    def test_semantic_only(self):
        with patch("app.rag.embed",return_value=np.array([[1.,0.],[0.,1.],[0.,1.]])):
            mode,hits = rank({1:"konkurensi"},self.docs,"hybrid")
            self.assertEqual(mode,"hybrid")
            self.assertEqual(hits[1][0].page,9)

    async def test_followup_evidence_is_local(self):
        for cloud in [True,False]:
            e = fixture("vague")
            e.passages = self.docs
            e.retrieval = "bm25"
            e.cloud = cloud
            with patch("app.examiner.generate",return_value={"action":"probe","question":"Jika proses otomatis gagal, bagaimana Anda mendeteksi nomor dokumen ganda di basis data?"}) as gen:
                stats = {}
                await decide(e,stats)
                data = gen.call_args.args[3]
                self.assertEqual("report" in data, not cloud)
                if not cloud:
                    self.assertEqual(data["report"][0]["page"],9)
                self.assertNotIn("penguncian",str(stats))

    def test_conflicting_claim(self):
        e=fixture("specific")
        self.assertEqual(assess(e),"unverified")
        e.history[-1].answer="Nomor dokumen tidak harus unik."
        self.assertEqual(assess(e),"conflict")

    def test_report_conflict_outside_erp(self):
        e = fixture("specific")
        e.history[-1].answer = "Evaluasi model menggunakan validasi silang."
        self.assertEqual(assess(e,[{"text":"Evaluasi model tidak menggunakan validasi silang."}]),"conflict")
        e.history[-1].answer = "Evaluasi model mencatat akurasi 90%."
        self.assertEqual(assess(e,[{"text":"Evaluasi model mencatat akurasi 85%."}]),"possible_conflict")
        self.assertEqual(assess(e,[{"text":"Durasi presentasi 85 detik."}]),"unverified")

    def test_scoped_cache(self):
        from app.rag import CACHE
        CACHE.clear()
        with patch("app.rag.embed",side_effect=lambda x:np.ones((len(x),3))) as enc:
            for session in ["one","one","two"]:
                rank({1:"nomor"},self.docs,"hybrid",session)
            self.assertEqual([len(c.args[0]) for c in enc.call_args_list],[3,1,3])
        CACHE.clear()

    async def test_auto_switches(self):
        from app.examiner import retrieve_context
        for case,method in [("plan","hybrid"),("vague","bm25")]:
            e = fixture(case)
            e.passages = self.docs
            with patch("app.examiner.rank",return_value=(method,{})) as mock:
                await retrieve_context(e,{})
                self.assertEqual(mock.call_args.args[2],method)
