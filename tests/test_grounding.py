import unittest
from unittest.mock import patch
from app import academic
from app.examiner import Exam, Source, decide, slot_card


class Grounding(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.source = Source(id=13,slide=13,text="Pengujian otomatis 551 kasus uji lulus dengan pass rate 100%")
        self.cover = Source(id=14,slide=14,text="Coverage frontend & shared Statement 8,98% Branch 73,41%")
        self.exam = Exam(adaptive=True,title="KP",current=None,candidates=[self.source],history=[],
                         context_slides=[self.cover],manuscript="",probe_allowed=False,more=False)

    async def test_pair(self):
        data={"cards":[{"question":"Risiko apa yang masih terlewat dalam pengujian otomatis?"}]}
        stats={}
        with patch("app.examiner.generate",return_value=data):
            d=await decide(self.exam,stats)
        self.assertIn("551 kasus uji lulus",d.question)
        self.assertIn("statement coverage frontend & shared 8,98%",d.question)
        self.assertEqual(stats["decision_origin"],"model_with_evidence")

    def test_no_implicit_scope(self):
        self.assertIsNone(academic.coverage_pair(self.source,{"support":"Coverage backend Statement 8,98%"}))
        self.assertIsNone(academic.coverage_pair(self.source,{"support":"Coverage frontend Branch 73,41%"}))
        pair=academic.coverage_pair(self.source,{"support":self.cover.text})
        with self.assertRaisesRegex(ValueError,"scope_mismatch"):
            academic.attach_pair("Apa risiko jika coverage 73,41%?",pair)
        with self.assertRaisesRegex(ValueError,"claim_mismatch"):
            academic.attach_pair("Bagaimana memastikan hak akses?",pair)

    def test_slot_does_not_move(self):
        with self.assertRaisesRegex(ValueError,"claim_mismatch"):
            slot_card("Bagaimana mengukur coverage frontend?",self.source,[self.cover,self.source],
                      {"claim":self.source.text,"goal":{}})

    def test_paraphrase(self):
        sig=academic.signature
        self.assertEqual(sig("Nomor unik saat dua pengajuan serentak"),sig("Penomoran permintaan bersamaan"))
        self.assertNotEqual(sig("Nomor unik saat dua pengajuan serentak"),sig("Penomoran setelah rollback"))
