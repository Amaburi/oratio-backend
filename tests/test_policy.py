from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from app.examiner import assess, dialogue_policy, decide, check_language
from benchmark import fixture
from benchmark_ppt import transfer_controls


class Policy(IsolatedAsyncioTestCase):
    async def test_specific_advances_without_generation(self):
        stats = {}
        with patch("app.examiner.generate") as model:
            result = await decide(fixture("specific"),stats)
            model.assert_not_called()
        self.assertEqual((result.action,result.source),("ask",2))
        self.assertEqual(stats["policy_reason"],"supported_detail")
        self.assertEqual(stats["decision_origin"],"prepared")

    async def test_transfer(self):
        for label,exam,expected in transfer_controls():
            with self.subTest(case=label):
                state = assess(exam)
                policy, reason = dialogue_policy(exam,state,[],{})
                if expected=="probe":
                    self.assertEqual(policy,"probe")
                    if label=="conflict":
                        self.assertEqual(reason,"conflict")
                else:
                    self.assertEqual((await decide(exam,{})).action,expected)

    async def test_unprepared_cannot_probe_again(self):
        e = fixture("specific")
        e.prepared = []
        with patch("app.examiner.generate",return_value={"action":"ask","question":"Jika isi dokumen berubah, bagaimana Anda memastikan persetujuan masih berlaku?"}) as model:
            result=await decide(e,{})
            self.assertEqual(result.action,"ask")
            self.assertEqual(model.call_args.args[4]["properties"]["action"]["enum"],["ask"])

    async def test_repeat_vague_has_limit(self):
        e=fixture("vague")
        e.history.append(e.history[0].model_copy(update={"question":"Bukti apa yang dapat diperiksa?"}))
        stats={}
        self.assertEqual((await decide(e,stats)).action,"ask")
        self.assertEqual(stats["policy_reason"],"already_clarified")

    def test_malformed(self):
        with self.assertRaisesRegex(ValueError,"malformed_question"):
            check_language("apakah pengolahan excel dan pdf dalam aplikasi ini menggunakan teknologi apa saja?")

    async def test_empty_bank_recovery(self):
        for label,exam,_ in transfer_controls():
            if label not in {"vague","conflict"}:
                continue
            exam.context_slides=[exam.current,*exam.candidates]
            with self.subTest(label=label),patch("app.examiner.generate",side_effect=AssertionError):
                stats={}
                result=await decide(exam,stats)
                self.assertEqual(result.action,"probe")
                self.assertEqual(result.source,exam.current.id)
                self.assertIn("penutur",result.question)
                self.assertFalse(stats.get("reserve_used"))
                self.assertEqual(stats["attempts"],0)
                if label=="conflict":
                    self.assertIn("apakah",result.question)
                    self.assertNotIn("tidak tersebar",result.question)
                else:
                    self.assertTrue(stats["live_rule"])
