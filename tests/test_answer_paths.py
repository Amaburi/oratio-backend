from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from app import examiner as ex, probes


def example(answer, text="Latensi diukur pada perangkat uji. Latensi 250 ms.",
            question="Bagaimana Anda mengukur latensi pada perangkat uji?"):
    src=ex.Source(id=1,slide=1,text=text)
    return ex.Exam(title="Riset",adaptive=True,current=src,context_slides=[src],
        history=[ex.Turn(source=1,question=question,answer=answer)],candidates=[],
        manuscript="",more=False,probe_allowed=True,
        reserves=[ex.Card(source=1,question="Bukti apa yang menunjukkan lonjakan latensi pada perangkat uji?")])


class Answers(IsolatedAsyncioTestCase):
    async def test_correction_and_mismatch(self):
        for answer,expected in [("Bukan begitu, Pak.","asumsi"),("Izin meluruskan, Pak.","asumsi"),
                                ("Latensi 500 ms.","perbedaan angka")]:
            with self.subTest(answer=answer),patch.object(ex,"generate",side_effect=AssertionError):
                stats={}
                result=await ex.decide(example(answer),stats)
                self.assertEqual(result.action,"probe")
                self.assertIn(expected,result.question)
                self.assertTrue(stats["clarification"])
                self.assertNotIn("500",result.question)

    def test_units_and_conditions(self):
        for a in ["Latensi 0,25 detik.","Latensi 250 milidetik.","Jika latensi 300 ms, kami ukur ulang.",
                  "Target latensi 200 ms.", "Akurasi 95%."]:
            with self.subTest(a=a):
                self.assertNotEqual(ex.assess(example(a)),"possible_conflict")
        self.assertEqual(probes.different_measurement("Recall 65 persen","Recall 75%"),"recall")
        self.assertIsNone(probes.different_measurement("Akurasi 77%","Akurasi 80% dan akurasi 72%"))

    def test_targets_and_multiple_runs(self):
        compare = probes.different_measurement
        self.assertIsNone(compare("Latensi 500 ms", "Target latensi 250 ms"))
        self.assertIsNone(compare("Latensi 300 ms dan latensi 450 ms", "Latensi 250 ms"))
        self.assertEqual(compare("Latensi 500 ms", "Target latensi 500 ms. Latensi 250 ms."), "latensi")

    async def test_offtopic_short(self):
        with patch.object(ex,"generate",side_effect=TimeoutError()) as gen,self.assertRaises(TimeoutError):
            stats={}
            await ex.decide(example("Harga beras naik"),stats)
        self.assertEqual(stats["policy_reason"],"off_topic")
        gen.assert_awaited_once()

    async def test_other_subjects(self):
        for text,question in [
            ("Survei melibatkan responden dari beberapa daerah.","Bagaimana Anda menguji validitas survei?"),
            ("Estimasi biaya berdasarkan proyeksi kebutuhan transportasi.","Bagaimana menguji estimasi biaya jika permintaan berubah?")]:
            with self.subTest(text=text):
                live=example("Saya rasa sudah pasti.",text,question)
                exam=live.model_copy(update=dict(current=None,history=[],candidates=[live.current],reserves=[]))
                stats={"reserves":[]}
                opening=ex.grounded(exam,ex.Card(source=1,question=question))
                ex.prepare_selected(exam,[opening],{},stats)
                self.assertTrue(stats["lead_ready"])
                live.reserves=[ex.Card(**x) for x in stats["reserves"]]
                with patch.object(ex,"generate",side_effect=AssertionError):
                    d=await ex.decide(live,{})
                self.assertEqual(d.action,"probe")
                self.assertNotEqual(d.question,question)

    async def test_plan_is_not_an_observed_result(self):
        for answer in [
            "Kami akan menguji latensi pada perangkat uji menggunakan tiga skenario jaringan.",
            "Target latensi 500 ms pada perangkat uji.",
            "Kami belum mengukur latensi pada perangkat uji.",
        ]:
            with self.subTest(answer=answer),patch.object(ex,"generate",side_effect=AssertionError):
                stats={}
                decision=await ex.decide(example(answer),stats)
                self.assertEqual(decision.action,"probe")
                self.assertIn("kriteria",decision.question)
                self.assertTrue(stats["planned_only"])
                self.assertFalse(stats["evidence_signal"])
                self.assertFalse(stats.get("reserve_used"))
                self.assertEqual(stats["policy_reason"],"missing_evidence")

    def test_observation_plus_future_work(self):
        for answer in [
            "Kami akan mengukur latensi. Pada percobaan awal tercatat 250 ms.",
            "Latensi 250 ms, sedangkan target latensi 200 ms.",
            "Kami sudah menguji latensi dan akan menguji akurasi.",
            "Jika perangkat baru digunakan, latensi akan berubah.",
        ]:
            with self.subTest(answer=answer):
                self.assertFalse(probes.plan_only(answer))
        self.assertEqual(probes.different_measurement(
            "Latensi 350 ms. Kami menargetkan latensi 250 ms.", "Latensi 250 ms"),"latensi")

    async def test_plan_does_not_repeat_clarification(self):
        live=example("Kami akan menguji latensi pada perangkat uji.")
        live.history.append(ex.Turn(source=1,question="Apa kriteria keberhasilan pengujian latensi?",
                                    answer="Kami akan mengukur latensi pada perangkat uji."))
        with patch.object(ex,"generate",side_effect=AssertionError):
            stats={}
            self.assertEqual((await ex.decide(live,stats)).action,"finish")
            self.assertEqual(stats["policy_reason"],"already_clarified")

    def test_target_before_observed_measurement(self):
        self.assertEqual(probes.different_measurement(
            "Target latensi 250 ms, tetapi latensi 350 ms.", "Latensi 250 ms"),"latensi")
        self.assertIsNone(probes.different_measurement(
            "Target latensi 350 ms, namun latensi 250 ms.", "Latensi 250 ms"))
