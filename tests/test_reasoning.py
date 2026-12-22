"""v0.9.20 regressions. No deck IDs or original slide contents required."""
import unittest
from unittest.mock import patch

from app import examiner as ex
from app.reasoning import comparisons


def plan(*texts):
    sources = [ex.Source(id=i,slide=i,text=t) for i,t in enumerate(texts,1)]
    return ex.Exam(title="Penelitian",adaptive=True,candidates=sources,
                   context_slides=sources,current=None,history=[],manuscript="",
                   probe_allowed=False,more=False)


def live(e, question, answer, stats):
    src = e.candidates[0]
    return e.model_copy(update=dict(current=src,candidates=e.candidates[1:],
        history=[ex.Turn(source=src.id,question=question,answer=answer)],
        probe_allowed=True,reserves=[ex.Card(**c) for c in stats.get("reserves",[])],
        prepared=[ex.Card(**c) for c in stats.get("bank",[])]))


VAGUE = "Saya belum tahu, Pak."
TRANSIT = "Pengaruh sterilisasi terhadap headway pada jam sibuk dan sore hari."
FORECAST = "Model memprediksi jumlah pengunjung per minggu menggunakan data historis."
CASES = {
    "confounder": TRANSIT,
    "forecast": FORECAST,
    "reference": "Whisper dan LSTM dibandingkan untuk transkripsi suara.",
    "ablation": "Model CART memakai fitur usia dan pendapatan sebagai prediktor.",
    "temporal_order": "Churn dikaitkan dengan DWE (Total Days With Event current month).",
}


class Reasoning(unittest.IsolatedAsyncioTestCase):
    def test_no_combining_unrelated_slides(self):
        for text in ["Laporan jam sibuk pagi.","Intervensi pada sektor transportasi.",
                     "Durasi presentasi.", "Whisper untuk asisten digital.",
                     "Prediksi jumlah pengunjung.", "DWE dan churn."]:
            self.assertFalse(list(comparisons(text)))

    def test_reject_untraceable_premises(self):
        for text,question,reason in [
            (TRANSIT,"Apa dampak beban kerja setara terhadap headway?","instruction_echo"),
            (CASES["reference"],"Apa dampak jika arsitektur LSTM tidak sesuai dengan isi audio?","incompatible_comparison"),
            (CASES["temporal_order"],"Apa dampak durasi minimal DWE terhadap churn?","unsupported_measurement"),
            (CASES["temporal_order"],"Apa dampak DWE bulan sebelumnya terhadap churn?","unsupported_period")]:
            with self.subTest(reason=reason),self.assertRaisesRegex(ValueError,reason):
                ex.grounded(plan(text),ex.Card(source=1,question=question))

    def test_supported_premise_is_legal(self):
        ex.grounded(plan("Uji latensi dengan beban kerja setara."),
                    ex.Card(source=1,question="Bagaimana Anda mengukur latensi dengan beban kerja setara?"))

    async def test_repair_reaches_real_route(self):
        for kind,text in CASES.items():
            e = plan(text)
            with self.subTest(kind=kind),patch.object(ex,"generate",return_value={"cards":[]}) as gen:
                stats = {}
                lead = await ex.decide(e,stats)
                self.assertEqual(stats["reasoning_pairs"],{"1":kind})
                self.assertFalse(stats["verbatim_pair"])
                self.assertEqual(stats["lead_origin"],"rule")
                self.assertTrue(stats["lead_ready"])
                route = {}
                probe = await ex.decide(live(e,lead.question,VAGUE,stats),route)
                self.assertEqual((probe.action,probe.source),("probe",1))
                self.assertEqual(route["decision_origin"],"validated_reserve")
                self.assertTrue(ex.deepens(lead.question,probe.question))
                gen.assert_awaited_once()

    async def test_keep_good_model_pair(self):
        e = plan(TRANSIT)
        pair = dict(question="Jika jam sibuk berubah, bagaimana Anda menguji dampak sterilisasi terhadap headway?",
                    followup="Bukti apa yang membedakan pengaruh sterilisasi dari perubahan jadwal bus?")
        with patch.object(ex,"generate",return_value={"cards":[pair]}):
            stats = {}
            lead = await ex.decide(e,stats)
        self.assertEqual(lead.question,pair["question"])
        self.assertTrue(stats["verbatim_pair"])

    async def test_missing_reserve_uses_bank(self):
        e = plan("Pemetaan habitat satwa berdasarkan pola pergerakan.",TRANSIT)
        question = "Bagaimana Anda menguji keandalan pemetaan habitat satwa?"
        second = next(comparisons(TRANSIT))[1]
        with patch.object(ex,"generate",side_effect=AssertionError):
            stats = {}
            answer = await ex.decide(live(e,question,VAGUE,dict(bank=[dict(source=2,question=second)])),stats)
            self.assertEqual((answer.action,answer.source),("ask",2))
            self.assertEqual(stats["reserve_miss"],"missing_evidence")

    async def test_missing_reserve_exhausted(self):
        e = plan("Pemetaan habitat satwa berdasarkan pola pergerakan.")
        with patch.object(ex,"generate",side_effect=AssertionError):
            answer = await ex.decide(live(e,"Bagaimana Anda menguji pemetaan habitat satwa?",VAGUE,{}),{})
            self.assertEqual(answer.action,"finish")

    async def test_wrong_topic_does_not_trigger_reserve(self):
        e = plan(TRANSIT,FORECAST)
        lead = next(comparisons(TRANSIT))[1]
        wrong = next(comparisons(FORECAST))[2]
        with patch.object(ex,"generate",side_effect=AssertionError):
            reply = await ex.decide(live(e,lead,VAGUE,dict(reserves=[dict(source=1,question=wrong)])),{})
            self.assertEqual((reply.action,reply.source),("ask",2))

    async def test_same_question_different_evidence(self):
        e = plan(TRANSIT)
        question = next(comparisons(TRANSIT))[1]
        answers = [
            ("Saya pakai rata-rata headway.", "dispersion", "ekstrem"),
            ("Headway sebelum dan sesudah sterilisasi saya bandingkan.", "control", "tren waktu"),
        ]
        for answer,gap,phrase in answers:
            with self.subTest(answer=answer),patch.object(ex,"generate",side_effect=AssertionError):
                stats = {}
                d = await ex.decide(live(e,question,answer,{}),stats)
                self.assertEqual(d.action,"probe")
                self.assertEqual(stats["answer_gap"],gap)
                self.assertIn(phrase,d.question)

    def test_no_assumption_on_denial_or_already_covered(self):
        from app.reasoning import answer_checks
        lead = next(comparisons(TRANSIT))[1]
        for answer in ["Saya tidak memakai rata-rata headway.",
                       "Saya memakai rata-rata headway dan melihat persentil.",
                       "Headway diamati. Rata-rata untuk ongkos.",
                       "Saya menguji rata-rata akurasi."]:
            self.assertFalse(list(answer_checks(TRANSIT,lead,answer)))

    async def test_no_repeated_challenge_on_second_turn(self):
        e = plan(TRANSIT)
        _,lead,probe = next(comparisons(TRANSIT))
        session = live(e,lead,VAGUE,{})
        session.history.append(ex.Turn(source=1,question=probe,answer="Saya pakai rata-rata headway."))
        with patch.object(ex,"generate",side_effect=AssertionError):
            d = await ex.decide(session,{})
            self.assertEqual(d.action,"finish")

    async def test_split_is_checked_only_on_training_material(self):
        e = plan("Akurasi klasifikasi dilaporkan pada data latih dan data uji.")
        q = "Bagaimana Anda mengukur akurasi jika komposisi kelas berubah?"
        a = "Untuk akurasi kami membagi data secara acak."
        with patch.object(ex,"generate",side_effect=AssertionError):
            stats = {}
            d = await ex.decide(live(e,q,a,{}),stats)
            self.assertEqual(stats["answer_gap"],"leakage")
            self.assertIn("kebocoran",d.question)
        from app.reasoning import answer_checks
        self.assertFalse(list(answer_checks("Akurasi pembacaan sensor.",q,a)))

    async def test_second_topic_not_repeated_after_advance(self):
        e = plan(TRANSIT,FORECAST)
        q = next(comparisons(TRANSIT))[1]
        with patch.object(ex,"generate",side_effect=AssertionError):
            stats = {}
            lead = await ex.decide(live(e,q,VAGUE,{}),stats)
            self.assertEqual(lead.source,2)
            self.assertEqual(stats["reserves"][0]["source"],2)
            follow = live(plan(FORECAST),lead.question,VAGUE,{})
            follow.current = e.candidates[1]
            follow.context_slides = e.context_slides
            follow.history = [ex.Turn(source=1,question=q,answer=VAGUE),
                              ex.Turn(source=2,question=lead.question,answer=VAGUE)]
            follow.reserves = [ex.Card(**c) for c in stats["reserves"]]
            probe = await ex.decide(follow,{})
            self.assertEqual((probe.action,probe.source),("probe",2))

    def test_each_comparison_is_reachable(self):
        texts = [*CASES.values(), TRANSIT+" Pagi hari.", "Prediktor CART meliputi genre dan durasi.",
                 "Churn dan sleeper mengikuti DWE serta DWG current month."]
        for text in texts:
            e = plan(text)
            for kind,q,p in comparisons(text):
                with self.subTest(kind=kind,q=q):
                    lead = ex.grounded(e,ex.Card(source=1,question=q))
                    stats = {"reserves":[]}
                    self.assertTrue(ex.prepare_probe(e,lead,p,stats),stats)

    def test_rotate_without_keeping_student_data(self):
        from app.reasoning import variants
        offsets = {}
        first = next(variants(TRANSIT,offsets))
        self.assertEqual(first,next(variants(TRANSIT,offsets)))
        self.assertNotEqual(first,next(variants(TRANSIT,{})))
        self.assertEqual(set(offsets),{"confounder"})
