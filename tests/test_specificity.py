from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from app import academic, examiner as ex
from benchmark_0913 import DECKS_13


class Specificity(IsolatedAsyncioTestCase):
    def test_filler_is_not_an_academic_contrast(self):
        source = DECKS_13["SER"][1]
        for q in ["Bagaimana Anda membedakan penutur dalam penelitian ini?",
                  "Bagaimana Anda memverifikasi penutur tersebut?",
                  "Bagaimana Anda mengukur penutur dengan tepat?"]:
            self.assertLess(academic.challenge(q,source),4)
        self.assertGreaterEqual(academic.challenge(
            "Bagaimana Anda mengukur generalisasi penutur jika dialek berubah?",source),4)

    def test_generic_speaker_uses_only_explicit_split(self):
        question = "Bagaimana Anda membedakan penutur dalam penelitian ini?"
        source = ex.Source(id=2,slide=2,text=DECKS_13["SER"][1])
        result = list(academic.sharpen(question,source,[]))
        self.assertEqual(result[0][1],2)
        self.assertIn("data latih",result[0][0])
        self.assertIn("data uji",result[0][0])
        source.text = "Rekaman disumbangkan oleh beberapa penutur."
        self.assertFalse(list(academic.sharpen(question,source,[])))

    def test_no_scenario_for_partial_match(self):
        for text in ["Nomor pengajuan dicatat.", "Penutur berasal dari berbagai wilayah.",
                     "Sensor curah hujan dikalibrasi.", "Aksesori memiliki peran dekoratif."]:
            self.assertEqual(academic.scenario(text),"")
        self.assertTrue(academic.scenario(DECKS_13["SER"][1]))

    def test_transaction_needs_both_states(self):
        q = "Bagaimana Anda menguji nomor unik?"
        s = ex.Source(id=3,slide=3,text="Nomor unik disimpan saat commit. Rollback bila gagal. Pesanan bisa dibatalkan.")
        self.assertTrue(list(academic.sharpen(q,s,[])))
        for term in ["commit","rollback","dibatalkan"]:
            source=s.model_copy(update={"text":s.text.lower().replace(term,"")})
            self.assertFalse(list(academic.sharpen(q,source,[])))

    async def test_generic_pair_cannot_hide_stronger_validated_lead(self):
        sources = [ex.Source(id=i,slide=i,text=t) for i,t in enumerate(DECKS_13["SER"],1)]
        exam = ex.Exam(title="SER",adaptive=True,candidates=sources,context_slides=sources,
            history=[],current=None,probe_allowed=False,more=False,manuscript="")
        generic = "Bagaimana Anda membedakan penutur dalam penelitian ini?"
        specific = "Jika latensi meningkat, bagaimana Anda membedakan waktu pemrosesan dari keterlambatan tampilan prediksi?"
        async def fake(exam,stats,system,data,schema,budget):
            result={}
            for t in data["topics"]:
                if t["claim"].startswith("Penutur"):
                    result[t["id"]]=dict(question=generic,followup="Bukti apa yang menunjukkan pemisahan identitas penutur saat evaluasi?")
                if t["claim"].startswith("Latensi"):
                    result[t["id"]]=dict(question=specific)
            return result
        with patch.object(ex,"generate",side_effect=fake) as model:
            stats={}
            lead=await ex.decide(exam,stats)
        self.assertEqual(lead.question,specific)
        self.assertTrue(stats["lead_ready"])
        self.assertFalse(stats["verbatim_pair"])
        self.assertNotIn(generic,[card["question"] for card in stats["bank"]])
        model.assert_awaited_once()

    def test_reject_misaligned_units_and_unmeasured_results(self):
        src=ex.Source(id=1,slide=1,text="Penghematan listrik dihitung dari selisih konsumsi bulanan.")
        for q,code in [
            ("Bagaimana Anda membedakan penghematan listrik dari periode setelah penggantian lampu?", "incompatible_comparison"),
            ("Jika dialek berbeda, bagaimana skor Macro F1?", "hypothetical_score"),
            ("Bukti apa yang memvalidasi penghematan listrik dihitung dari selisih konsumsi?", "malformed_question")]:
            with self.assertRaisesRegex(ValueError,code):
                academic.check(q.lower(),src,{})
        for q in ["Bagaimana Anda membedakan konsumsi listrik saat libur dari konsumsi pada hari kerja?",
                  "Jika dialek berbeda, bagaimana Anda mengukur perubahan Macro F1?",
                  "Bukti apa yang memvalidasi penghematan listrik yang dihitung dari konsumsi bulanan?"]:
            academic.check(q.lower(),src,{})

    def test_observation_is_not_a_device_failure(self):
        src=ex.Source(id=1,slide=1,text=DECKS_13["Banjir"][0])
        topics=[academic.brief(src,src.text,dict(angle="failure",task="Uji kegagalan."))]
        briefs,_=ex.mixed_plan(topics)
        self.assertIn("elevasi",briefs[0]["andaikan"])
        self.assertNotIn("kegagalan",briefs[0]["tujuan"])
        with self.assertRaisesRegex(ValueError,"variable_as_device"):
            academic.check("jika curah hujan sama, apakah kegagalan elevasi berbeda memengaruhi risiko banjir?",src,{})
        academic.check("bagaimana anda mengukur dampak kegagalan sensor curah hujan?",src,{})
