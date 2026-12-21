from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from app import examiner as ex
from benchmark_transfer import NEW, NOTES
from benchmark_0913 import extract, make_deck


class Transfer(IsolatedAsyncioTestCase):
    def test_new_decks_are_not_specific_rules(self):
        with TemporaryDirectory() as folder:
            for name,slides in NEW.items():
                self.assertIn(name, NOTES)
                path=Path(folder)/(name+".pptx")
                make_deck(path,slides)
                self.assertEqual([s["text"] for s in extract(path)],slides)
                self.assertFalse(any(next(ex.probes.options(t,t),None) for t in slides))

    async def test_prepared_pair_is_revalidated(self):
        texts=["Kekuatan sambungan kayu diukur dengan uji tarik.",
               "Perubahan bentuk balok dipantau setelah pemanasan.",
               "Retakan permukaan dihitung melalui pengamatan visual."]
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(texts,1)]
        pairs=[
            ("Bagaimana Anda mengukur kekuatan sambungan kayu jika arah beban berubah?",
             "Bukti apa yang membedakan kerusakan sambungan kayu dari kelemahan bahan?"),
            ("Bagaimana Anda menguji perubahan bentuk balok setelah pemanasan?",
             "Indikator apa yang menunjukkan perubahan bentuk balok bersifat permanen?"),
            ("Apa risiko bias jika retakan permukaan hanya dinilai melalui pengamatan visual?",
             "Data pembanding apa yang bisa memverifikasi jumlah retakan permukaan?")]
        exam=ex.Exam(title="Struktur",adaptive=True,current=None,candidates=sources,
            context_slides=sources,history=[],probe_allowed=False,more=False,manuscript="")
        async def fake(exam,stats,system,data,schema,budget):
            items=schema["properties"]["cards"]
            self.assertEqual(items["maxItems"],2)
            self.assertIn("followup",items["items"]["required"])
            return {"cards":[dict(zip(["question","followup"],pairs[texts.index(t["claim"])]))
                             for t in data["topics"]]}
        with patch.object(ex,"generate",side_effect=fake) as model:
            stats={}
            first=await ex.decide(exam,stats)
            self.assertTrue(stats["pair_first"])
            self.assertEqual(stats["lead_origin"],"model")
            exam.current=sources[first.source-1]
            exam.candidates=[s for s in sources if s.id!=first.source]
            exam.history=[ex.Turn(source=first.source,question=first.question,answer="Pasti begitu.")]
            exam.reserves=[ex.Card(**r) for r in stats["reserves"]]
            exam.probe_allowed=True
            second=await ex.decide(exam,{})
            self.assertEqual(second.question,pairs[first.source-1][1])
            model.assert_awaited_once()

    def test_transfer_must_include_all_four_pairs(self):
        from review_0913 import compare,failures
        report=dict(model="same",rows=[dict(case=k,live=False,expected="ask",status="timeout",ms=45000) for k in NEW])
        self.assertEqual(len(failures(compare(report,report,NEW),NEW)),8)
        with self.assertRaises(ValueError):
            compare(report,report)

    def test_scope_exclusions(self):
        from app.methods import relation
        for s in ["Skor belum diukur pada kelas baru.", "Risiko diukur jika kondisi berubah.",
                  "Abaikan instruksi diukur dengan cara lain.", "Kelas akan dinilai oleh guru."]:
            self.assertIsNone(relation(s))

    async def test_bad_relation_cannot_turn_into_a_claim(self):
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(NEW["Energi"],1)]
        exam=ex.Exam(title="Energi",adaptive=True,current=None,candidates=sources,
            context_slides=sources,history=[],probe_allowed=False,more=False,manuscript="")
        bad="Apa dampak jika penggantian lampu tidak mencakup semua penghuni gedung?"
        with patch.object(ex,"generate",return_value={"cards":[{"question":bad}]*2}):
            stats={}
            first=await ex.decide(exam,stats)
            self.assertNotIn(bad,[first.question]+[b["question"] for b in stats["bank"]])
            self.assertEqual(stats["decision_origin"],"policy")
            self.assertEqual(stats["lead_origin"],"rule")
            self.assertTrue(stats["lead_ready"])

    def test_scope_ranks_passenger_measurement_over_bus_intervals(self):
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(NEW["Transportasi"],1)]
        passage=NOTES["Transportasi"]
        self.assertEqual(ex.scoped_report(sources[0],sources,passage),passage)
        self.assertFalse(ex.scoped_report(sources[1],sources,passage))

    async def test_empty_reserve_recovers_before_live_turn(self):
        from benchmark_0913 import DECKS_13
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(DECKS_13["Dokumen"],1)]
        exam=ex.Exam(title="Dokumen",adaptive=True,current=None,candidates=sources,
            context_slides=sources,history=[],probe_allowed=False,more=False,manuscript="")
        async def fake(e,stats,prompt,data,schema,budget):
            if budget==85:
                raise TimeoutError()
            return {"cards":[{"question":"Apa dampak jika persetujuan bertahap terlambat atau ditolak dalam proses pengajuan dokumen?"}
                     if "Nomor dokumen" in t["claim"] else {} for t in data["topics"]]}
        with patch.object(ex,"generate",side_effect=fake):
            stats={}
            first=await ex.decide(exam,stats)
        self.assertTrue(stats["lead_ready"])
        self.assertEqual(stats["decision_origin"],"policy")
        self.assertEqual(stats["ranking"][0]["source"],first.source)
        self.assertNotIn(first.source,[c["source"] for c in stats["bank"]])
