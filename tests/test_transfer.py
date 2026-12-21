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
            self.assertTrue(stats["verbatim_opening"])
            self.assertTrue(stats["verbatim_pair"])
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
            self.assertFalse(stats["verbatim_opening"])
            self.assertFalse(stats["verbatim_pair"])
            self.assertTrue(stats["method_rejections"])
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

    def test_retrieval_kept_and_numeric_plan_untouched(self):
        source=ex.Source(id=1,slide=1,text="Durasi layanan diukur pada akhir pekan.")
        schema=ex.output_schema(count=1,paired=True)
        topic=dict(report="Layanan berhenti pukul lima.",support="Lokasi berbeda.")
        self.assertIsNone(ex.method_plan([source],[dict(topic,facts=["x"])],schema))
        self.assertEqual(schema,ex.output_schema(count=1,paired=True))
        item,=ex.method_plan([source],[topic],schema)
        self.assertEqual(item,dict(topic,claim=source.text,objek="durasi layanan",fokus="keterwakilan sampel",
                                   pembanding="observasi di luar sampel awal"))

    def test_action_match_alone_cannot_pass_delivery_check(self):
        from review_0913 import compare, failures
        plan=dict(case="A",status="valid",expected="ask",live=False,ms=100,
                  decision=dict(action="ask",source=1,question="Bagaimana Anda menguji?"),
                  stats=dict(verbatim_pair=True,reserves=[dict(source=1,question="Bukti apa?")]))
        probe=dict(case="A/pair",status="valid",expected="probe",live=True,ms=1,
                   decision=dict(action="probe",source=1,question="Bukti apa?"),
                   stats=dict(attempts=0,decision_origin="validated_reserve"))
        report=dict(model="qwen",rows=[plan,probe])
        self.assertFalse(failures(compare(report,report,["A"]),["A"]))
        for change in [dict(decision=dict(probe["decision"],source=2)),
                       dict(decision=dict(probe["decision"],question="Bukti lain?")),
                       dict(stats=dict(probe["stats"],attempts=1))]:
            after=dict(report,rows=[plan,dict(probe,**change)])
            self.assertEqual(failures(compare(report,after,["A"]),["A"]),["A/pair"])

    def test_reject_echo_and_loaded_rebuttal(self):
        with self.assertRaises(ValueError):
            ex.method_guard("Bagaimana Anda menguji kritis waktu tunggu penumpang?")
        for q in ["Bagaimana Anda menguji potensi bias atau membedakan pengaruh faktor lain dalam prosedur menghitung penghematan listrik?",
                  "Data pembanding apa dari catatan asli yang diperlukan untuk mengoreksi penghematan listrik?",
                  "Bagaimana Anda menguji claim penghematan listrik?",
                  "Bagaimana Anda menguji sumber data atau indikator konkret untuk penelitian?",
                  "Bukti apa yang bisa membantah bahwa kedua penerjemah menggunakan pedoman yang berbeda?"]:
            with self.assertRaises(ValueError):
                ex.method_guard(q)
        ex.method_guard("Bagaimana Anda mengukur konsistensi antarpenilai sebelum mereka berdiskusi?")

    async def test_complete_model_pair_precedes_repaired_probe(self):
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate([
            "Kekuatan sambungan kayu diukur dengan uji tarik.",
            "Perubahan bentuk balok dipantau setelah pemanasan.",
            "Retakan permukaan dihitung melalui pengamatan visual."],1)]
        exam=ex.Exam(title="Struktur",adaptive=True,current=None,candidates=sources,
            context_slides=sources,history=[],probe_allowed=False,more=False,manuscript="")
        async def generate(exam,stats,system,data,schema,budget):
            cards=[]
            for t in data["topics"]:
                obj=t["objek"]
                if obj=="kekuatan sambungan kayu":
                    q="Bagaimana Anda mengukur kekuatan sambungan kayu jika arah beban berubah?"
                    probe=q
                else:
                    q=f"Bagaimana Anda menguji keandalan pengukuran {obj}?"
                    probe=f"Indikator apa yang menunjukkan kesalahan sistematis pada {obj}?"
                cards.append(dict(question=q,followup=probe))
            return dict(cards=cards)
        with patch.object(ex,"generate",side_effect=generate) as model:
            stats={}
            lead=await ex.decide(exam,stats)
            self.assertIn(1,stats["method_probes"])
            self.assertNotEqual(lead.source,1)
            self.assertTrue(stats["verbatim_pair"])
            self.assertEqual(stats["reserve_origins"]["1"],"rule")
            model.assert_awaited_once()

    async def test_example_leak_dropped_before_ranking(self):
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(NEW["Energi"],1)]
        exam=ex.Exam(title="Energi",adaptive=True,current=None,candidates=sources,
            context_slides=sources,history=[],probe_allowed=False,more=False,manuscript="")
        async def generate(exam,stats,system,data,schema,budget):
            return dict(cards=[dict(question=f'Bagaimana Anda mengukur {t["objek"]} jika timbangan rusak?',
                                    followup="Data pembanding apa yang mengoreksi berat paket?")
                               for t in data["topics"]])
        with patch.object(ex,"generate",side_effect=generate):
            stats={}
            lead=await ex.decide(exam,stats)
            self.assertIn("example_echo",stats["rejections"])
            self.assertFalse(stats["verbatim_pair"])
            for card in [lead.model_dump(),*stats["bank"],*stats["reserves"]]:
                self.assertNotRegex(card["question"],"berat paket|timbangan")

    def test_comparison_requires_distinct_sides(self):
        with self.assertRaisesRegex(ValueError,"circular_comparison"):
            ex.method_guard("Bagaimana Anda membedakan penghematan listrik dari penghematan listrik yang sebenarnya?")
        ex.method_guard("Bagaimana Anda membedakan penghematan listrik dari dampak berkurangnya jam operasional?")
        ex.method_guard("Bagaimana Anda membedakan suhu sebelum dan suhu sesudah perlakuan?")

    def test_probe_needs_substantive_delta(self):
        q="Bagaimana Anda menguji batas antarkategori kesalahan terjemahan?"
        with self.assertRaisesRegex(ValueError,"no_new_evidence"):
            ex.method_delta(q,"Data pembanding apa yang membedakan antarkategori kesalahan terjemahan?")
        ex.method_delta(q,"Indikator apa yang mengukur kesepakatan penilai atas kesalahan terjemahan?")

    async def test_isolated_recovery_keeps_validated_backup_on_failure(self):
        src=ex.Source(id=1,slide=1,text="Durasi layanan diukur pada akhir pekan.")
        exam=ex.Exam(title="Layanan",adaptive=True,current=None,candidates=[src],
            context_slides=[src],history=[],probe_allowed=False,more=False,manuscript="")
        lead=ex.Card(source=1,question="Bagaimana Anda mengukur durasi layanan jika antrean berubah?")
        q="Data pembanding apa dari observasi di luar sampel awal yang dapat menguji durasi layanan?"
        for reply,remaining,expected in [
            (dict(action="probe",question=q),6,"accepted"),
            (dict(action="probe",question=q),1,None),
            (dict(action="probe",question=lead.question),6,"no_new_evidence"),
            (dict(action="probe",question="Bukti apa yang memvalidasi durasi layanan melalui video?"),6,"missing_comparison"),
            (None,6,"TimeoutError")]:
            backups={1:"backup"}
            raw={1:(lead.question,None)}
            stats={"method_probes":[1]}
            with patch.object(ex,"generate",return_value=reply,side_effect=None if reply else TimeoutError) as generate:
                await ex.recover_method_probe(exam,lead,src,backups,raw,stats,remaining)
                self.assertEqual(generate.await_count,int(remaining>=2))
                self.assertEqual(stats.get("probe_recovery"),expected)
                self.assertEqual(backups[1],q if expected=="accepted" else "backup")
                self.assertEqual(raw[1][1],q if expected=="accepted" else None)
                self.assertEqual(stats["method_probes"],[] if expected=="accepted" else [1])

    async def test_normal_planning_never_spends_recovery_budget(self):
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(NEW["Energi"],1)]
        exam=ex.Exam(title="Energi",adaptive=True,current=None,candidates=sources,
            context_slides=sources,history=[],probe_allowed=False,more=False,manuscript="")
        async def generate(exam,stats,system,data,schema,budget):
            stats.update(attempts=1,decision_origin="model")
            return dict(cards=[dict(question=f'Bagaimana Anda mengukur {t["objek"]} jika jam operasional berubah?',
                                    followup="Bukti apa?") for t in data["topics"]])
        with patch.object(ex,"generate",side_effect=generate) as model, patch.object(ex,"recover_method_probe") as retry:
            stats={}
            await ex.decide(exam,stats)
            self.assertTrue(stats["method_probes"])
            self.assertTrue(stats["lead_ready"])
            retry.assert_not_awaited()
            model.assert_awaited_once()
