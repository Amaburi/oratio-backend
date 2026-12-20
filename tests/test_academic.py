import unittest
from app import academic
from app.examiner import Exam, Source, Card, grounded

class Academic(unittest.TestCase):
    def setUp(self):
        self.a = Source(id=13,slide=13,text="Pengujian otomatis 551 kasus uji lulus dengan pass rate 100%")
        self.b = Source(id=14,slide=14,text="Coverage frontend statement 8,98% dan branch 73,41%. Coverage backend belum tersedia.")
        self.exam = Exam(adaptive=True,title="KP",current=None,candidates=[self.a],history=[],
                         context_slides=[self.b],manuscript="",probe_allowed=False,more=False)

    def ask(self, question):
        return grounded(self.exam,Card(source=self.a.id,question=question))

    def test_gap(self):
        q = "Meski 551 kasus uji lulus, apa risiko yang belum terukur jika statement coverage frontend hanya 8,98%?"
        self.assertEqual(self.ask(q).source,13)
        with self.assertRaisesRegex(ValueError,"unsupported_measurement"):
            self.ask(q.replace("8,98","8,97"))
        self.exam.context_slides=[]
        with self.assertRaisesRegex(ValueError,"unsupported_measurement"):
            self.ask(q)

    def test_scope(self):
        with self.assertRaisesRegex(ValueError,"scope_mismatch"):
            self.ask("Meski 551 kasus uji lulus, apa risiko jika coverage backend hanya 8,98%?")

    def test_lookup(self):
        with self.assertRaisesRegex(ValueError,"direct_lookup"):
            self.ask("Apakah pengujian otomatis mencapai pass rate 100%?")

    def test_roles(self):
        self.a.text = "Frontend Tailwind CSS dan pembuatan PDF di browser"
        self.b.text = "Template React dirender melalui html2canvas dan jsPDF untuk PDF"
        self.assertEqual(academic.frame(self.exam,self.a)["angle"],"roles")
        with self.assertRaisesRegex(ValueError,"technology_role"):
            self.ask("Apakah sistem menggunakan teknologi Tailwind CSS untuk menghasilkan dokumen PDF secara langsung dari browser?")
        self.ask("Bagaimana membedakan kegagalan tampilan Tailwind CSS dari kesalahan ekspor PDF oleh jsPDF?")

    def test_alternative(self):
        self.a.text = "Metode klasifikasi HuBERT untuk pengenalan emosi"
        self.b.text = "Baseline pembanding menggunakan MFCC"
        self.assertEqual(academic.frame(self.exam,self.a)["angle"],"method")
        self.ask("Mengapa memilih HuBERT dibanding MFCC jika latensi menjadi batas utama?")

    def test_limits(self):
        self.a.text = "Akurasi klasifikasi emosi mencapai 72%"
        self.b.text = "Pembicara data uji dipisahkan"
        self.assertEqual(academic.frame(self.exam,self.a)["angle"],"limits")

    def test_failure(self):
        self.a.text = "Penomoran dokumen secara transaksional"
        self.b.text = "Pengajuan dokumen bersamaan"
        self.assertEqual(academic.frame(self.exam,self.a)["angle"],"failure")
        self.ask("Bagaimana mencegah duplikasi penomoran dokumen jika transaksi gagal?")

    def test_no_incidental_pdf(self):
        self.a.text = "Pengujian kontrol akses dokumen dan keluaran PDF"
        self.b.text = "Template React dan jsPDF untuk ekspor PDF"
        link = academic.frame(self.exam,self.a)
        self.assertNotEqual(link["angle"],"roles")
        item = academic.brief(self.a,self.a.text,link,"Analisis konsumsi bahan bakar")
        self.assertEqual(item["goal"]["kind"],"authorization")
        self.assertNotIn("report",item)

    def test_mixed_render(self):
        self.a.text = "Impor Excel dan auto-generate PDF. approval Template React html2canvas jsPDF"
        self.b.text = "Frontend PDF generation di browser dengan Tailwind"
        item = academic.brief(self.a,"Impor Excel",academic.frame(self.exam,self.a))
        self.assertEqual(item["goal"]["kind"],"render")
        self.assertIn("html2canvas",item["claim"])
        self.assertIn("Tailwind",item["support"])

    def test_repair_and_origin(self):
        import asyncio
        from unittest.mock import patch
        from app.examiner import decide
        calls = []
        async def model(exam,stats,prompt,data,schema,budget):
            calls.append(data)
            stats["attempts"]=len(calls)
            stats["decision_origin"]="model"
            q = ("Apakah 551 kasus uji lulus?" if len(calls)==1 else
                 "Risiko apa yang tersisa meski 551 kasus uji lulus jika statement coverage frontend hanya 8,98%?")
            return {"cards":[{"question":q}]}
        stats={}
        with patch("app.examiner.generate",model):
            result=asyncio.run(decide(self.exam,stats))
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[1]["topics"][0]["goal"]["kind"],"coverage")
        self.assertEqual(stats["repair_reason"],"direct_lookup")
        self.assertEqual(stats["decision_origin"],"model")
        self.assertEqual(result.source,13)

    def test_opening_constraint(self):
        import re
        from app.examiner import output_schema
        spec=output_schema(["probe"])["properties"]["question"]
        self.assertTrue(re.fullmatch(spec["pattern"],"Bukti apa yang mendukung klaim tersebut?"))
        self.assertFalse(re.fullmatch(spec["pattern"],"Apakah angka ini benar?"))
        self.assertNotIn("pattern",output_schema(["finish"])["properties"]["question"])
