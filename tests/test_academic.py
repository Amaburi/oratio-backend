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
