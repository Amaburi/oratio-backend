from tempfile import TemporaryDirectory
from unittest import TestCase
from pathlib import Path
from zipfile import ZipFile
from benchmark_ppt import extract


class Slides(TestCase):
    def test_order_and_skip(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"demo.pptx"
            with ZipFile(path,"w") as z:
                z.writestr("ppt/presentation.xml", '<p xmlns:r="urn:test"><sldId r:id="b"/><sldId r:id="a"/></p>')
                z.writestr("ppt/_rels/presentation.xml.rels", '<rels><r Id="a" Target="slides/slide1.xml"/><r Id="b" Target="/ppt/slides/slide2.xml"/></rels>')
                z.writestr("ppt/slides/slide2.xml", "<s><t>Agenda</t></s>")
                z.writestr("ppt/slides/slide1.xml", "<s><t>Pengukuran latensi</t><t>pada setiap perangkat pengguna.</t></s>")
            self.assertEqual(extract(path), [dict(id=2,slide=2,text="Pengukuran latensi pada setiap perangkat pengguna.")])

    def test_controls_are_separate(self):
        import asyncio, json, os
        from unittest.mock import patch
        from types import SimpleNamespace
        from benchmark_ppt import run
        requests = []
        async def respond(exam, stats):
            requests.append(exam)
            return SimpleNamespace(action="probe" if exam.history else "ask",
                question="Bagaimana Anda menguji nomor dokumen unik?", source=1)
        with TemporaryDirectory() as folder, patch("benchmark_ppt.extract",return_value=[
                dict(id=1,slide=1,text="Nomor dokumen unik untuk pengajuan.")]), patch(
                "benchmark_ppt.decide",side_effect=respond), patch("builtins.print"):
            old = os.getcwd()
            try:
                os.chdir(folder)
                asyncio.run(run(Path("Dokumen_ERP.pptx")))
                rows=json.loads(next(Path(folder).glob("*.json")).read_text())
            finally:
                os.chdir(old)
        self.assertEqual(requests[0].title,"Dokumen ERP")
        self.assertEqual(len(set(r.history[-1].answer for r in requests[2:])),4)
        self.assertFalse(rows[3]["action_matches"])
        self.assertEqual([r["case"] for r in rows[:2]],["ppt","ppt"])

    def test_paired_rounds_despite_failed_plan(self):
        import asyncio, json, os
        from unittest.mock import patch
        from types import SimpleNamespace
        from benchmark_ppt import run
        async def respond(exam, stats):
            if not exam.history and exam.retrieval == "none":
                raise ValueError("empty_plan")
            return SimpleNamespace(action="probe" if exam.history else "ask",
                question="Bagaimana Anda menguji nomor dokumen unik?", source=1)
        with TemporaryDirectory() as folder, patch("benchmark_ppt.extract",return_value=[
                dict(id=1,slide=1,text="Nomor dokumen unik untuk pengajuan.")]), patch(
                "benchmark_ppt.decide",side_effect=respond), patch("builtins.print"), patch(
                "benchmark_ppt.read_report",return_value=[1]), patch("benchmark_ppt.shortlist",return_value=[]), patch("app.rag.embed"):
            old = os.getcwd()
            try:
                os.chdir(folder)
                asyncio.run(run(Path("Dokumen_ERP.pptx"),Path("report.pdf"),2))
                rows=json.loads(next(Path(folder).glob("*.json")).read_text())
            finally:
                os.chdir(old)
        probes = [r for r in rows if r["case"]=="ppt" and "input_question" in r]
        self.assertEqual(len(probes),8)
        self.assertEqual(len({r["input_question"] for r in probes}),1)
        self.assertEqual({r["requested"] for r in probes},{"none","bm25","hybrid","auto"})

    def test_identity_footer_and_split_runs(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"demo.pptx"
            with ZipFile(path,"w") as z:
                z.writestr("ppt/presentation.xml", '<p xmlns:r="urn:test"><sldId r:id="a"/><sldId r:id="b"/></p>')
                z.writestr("ppt/_rels/presentation.xml.rels", '<rels><r Id="a" Target="slides/slide1.xml"/><r Id="b" Target="slides/slide2.xml"/></rels>')
                footer = "<p><t>KERJA PRAKTIK / Nama / </t><t>123456789012</t></p>"
                z.writestr("ppt/slides/slide1.xml", "<s><p><t>Peng</t><t>ujian transaksi dan nomor dokumen unik.</t></p>"+footer+"</s>")
                z.writestr("ppt/slides/slide2.xml", "<s><p><t>Presentasi</t></p><p><t>Terima kasih.</t></p>"+footer+"</s>")
            self.assertEqual(extract(path),[dict(id=1,slide=1,text="Pengujian transaksi dan nomor dokumen unik.")])

    def test_auto_only_switches_to_transfer_without_report(self):
        import asyncio
        from unittest.mock import patch
        from types import SimpleNamespace
        from benchmark_ppt import run
        from app.examiner import Passage
        seen = []
        async def respond(exam, stats):
            seen.append((exam.retrieval, bool(exam.rag_session), bool(exam.passages)))
            return SimpleNamespace(action="probe" if exam.history else "ask",
                question="Bagaimana Anda menguji nomor dokumen unik?", source=1)
        with patch("benchmark_ppt.extract",return_value=[
                dict(id=1,slide=1,text="Nomor dokumen unik untuk pengajuan.")]), patch(
                "benchmark_ppt.decide",side_effect=respond), patch("builtins.print"), patch(
                "benchmark_ppt.read_report",return_value=[Passage(page=1,text="Nomor unik")]), patch(
                "app.rag.embed"), patch.object(Path,"write_text"):
            rows=asyncio.run(run(Path("ERP.pptx"),Path("report.pdf"),2,transfer=True,auto_only=True))
        self.assertEqual(seen, ([("auto",True,True)]*6+[("none",False,False)]*5)*2)
        self.assertEqual(len(rows),22)
