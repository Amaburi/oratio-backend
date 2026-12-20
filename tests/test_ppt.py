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
