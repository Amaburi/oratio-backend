import unittest
from types import SimpleNamespace
from app.examiner import check_claims
from benchmark_ppt import replay_questions


class Regression(unittest.TestCase):
    def test_no_invented_references(self):
        src = SimpleNamespace(text="Uji rollback pada 12 kasus")
        for text in ("file slide nomor 39", "slide ke-39", "tabel 3.12", "hlm. 42",
                     "gambar 7", "bab iv", "99 kasus", "akurasi 98%"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                check_claims(text,src)
        check_claims("bagaimana anda menguji rollback pada 12 kasus?",src)
        check_claims("bagaimana anda membedakan dua nomor dokumen?",src)

    def test_replay(self):
        slides=[{"slide":2},{"slide":3}]
        row=dict(case="ppt",stage="route",slides=[2],input_question="Apa kelemahan pengujian ini?")
        self.assertEqual(replay_questions([row,row],slides)[0].source,3)
        with self.assertRaises(ValueError):
            replay_questions([row,dict(row,input_question="Apakah ada bukti lain?")],slides)
        with self.assertRaises(ValueError):
            replay_questions([],slides)

    def test_only_installed_local_models_are_used(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch,MagicMock
        import os
        import compare_local_ppt as compare
        from app import examiner
        seen=[]
        original=examiner.LOCAL
        async def run(*args,**kwargs):
            seen.append((examiner.LOCAL,kwargs["replay"],kwargs["auto_only"]))
            return []
        args=SimpleNamespace(slides="s",report="r",rounds=1,replay="old.json")
        inventory={"qwen2.5:3b":{},"qwen3:4b":{},"gemma3:4b":{"remote_model":"cloud"}}
        client=MagicMock()
        with TemporaryDirectory() as tmp, patch.object(compare,"inventory",return_value=inventory), patch("httpx.Client",return_value=client), patch("builtins.print"):
            old=os.getcwd()
            try:
                os.chdir(tmp)
                compare.compare(args,run)
                self.assertEqual(len(list(Path(tmp).glob("oratio-compare*.json"))),1)
            finally:
                os.chdir(old)
        self.assertEqual(seen,[("qwen2.5:3b","old.json",True),("qwen3:4b","old.json",True)])
        self.assertEqual(examiner.LOCAL,original)
