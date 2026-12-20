import asyncio
import json
import unittest
from unittest.mock import patch
import httpx
from app import examiner as ex
from app import academic
from benchmark import fixture, QUESTION


class Stabilization(unittest.IsolatedAsyncioTestCase):
    async def test_real_schema_and_zero_generation_probe(self):
        exam=fixture("plan")
        exam.candidates=exam.candidates[:1]
        exam.context_slides=exam.candidates
        follow="Bukti apa yang menunjukkan nomor dokumen tetap unik ketika transaksi gagal?"
        body=dict(cards=[dict(question=QUESTION,followup=follow)])
        response=httpx.Response(200,request=httpx.Request("POST","http://localhost"),
            json=dict(message=dict(content=json.dumps(body)),eval_count=50,prompt_eval_count=300,
                      eval_duration=2000000000))
        stats={}
        with patch("httpx.AsyncClient.post",return_value=response) as post:
            d=await ex.decide(exam,stats)
            schema=post.call_args.kwargs["json"]["format"]
            self.assertIn("followup",schema["properties"]["cards"]["items"]["required"])
            self.assertEqual(stats["tokens_per_second"],25)
            self.assertEqual(stats["reserves"],[dict(source=1,question=follow)])
            live=fixture("vague")
            live.history[0].question=d.question
            live.reserves=[ex.Card(**x) for x in stats["reserves"]]
            result={}
            probe=await ex.decide(live,result)
            self.assertEqual(probe.question,follow)
            self.assertEqual(post.await_count,1)
            self.assertEqual(result["inference_ms"],0)

    async def test_partial_rank(self):
        e=fixture("vague")
        e.history[0].answer="Nomor dokumen dicatat dalam transaksi."
        e.reserves=[ex.Card(source=1,question=q) for q in [
            "Indikator apa yang menunjukkan nomor dokumen unik pada setiap pengajuan?",
            "Bukti apa yang menunjukkan nomor dokumen tetap unik ketika transaksi gagal?"]]
        with patch("app.examiner.generate",side_effect=AssertionError):
            d=await ex.decide(e,{})
            self.assertIn("transaksi",d.question)

    async def test_complete_advances(self):
        e=fixture("specific")
        e.reserves=[ex.Card(source=1,question="Bukti apa yang menunjukkan nomor dokumen tetap unik ketika transaksi gagal?")]
        with patch("app.examiner.generate",side_effect=AssertionError):
            self.assertEqual((await ex.decide(e,{})).action,"ask")

    async def test_deadline_keeps_diagnostics(self):
        stats={}
        with patch("httpx.AsyncClient.post",side_effect=asyncio.CancelledError):
            with self.assertRaises(asyncio.CancelledError):
                await ex.decide(fixture("vague"),stats)
        self.assertTrue(stats["inference_interrupted"])
        self.assertIn("inference_ms",stats)
        self.assertNotIn("tokens_per_second",stats)

    def test_guards(self):
        src=ex.Source(id=1,slide=1,text="Pengenalan emosi menggunakan HuBERT pada INESCO dievaluasi dengan Macro F1.")
        for q,reason in [
          ("Mengapa pengenalan emosi suara menggunakan HuBERT pada INESCO menghasilkan kinerja yang tidak memuaskan dalam hal Macro F1?","unsupported_result"),
          ("Apa risiko yang diuji dalam uji satu skenario kegagalan spesifik dan indikatornya?","instruction_echo")]:
            with self.assertRaisesRegex(ValueError,reason):
                academic.check_premise(q.lower(),src,{})
        academic.check_premise("apa yang anda uji jika macro f1 rendah?",src,{})
        academic.check_premise("mengapa macro f1 rendah?",src,{"support":"Macro F1 rendah."})

    def test_repeat_after_fact_prefix(self):
        e=fixture("vague")
        e.history[0].question="Hasil uji telah dicatat. Apa risiko jika nomor dokumen ganda?"
        with self.assertRaisesRegex(ValueError,"duplicate"):
            ex.grounded(e,ex.Card(source=1,question="Apa risiko jika nomor dokumen ganda?"),"probe")
