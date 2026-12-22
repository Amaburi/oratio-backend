"""Simulate the structured local Ollama response at the HTTP boundary."""
import asyncio
import json
from contextlib import asynccontextmanager
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from app import examiner as ex
from benchmark_0913 import DECKS_13, PASSAGES


class BankPairs(IsolatedAsyncioTestCase):
    def setUp(self):
        sources=[ex.Source(id=i,slide=i,text=t) for i,t in enumerate(DECKS_13["SER"],1)]
        self.exam=ex.Exam(title="SER",adaptive=True,current=None,history=[],candidates=sources,
            context_slides=sources,manuscript="",probe_allowed=False,more=False,
            passages=[ex.Passage(page=1,text=PASSAGES["SER"])],retrieval="bm25")
        self.lead="Bagaimana Anda menguji generalisasi jika penutur baru memakai dialek berbeda?"
        self.probe="Bukti apa yang membedakan pengaruh dialek penutur dari pengaruh kualitas mikrofon?"

    async def plan(self, cards):
        @asynccontextmanager
        async def post(method,url, **kwargs):
            payload=kwargs["json"]
            topics=json.loads(payload["messages"][1]["content"])["topics"]
            schema=payload["format"]
            self.assertEqual(payload["model"],"qwen2.5:3b")
            self.assertEqual(len(topics),5)
            self.assertEqual(schema["required"],[t["id"] for t in topics])
            self.assertEqual(topics[1]["obyek"],"Penutur")
            self.assertTrue(any(t.get("report") for t in topics))
            for i,item in enumerate(schema["properties"].values()):
                self.assertEqual("followup" in item["required"],i<2)
            self.assertTrue(payload["stream"])
            yield httpx.Response(200,request=httpx.Request("POST",url),
                json={"done":True,"message":{"content":json.dumps(cards)}})
        stats={}
        with patch("httpx.AsyncClient.stream",side_effect=post) as calls:
            lead=await ex.decide(self.exam,stats)
            calls.assert_called_once()
        return lead,stats

    def cards(self, probe):
        return {"topik_2": dict(question=self.lead,followup=probe),
                "topik_4": dict(question="Bagaimana Anda mengukur latensi jika perangkat sedang sibuk?")}

    async def test_missing_first_slot_does_not_move_second(self):
        lead,stats=await self.plan(self.cards(self.probe))
        self.assertEqual((lead.source,lead.question),(2,self.lead))
        self.assertTrue(stats["verbatim_pair"])
        self.assertEqual(stats["bank"][0]["source"],5)
        live=self.exam.model_copy(update=dict(current=self.exam.candidates[1],
             candidates=[s for s in self.exam.candidates if s.id!=2],
             history=[ex.Turn(source=2,question=lead.question,answer="Menurut saya pasti begitu.")],
             probe_allowed=True,reserves=[ex.Card(**r) for r in stats["reserves"]]))
        with patch.object(ex,"generate",side_effect=AssertionError):
            decision=await ex.decide(live,{})
        self.assertEqual((decision.source,decision.question),(2,self.probe))

    async def test_bad_followup_does_not_destroy_opening(self):
        for invalid in ["Bukti apa yang mengungkap keterlambatan prediksi pada perangkat?",
                        "Indikator apa yang membantu menjawab topik_1 terkait dialek penutur?",
                        "Bukti apa yang menguji generalisasi jika penutur baru memakai dialek berbeda?"]:
            with self.subTest(invalid=invalid):
                lead,stats=await self.plan(self.cards(invalid))
                self.assertEqual(lead.question,self.lead)
                self.assertFalse(stats["verbatim_pair"])
                self.assertEqual(stats["lead_origin"],"rule")
                self.assertNotIn(invalid,[r["question"] for r in stats["reserves"]])

    def test_only_finished_slots_at_every_cut(self):
        cards={"topik_2":{"question":'Jika data berisi "}", apa dampaknya?',"followup":"Indikator apa?"},
               "topik_1":{"question":"Bagaimana Anda mengukur latensi?"}}
        text=json.dumps(cards,indent=2)
        boundary=text.index('},')+1
        last=text.rindex('}',0,-1)+1
        for end in range(len(text)+1):
            expected={} if end<boundary else {"topik_2":cards["topik_2"]} if end<last else cards
            self.assertEqual(ex.completed_slots(text[:end],cards),expected)
        self.assertEqual(ex.completed_slots('{"topik_9":{}}',cards),{})
        self.assertEqual(ex.completed_slots('{"topik_1":{"question":"first"},"topik_1":{}}',cards),
                         {"topik_1":{"question":"first"}})

    async def test_deadline_uses_closed_object_only(self):
        class Stall:
            def raise_for_status(self):
                pass

            async def aiter_lines(self):
                for part in ['{"topik_2":',json.dumps(self.cards),',"topik_1":{"question":"partial']:
                    yield json.dumps({"message":{"content":part},"done":False})
                await asyncio.sleep(5)

        response=Stall()
        response.cards=self.cards(self.probe)["topik_2"]
        closed=asyncio.Event()

        @asynccontextmanager
        async def stream(*args,**kwargs):
            try:
                yield response
            finally:
                closed.set()

        original=ex.stream_bank
        async def short(client,payload,stats):
            return await original(client,payload,stats,budget=.05)
        stats={}
        with patch("httpx.AsyncClient.stream",side_effect=stream) as calls,patch.object(ex,"stream_bank",side_effect=short):
            lead=await ex.decide(self.exam,stats)
            calls.assert_called_once()
        self.assertTrue(closed.is_set())
        self.assertTrue(stats["bank_deadline"])
        self.assertEqual(stats["complete_slots"],1)
        self.assertEqual(stats["bank"],[])
        self.assertEqual(lead.question,self.lead)
        self.assertTrue(stats["verbatim_pair"])

    async def test_cancel_is_not_a_successful_partial_result(self):
        @asynccontextmanager
        async def cancel(*args,**kwargs):
            raise asyncio.CancelledError()
            yield
        with patch("httpx.AsyncClient.stream",side_effect=cancel),self.assertRaises(asyncio.CancelledError):
            await ex.decide(self.exam,{})

    async def test_broken_stream_is_protocol_failure(self):
        @asynccontextmanager
        async def broken(method,url,**kwargs):
            yield httpx.Response(200,request=httpx.Request(method,url),
                                json={"done":False,"message":{"content":"{}"}})
        with patch("httpx.AsyncClient.stream",side_effect=broken),self.assertRaises(ex.OllamaProtocolError):
            await ex.decide(self.exam,{})
