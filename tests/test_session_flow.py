"""HTTP lifecycle tests. Ollama responses are simulated at the HTTP boundary."""
import asyncio
import json
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from app.main import create_app
from benchmark import fixture


ORIGIN = {"origin": "http://localhost:5173"}
URL = "/v1/examine"


def response(data):
    return httpx.Response(200, request=httpx.Request("POST", "http://localhost"), json=data)


def reply(payload):
    return response({"done": True, "message": {"content": json.dumps(payload)}})


class Flow(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(create_app()))

    def send(self, data, status=200):
        r = self.client.post(URL, headers=ORIGIN, json=data)
        self.assertEqual(r.status_code, status, r.text[:250])
        return r.json()

    def test_plan_probe_advance_finish(self):
        slides = [dict(id=i,slide=i,text=text) for i,text in enumerate([
            "Latensi diukur pada perangkat baru selama pengujian.",
            "Pengujian penomoran unik ketika dua transaksi berjalan bersamaan."],1)]
        plan = fixture("plan").model_dump() | dict(context_slides=slides, candidates=slides)
        async def model(url, **kwargs):
            payload = kwargs["json"]
            self.assertEqual(payload["model"],"qwen2.5:3b")
            topics = json.loads(payload["messages"][1]["content"])["topics"]
            return reply({"cards":[{"question":
                "Bagaimana menguji latensi pada perangkat baru?" if "latensi" in t["claim"].lower()
                else "Bagaimana mencegah duplikasi penomoran jika dua transaksi berjalan bersamaan?"}
                for t in topics]})
        with patch("httpx.AsyncClient.post",side_effect=model) as call:
            lead = self.send(plan)
            self.assertEqual(lead["action"], "ask")
            self.assertEqual(len(lead["bank"]),1)
            current,other = sorted(slides,key=lambda x:x["id"]!=lead["source"])
            def turn(d,answer):
                return dict(source=d["source"],question=d["question"],answer=answer)
            live = plan | dict(current=current, candidates=[other], prepared=lead["bank"],
                reserves=lead["reserves"], probe_allowed=True,
                history=[turn(lead, "Menurut saya sudah pasti begitu.")])
            probe = self.send(live)
            self.assertEqual((probe["action"],probe["source"],probe["attempts"]),("probe",current["id"],0))
            live["history"].append(turn(probe,"Saya belum tahu, Pak."))
            nxt = self.send(live)
            self.assertEqual((nxt["action"],nxt["source"]),("ask",other["id"]))
            self.assertEqual(nxt["question"],lead["bank"][0]["question"])
            live.update(current=other,candidates=[],prepared=[],reserves=[])
            live["history"].append(turn(nxt,""))
            self.assertEqual(self.send(live)["action"],"finish")
            call.assert_awaited_once()

    def test_truncation_is_bounded_and_private(self):
        broken = response({"done":True, "done_reason":"length", "message":{"content":'{"cards":[{"question":"private'}})
        with patch("httpx.AsyncClient.post",return_value=broken) as model:
            result = self.send(fixture("plan").model_dump(),502)
            self.assertEqual(result["rejections"],["output_truncated"]*2)
            self.assertEqual(model.await_count,2)
            self.assertNotIn("private",str(result))
            self.assertNotIn("bank",result)

    def test_truncated_reply_can_recover(self):
        broken = response({"done":True, "done_reason":"length", "message":{"content":'{"action":'}})
        valid = reply({"action":"probe","question":"Bukti apa yang menunjukkan nomor dokumen tetap unik ketika dua transaksi berjalan bersamaan?"})
        with patch("httpx.AsyncClient.post",side_effect=[broken,valid]) as model:
            result = self.send(fixture("vague").model_dump())
            self.assertEqual(result["action"],"probe")
            self.assertEqual(result["repair_reason"],"output_truncated")
            self.assertEqual(model.await_count,2)

    def test_envelope_and_deadline(self):
        for error,status,reason in [
            (response({"message":None}),502,"ollama_protocol"),
            (response({"done":False,"message":{"content":"private"}}),502,"ollama_protocol"),
            (httpx.ReadTimeout("private"),504,"ollama_timeout"),
            (httpx.ConnectError("private"),503,"ollama_offline")]:
            with self.subTest(reason=reason),patch("httpx.AsyncClient.post",side_effect=[error]) as model:
                result=self.send(fixture("plan").model_dump(),status)
                self.assertEqual(result["detail"],reason)
                self.assertNotIn("private",str(result))
                model.assert_awaited_once()
                self.assertEqual(self.send(fixture("specific").model_dump())["action"],"ask")


class Disconnect(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_unblocks_speech(self):
        app=create_app()
        started,stopped=asyncio.Event(),asyncio.Event()
        async def stall(*args,**kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()
        messages=asyncio.Queue()
        await messages.put(dict(type="http.request",body=fixture("plan").model_dump_json().encode()))
        sent=[]
        async def send(event):
            sent.append(event)
        scope=dict(type="http",method="POST",path=URL,query_string=b"",http_version="1.1",
                   headers=[(b"origin",ORIGIN["origin"].encode()),(b"content-type",b"application/json")])
        with patch("httpx.AsyncClient.post",side_effect=stall),patch("app.dialogue.transcribe",return_value="selesai"):
            request=asyncio.create_task(app(scope,messages.get,send))
            await asyncio.wait_for(started.wait(),2)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
                async def speech():
                    return await client.request("POST","/v1/transcribe",content=b"\0\x20"*16000,
                        headers=ORIGIN | {"content-type":"application/octet-stream"})
                self.assertEqual((await speech()).status_code,429)
                await messages.put(dict(type="http.disconnect"))
                await asyncio.wait_for(request,2)
                self.assertTrue(stopped.is_set())
                self.assertEqual(sent[0]["status"],499)
                self.assertEqual((await speech()).status_code,200)
