import unittest
from unittest.mock import patch
import httpx
from app import hybrid
from app.examiner import check_language
from benchmark import fixture
from review_ppt import summary


class Hybrid(unittest.IsolatedAsyncioTestCase):
    async def test_sequence(self):
        loaded={hybrid.LIVE}
        order=[]
        def mock(request):
            if request.url.path.endswith("tags"):
                return httpx.Response(200,json={"models":[{"name":m} for m in (hybrid.PLAN,hybrid.LIVE)]})
            if request.url.path.endswith("ps"):
                return httpx.Response(200,json={"models":[{"name":m,"size":321} for m in loaded]})
            import json
            payload=json.loads(request.content)
            if payload["keep_alive"]==0:
                loaded.remove(payload["model"])
            else:
                self.assertFalse(loaded)
                loaded.add(payload["model"])
            return httpx.Response(200,json={})
        async def decide(exam,stats):
            model=hybrid.active.get()
            order.append(model)
            if not exam.history:
                self.assertFalse(loaded)
                loaded.add(model)
            self.assertEqual(loaded,{model})
            return "ok"
        stats={}
        client=httpx.AsyncClient(transport=httpx.MockTransport(mock))
        with patch("app.hybrid.httpx.AsyncClient",return_value=client):
            self.assertEqual(await hybrid.run(fixture("plan"),stats,decide),"ok")
            await hybrid.run(fixture("vague"),{},decide)
        self.assertEqual(order,[hybrid.PLAN,hybrid.LIVE])
        self.assertEqual(stats["ollama_snapshots"]["ready"]["loaded"],[hybrid.LIVE])
        self.assertIsNone(hybrid.active.get())

    async def test_no_remote(self):
        def remote(request):
            return httpx.Response(200,json={"models":[{"name":hybrid.PLAN,"remote_model":"remote"},{"name":hybrid.LIVE}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(remote)) as client:
            with self.assertRaises(ValueError):
                await hybrid.inventory(client)

    async def test_cleanup(self):
        async def fail(*args):
            raise ValueError("bad answer")
        with self.assertRaises(ValueError):
            await hybrid.run(fixture("vague"),{},fail)
        self.assertIsNone(hybrid.active.get())

    def test_denominator(self):
        result=summary([dict(case="ppt",status="rejected",hybrid_local=True,elapsed_ms=20),
                        dict(case="ppt",status="valid",hybrid_local=True,elapsed_ms=20),
                        dict(case="live_pair",status="valid",action_matches=True)])
        self.assertEqual((result["total"],result["planned_pairs"],result["successful_pairs"]),(2,2,1))

    def test_echo(self):
        with self.assertRaisesRegex(ValueError,"instruction_echo"):
            check_language("jika dua hasil berbeda, bagaimana anda mengisolasi penyebabnya?")
