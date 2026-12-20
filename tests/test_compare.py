import unittest
from unittest.mock import patch
import httpx
import benchmark
import compare_models as cm
from app import examiner


class Compare(unittest.IsolatedAsyncioTestCase):
    async def test_models_and_equal_requests(self):
        bodies=[]
        for name in cm.MODELS:
            res=httpx.Response(200,request=httpx.Request("POST","http://localhost"),
                json={"message":{"content":'{"action":"probe","question":"Jika proses otomatis gagal, bagaimana Anda mendeteksi nomor dokumen ganda di basis data?"}'}})
            with patch.object(examiner,"LOCAL",name),patch("httpx.AsyncClient.post",return_value=res) as post:
                row=await benchmark.measure("vague")
                self.assertTrue(row["usable"])
                payload=post.call_args.kwargs["json"]
                self.assertEqual(payload.pop("model"),name)
                if name=="qwen3:4b":
                    self.assertFalse(payload.pop("think"))
                bodies.append(payload)
        self.assertEqual(bodies[0],bodies[1])
        self.assertEqual(bodies[0],bodies[2])
        self.assertEqual(examiner.LOCAL,"qwen2.5:3b")

    def test_missing_does_not_pull_by_default(self):
        with patch.object(cm,"inventory",return_value={}),patch("subprocess.run") as run:
            with self.assertRaises(SystemExit):
                cm.prepare(None,False)
            run.assert_not_called()

    def test_late_decision(self):
        rows=[dict(case="plan",usable=True,status="valid"),
              dict(case="vague",usable=False,status="valid"),
              dict(case="specific",usable=True,status="valid")]
        result=cm.summarize(dict(rows=rows,summary={},paired={}))
        self.assertEqual((result["valid_in_time"],result["total"],result["late_valid"]),(1,2,1))
