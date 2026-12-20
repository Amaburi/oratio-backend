import unittest
from unittest.mock import patch
import benchmark
from app.examiner import Decision


class Benchmark(unittest.IsolatedAsyncioTestCase):
    async def test_real_validator_uses_fixed_local_fixtures(self):
        with patch("app.examiner.generate", return_value=dict(action="ask", source=2, question="")):
            row = await benchmark.measure("specific")
            self.assertTrue(row["usable"])
            self.assertEqual(row["question"], benchmark.EXAMPLES[0])
        for case in ("plan","specific","vague"):
            self.assertFalse(benchmark.fixture(case).cloud)

    async def test_late_and_rejected(self):
        with patch("benchmark.perf_counter", side_effect=[1,7]), patch("benchmark.decide",
                    return_value=Decision(action="finish", source=0, evidence="",question="")):
            late = await benchmark.measure("vague")
        with patch("benchmark.decide",side_effect=ValueError()):
            invalid = await benchmark.measure("vague")
        summary = benchmark.summarize([late,invalid])["vague"]
        self.assertEqual(summary["usable"],0)
        self.assertEqual(summary["statuses"],{"valid":1,"rejected":1})

    async def test_export(self):
        import json
        import tempfile
        import httpx
        from pathlib import Path
        from types import SimpleNamespace

        def reply(client, request):
            if request.method == "GET":
                payload = {"models":[{"name":"qwen2.5:3b","digest":"fixture"}]}
            else:
                self.assertEqual(json.loads(request.content)["model"],"qwen2.5:3b")
                if "cards" in json.loads(request.content)["format"]["properties"]:
                    result = {"cards":[{"source":1,"question":benchmark.QUESTION}]}
                elif json.loads(request.content)["format"]["properties"]["action"]["enum"] == ["probe"]:
                    result = {"action":"probe","question":"Jika proses otomatis gagal, bagaimana Anda mendeteksi nomor dokumen ganda di basis data?"}
                else:
                    result = {"action":"ask","source":2,"question":""}
                payload = {"message":{"content":json.dumps(result)}}
            return httpx.Response(200,json=payload,request=request)

        async def send(client, request, **kwargs):
            return reply(client, request)

        with tempfile.TemporaryDirectory() as temp, patch.object(httpx.AsyncClient,"send",send), patch("builtins.print"):
            file = Path(temp)/"test.json"
            await benchmark.run(SimpleNamespace(out=file,stress=False,rounds=1))
            rows = json.loads(file.read_text())["runs"]["solo"]["rows"]
            self.assertEqual(len(rows),3)
            self.assertTrue(all(r["usable"] for r in rows))

    def test_paired_comparison_excludes_deadlines_and_counts_bank(self):
        rows = [
            dict(case="plan", bank_size=3, usable=True, round=1),
            dict(case="vague", action="probe", question="A?", usable=True, round=1),
            dict(case="specific", action="ask", question="B?", usable=True, round=1),
            dict(case="vague", action="probe", question="A?", usable=True, round=2),
            dict(case="specific", action="ask", question="B?", usable=False, round=2),
        ]
        self.assertEqual(benchmark.compare_turns(rows), dict(
            usable_pairs=1, action_changes=1, vague_probes=1, repeated_text=0, bank_sizes=[3]))
