import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import create_app
from app.examiner import Source, Turn, Decision, Exam, validate


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.source = Source(id=5, slide=2, text="Evaluasi akurasi menggunakan data INESCO")
        self.exam = Exam(title="Evaluasi", candidates=[self.source], history=[],
                         current=None, manuscript="", probe_allowed=False, more=False)
        self.decision = Decision(action="ask", source=5, evidence="INESCO",
                                 question="Jika penutur berubah, seberapa stabil akurasi INESCO?")
        self.turn = Turn(source=5, question=self.decision.question,
                         answer="Karena datanya berbahasa Indonesia.")
        self.finish = Decision(action="finish",source=0,evidence="",question="")

    def test_grounding(self):
        self.assertEqual(validate(self.exam, self.decision), self.decision)
        for update in [dict(source=2),dict(evidence="RAVDESS"),
                       dict(question="Apa alasan memilih metode tersebut?")]:
            with self.assertRaises(ValueError):
                validate(self.exam, self.decision.model_copy(update=update))

    def test_no_premature_end(self):
        with self.assertRaises(ValueError):
            validate(self.exam, self.finish)
        self.exam.history=[self.turn]
        self.assertEqual(validate(self.exam, self.finish), self.finish)
        self.exam.more=True
        with self.assertRaises(ValueError):
            validate(self.exam, self.finish)

    def test_probe(self):
        self.exam.history=[self.turn]
        self.exam.current=self.source
        self.exam.probe_allowed=True
        self.decision.action="probe"
        with self.assertRaises(ValueError):
            validate(self.exam, self.decision)
        self.decision.question="Bagaimana INESCO mewakili penutur Indonesia?"
        self.assertEqual(validate(self.exam,self.decision),self.decision)
        self.exam.probe_allowed=False
        with self.assertRaises(ValueError):
            validate(self.exam,self.decision)

    def test_endpoint(self):
        with TestClient(create_app()) as c, patch("app.dialogue.decide",return_value=self.decision):
            payload=self.exam.model_dump()
            self.assertEqual(c.post("/v1/examine",json=payload).status_code,403)
            r=c.post("/v1/examine",json=payload,headers={"origin":"http://localhost:5173"})
            self.assertEqual(r.json()["source"],5)

    def test_critical_without_copying(self):
        self.source.text = "04 / TUJUAN Pengelolaan dokumen Nomor unik, approval bertahap"
        self.decision.evidence = "Nomor unik"
        self.decision.question = "Jika dua petugas mengajukan dokumen bersamaan, apa yang mencegah nomor ganda?"
        self.assertEqual(validate(self.exam, self.decision), self.decision)
        for question in ["Apa bukti utama yang mendukung nomor unik pada slide 5?",
                         "Mengapa Anda memilih nomor unik?",
                         "Bagaimana Anda menguji akurasi model?"]:
            with self.assertRaises(ValueError):
                validate(self.exam, self.decision.model_copy(update=dict(question=question)))

    def test_diagnostics(self):
        import httpx
        headers={"origin":"http://localhost:5173"}
        with TestClient(create_app()) as c, patch("app.dialogue.installed") as check:
            self.assertEqual(c.get("/v1/ollama").status_code,403)
            for ready in (True,False):
                check.return_value=ready
                r=c.get("/v1/ollama",headers=headers)
                self.assertEqual(r.status_code,200 if ready else 503)
                if not ready:
                    self.assertEqual(r.json()["detail"],"model_missing")
            for exc,reason in [(TimeoutError(),"ollama_timeout"),(httpx.ConnectError("local"),"ollama_offline"),
                               (ValueError("private"),"ungrounded"),
                               (httpx.HTTPStatusError("private",request=httpx.Request("POST","http://localhost"),response=httpx.Response(404)),"model_missing")]:
                with patch("app.dialogue.decide",side_effect=exc):
                    r=c.post("/v1/examine",headers=headers,json=self.exam.model_dump())
                    self.assertEqual(r.json()["detail"],reason)
                    self.assertIn("llm_ms",r.json())
                    self.assertNotIn("private",r.text)

    def test_retry_metrics(self):
        import httpx
        bad=self.decision.model_copy(update=dict(question="Apa buktinya?"))
        responses=[httpx.Response(200, request=httpx.Request("POST","http://localhost"),
            json=dict(message=dict(content=d.model_dump_json()),load_duration=3000000,
                      prompt_eval_duration=4000000,eval_duration=7000000))
                   for d in (bad,self.decision)]
        with TestClient(create_app()) as c, patch("httpx.AsyncClient.post",side_effect=responses):
            r=c.post("/v1/examine",headers={"origin":"http://localhost:5173"},json=self.exam.model_dump())
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()["attempts"],2)
            self.assertEqual(r.json()["eval_ms"],14)

    def run_turn(self, output, **changes):
        import httpx, json
        payload=self.exam.model_dump() | {"adaptive": True} | changes
        response=httpx.Response(200,request=httpx.Request("POST","http://localhost"),
            json={"message":{"content":json.dumps(output)}})
        with TestClient(create_app()) as c, patch("httpx.AsyncClient.post",return_value=response) as post:
            r=c.post("/v1/examine",headers={"origin":"http://localhost:5173"},json=payload)
            self.assertEqual(post.call_count,1)
            return r.json(),post.call_args.kwargs["json"]

    def test_partial_plan_and_local_default(self):
        good=dict(source=5,question="Jika penutur berubah, seberapa stabil akurasi INESCO?")
        other=dict(id=6,slide=4,text="Pengukuran latensi pada perangkat berbeda")
        second=dict(source=6,question="Jika perangkat berubah, seberapa besar dampak pada latensi?")
        result,request=self.run_turn(dict(cards=[good,good,dict(source=99,question=good["question"]),second]),
                                     candidates=[self.source.model_dump(),other])
        self.assertEqual(request["model"],"qwen2.5:3b")
        self.assertEqual(result["bank"],[second])
        self.assertEqual(result["rejections"],["duplicate","source_unknown"])
        self.assertEqual(result["attempts"],1)

    def test_short_route_and_cloud_opt_in(self):
        other=dict(id=6,slide=4,text="Pengukuran latensi pada perangkat berbeda")
        card=dict(source=6,question="Jika perangkat berubah, seberapa besar dampak pada latensi?")
        data=dict(current=self.source.model_dump(),history=[self.turn.model_dump()],
                  prepared=[card],candidates=[other],manuscript="private manuscript")
        result,request=self.run_turn(dict(action="ask",source=6,question=""),cloud=True,**data)
        self.assertEqual(request["model"],"kimi-k2.6:cloud")
        self.assertNotIn("private manuscript",str(request))
        self.assertEqual(result["question"],card["question"])
        result,_=self.run_turn(dict(action="finish",source=0,question=""),**data)
        self.assertEqual(result["action"],"finish")
        result,_=self.run_turn(dict(action="probe",source=5,question="Bagaimana INESCO mewakili penutur Indonesia?"),probe_allowed=True,**data)
        self.assertEqual(result["action"],"probe")

    def test_rejection_has_no_text(self):
        result,_=self.run_turn(dict(cards=[dict(source=5,question="Bagaimana Anda mengukur latensi rahasia?")]))
        self.assertIn("topic_mismatch",result["rejections"])
        self.assertNotIn("rahasia",str(result))
