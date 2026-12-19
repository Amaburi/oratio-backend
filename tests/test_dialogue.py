from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from app.main import create_app
from app.dialogue import Probe, LIMIT

origin = {"origin": "http://localhost:5173"}
audio = {**origin, "content-type":"application/octet-stream"}
answer = dict(title="Uji", question="Mengapa metode ini?", passage="",
              answer="Saya mengumpulkan data primer dari empat orang.")


class TestDialogue(TestCase):
    def setUp(self):
        self.c = self.enterContext(TestClient(create_app()))

    def test_origin(self):
        self.assertEqual(self.c.post("/v1/follow-up",json=answer).status_code,403)
        self.assertEqual(self.c.post("/v1/follow-up",headers={"origin":"https://example.org"},json=answer).status_code,403)

    def test_pcm(self):
        for size,status in [(10,422),(32001,422),(32000,422),(LIMIT+2,413)]:
            self.assertEqual(self.c.post("/v1/transcribe",headers=audio,content=bytes(size)).status_code,status)
        with patch("app.dialogue.transcribe",return_value="suara saya") as fn:
            r=self.c.post("/v1/transcribe",headers=audio,content=b"\0\x20"*16000)
            self.assertEqual(r.json()["text"],"suara saya")
            self.assertEqual(fn.call_args.args[0][0],.25)

    def test_probe(self):
        with patch("app.dialogue.ask_ollama") as fn:
            fn.return_value=Probe(anchor="data primer",question="Mengapa data primer dipilih?")
            r=self.c.post("/v1/follow-up",headers=origin,json=answer)
            self.assertEqual(r.json()["anchor"],"data primer")
            fn.return_value=Probe(anchor="data lain",question="Mengapa data lain ditolak?")
            self.assertEqual(self.c.post("/v1/follow-up",headers=origin,json=answer).status_code,502)
            fn.side_effect=TimeoutError()
            self.assertEqual(self.c.post("/v1/follow-up",headers=origin,json=answer).status_code,503)

    def test_no_answer_echo(self):
        r=self.c.post("/v1/follow-up",headers=origin,json=answer|{"answer":"privat"})
        self.assertEqual(r.status_code,422)
        self.assertNotIn("privat",r.text)
