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
