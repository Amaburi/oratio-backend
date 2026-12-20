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

    def run_turn(self, output, calls=1, **changes):
        import httpx, json
        payload=self.exam.model_dump() | {"adaptive": True} | changes
        response=httpx.Response(200,request=httpx.Request("POST","http://localhost"),
            json={"message":{"content":json.dumps(output)}})
        with TestClient(create_app()) as c, patch("httpx.AsyncClient.post",return_value=response) as post:
            r=c.post("/v1/examine",headers={"origin":"http://localhost:5173"},json=payload)
            self.assertEqual(post.call_count,calls)
            return r.json(),post.call_args.kwargs["json"]

    def test_partial_plan_and_local_default(self):
        good=dict(source=5,question="Jika penutur berubah, seberapa stabil akurasi INESCO?")
        other=dict(id=6,slide=4,text="Pengukuran latensi pada perangkat berbeda")
        second=dict(source=6,question="Jika perangkat berubah, seberapa besar dampak pada latensi?")
        result,request=self.run_turn(dict(cards=[good,good,dict(source=99,question=good["question"]),second]),
                                     candidates=[self.source.model_dump(),other])
        self.assertEqual(request["model"],"qwen2.5:3b")
        self.assertEqual(result["bank"],[second])
        self.assertEqual(result["rejections"],["duplicate","duplicate"])
        self.assertEqual(result["attempts"],1)

    def test_short_route_local(self):
        other=dict(id=6,slide=4,text="Pengukuran latensi pada perangkat berbeda")
        card=dict(source=6,question="Jika perangkat berubah, seberapa besar dampak pada latensi?")
        data=dict(current=self.source.model_dump(),history=[self.turn.model_dump()],
                  prepared=[card],candidates=[other],manuscript="private manuscript")
        result,request=self.run_turn(dict(action="ask",source=6,question=""),cloud=False,**data)
        self.assertEqual(request["model"],"qwen2.5:3b")
        self.assertNotIn("private manuscript",str(request))
        self.assertEqual(result["question"],card["question"])
        result,_=self.run_turn(dict(action="finish",source=0,question=""),**data)
        self.assertEqual(result["action"],"finish")
        result,_=self.run_turn(dict(action="probe",source=5,question="Bagaimana INESCO mewakili penutur Indonesia?"),probe_allowed=True,**data)
        self.assertEqual(result["action"],"probe")

    def test_rejection_has_no_text(self):
        result,_=self.run_turn(dict(cards=[dict(source=5,question="Bagaimana Anda mengukur latensi rahasia?")]),calls=2)
        self.assertIn("topic_mismatch",result["rejections"])
        self.assertNotIn("rahasia",str(result))

    def test_wrong_or_missing_model_id_cannot_redirect_turn(self):
        other = dict(id=42, slide=8, text="Pengukuran latensi pada perangkat berbeda")
        prepared = dict(source=42, question="Jika perangkat berubah, seberapa besar dampak pada latensi?")
        args = dict(current=self.source.model_dump(), history=[self.turn.model_dump()],
                    candidates=[other], prepared=[prepared], probe_allowed=True)
        for source in (None, 0, 5, 999):
            result, request = self.run_turn(dict(action="ask", source=source, question=""), **args)
            self.assertNotIn("source", request["format"]["properties"])
            self.assertEqual(result["source"], 42)
            self.assertEqual(result["question"], prepared["question"])
        result, _ = self.run_turn(dict(action="probe", source=42,
            question="Bagaimana INESCO mewakili penutur Indonesia?"), **args)
        self.assertEqual(result["source"], 5)
        self.assertEqual(result["action"], "probe")

    def test_no_source_ids_in_bank_contract(self):
        result, request = self.run_turn({"cards":[
            {"question":"Berapa penurunan akurasi INESCO pada penutur baru di luar laboratorium?"},
            {"question":"Apa itu INESCO?"}]})
        self.assertEqual(result["source"], 5)
        self.assertNotIn("source", request["format"]["properties"]["cards"]["items"]["properties"])
        self.assertIn("no_critical_angle",result["rejections"])

    def test_ambiguous_evidence_and_off_topic_fail_closed(self):
        second = dict(id=8, slide=3, text="Ekspresi penutur dalam INESCO")
        result,_ = self.run_turn({"cards":[
            {"question":"Bagaimana Anda menguji INESCO di luar laboratorium?"},
            {"question":"Bagaimana Anda mengukur tingkat pengangguran?"}]},
            candidates=[self.source.model_dump(),second],calls=2)
        self.assertEqual(result["detail"],"ungrounded")
        self.assertEqual(result["rejections"],["ambiguous_evidence","topic_mismatch","empty_plan"]*2)

    def test_invalid_actions_never_change_turn(self):
        result, request = self.run_turn(dict(action="probe", question="Apa risiko INESCO?"),
            current=self.source.model_dump(), history=[self.turn.model_dump()], candidates=[])
        self.assertEqual(request["format"]["properties"]["action"]["enum"], ["finish"])
        self.assertEqual(result["rejections"],["invalid_action"])

    def test_known_source_with_unrelated_prepared_text_is_rejected(self):
        other = dict(id=42, slide=8, text="Pengukuran latensi pada perangkat berbeda")
        result,_ = self.run_turn(dict(action="ask",question="Bagaimana Anda menguji latensi saat beban tinggi?"),
            current=self.source.model_dump(),history=[self.turn.model_dump()], candidates=[other],
            prepared=[dict(source=42,question="Bagaimana bias penutur INESCO diuji?")])
        self.assertEqual(result["source"],42)
        self.assertEqual(result["rejections"],["topic_mismatch"])
        self.assertIn("latensi",result["question"])

    def test_history_blocks_reused_question(self):
        result,_ = self.run_turn(dict(action="probe",question=self.turn.question), calls=2,
            current=self.source.model_dump(),history=[self.turn.model_dump()], probe_allowed=True)
        self.assertEqual(result["rejections"],["duplicate"]*2)

    def test_erp_regressions_and_topic_diversity(self):
        import benchmark
        output = {"cards":[{"question": q} for q in [
            "Jika sistem gagal membuat nomor dokumen unik, apa risikonya?",
            "Bagaimana jika nomor dokumen tidak dibuat otomatis?",
            benchmark.QUESTION, *benchmark.EXAMPLES]]}
        payload = benchmark.fixture("plan").model_dump()
        result, request = self.run_turn(output, **payload)
        self.assertEqual(result["bank_size"],5)
        self.assertEqual(result["rejections"],["generic_risk","restatement"])
        self.assertEqual(request["format"]["properties"]["cards"]["minItems"],6)
        self.assertEqual({result["source"], *(c["source"] for c in result["bank"])},set(range(1,6)))

    def test_vague_claim_gets_focused_prompt(self):
        import benchmark
        exam = benchmark.fixture("vague")
        output = dict(action="probe", question="Jika proses otomatis gagal, bagaimana Anda mendeteksi nomor dokumen ganda di basis data?")
        result, request = self.run_turn(output, **exam.model_dump())
        self.assertEqual(result["action"], "probe")
        self.assertEqual(request["format"]["properties"]["action"]["enum"], ["probe"])
        self.assertNotIn("next_topic", request["messages"][1]["content"])
        from app.examiner import needs_detail
        self.assertFalse(needs_detail("Kami memakai indeks unik"))
        self.assertFalse(needs_detail(""))

    def test_empty_claim_uses_previous_question_and_slide(self):
        import benchmark
        exam = benchmark.fixture("vague")
        exam.history[-1].answer = "Menurut saya begitu."
        result,_ = self.run_turn(dict(action="probe", question="Bagaimana Anda mendeteksi nomor dokumen ganda setelah dua permintaan masuk bersamaan?"), **exam.model_dump())
        self.assertEqual(result["action"], "probe")

    def test_kp_language_regressions(self):
        from app.examiner import check_language
        for question in [
            "Pengujian otomatis: ototis berubah di tengah proses?",
            "Bagaimana cara menguji klaim bahwa ototis berubah di tengah proses pengujian otomatis?",
            "Impor Excel dan auto-generate PDF: dua operasi bersamaan atau pembatalan?",
            "Evaluasi PDF DTF/UAR: dua operasi bersamaan atau pembatalan?",
            "Bagaimana menguji fungsi aplikasi dan mengidentifikasi keterbatasannya berdasarkan bukti?",
            "Kegagalan parsial dan pemulihan?",
            "Bagaimana Anda mengukur mengukur latensi?",
        ]:
            with self.subTest(question=question), self.assertRaises(ValueError):
                check_language(question.lower())
        check_language("bagaimana anda mendeteksi baris ganda setelah impor excel terputus?")

    def test_distinct_slide_risks(self):
        from app.examiner import Source, topic
        slides = [Source(id=i, slide=i, text=s) for i,s in enumerate([
            "Persetujuan dokumen melalui dua tahap.",
            "Persetujuan dokumen melalui dua tahap. Impor Excel mengisi formulir.",
            "Latensi diukur pada perangkat pengguna."],1)]
        used = set()
        topics = [topic(s,slides,used) for s in slides]
        self.assertIn("Impor Excel", topics[1]["claim"])
        self.assertNotIn("verify", topics[1])
        self.assertIn("latensi", topics[2]["terms"])
        for source, item in zip(slides,topics):
            self.assertIn(item["claim"],source.text)

    def test_ppt_0915_regressions(self):
        from app.examiner import check_language
        for text in [
            "Jika ..., bagaimana Anda memverifikasi bahwa implementasi antarmuka requester dapat memantau progres dan melanjutkan tahap yang tersedia?",
            "Jika …, bagaimana Anda menguji kontrol akses?",
            "Jika pengujian otomatis menunjukkan bahwa 551 kasus uji lulus Vitest 3.2.7 dan Supertest, bagaimana Anda memverifikasi bahwa semua kasus uji memang lulus?",
            "Jika Anda menemukan bahwa beberapa area layout dalam PDF DTF/UAR perlu diuji ulang, bagaimana Anda memeriksa dan memverifikasi hal tersebut?",
            "Jika Anda menguji fungsi aplikasi untuk mengidentifikasi keterbatasannya berdasarkan bukti, bagaimana cara Anda melakukan pengujian tersebut?",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                check_language(text.lower())
        check_language("jika semua kasus uji lulus, aturan bisnis apa yang masih bisa terlewat?")

    def test_second_probe_recovers_without_switching_source(self):
        import httpx, json
        import benchmark
        exam = benchmark.fixture("vague")
        exam.history[-1].answer = "Menurut saya sudah pasti begitu."
        responses = [httpx.Response(200,request=httpx.Request("POST","http://localhost"),
            json={"eval_duration":1000000,"message":{"content":json.dumps(dict(action="probe",question=q))}})
            for q in [exam.history[-1].question,
                      "Catatan apa yang membuktikan nomor dokumen tetap unik saat satu transaksi gagal?"]]
        with TestClient(create_app()) as c, patch("httpx.AsyncClient.post",side_effect=responses) as post:
            r = c.post("/v1/examine", headers={"origin":"http://localhost:5173"},json=exam.model_dump())
            result = r.json()
            self.assertEqual(result["attempts"],2)
            self.assertEqual(result["eval_ms"],2)
            self.assertEqual(result["action"],"probe")
            self.assertEqual(result["source"],exam.current.id)
            self.assertEqual(result["repair_reason"],"duplicate")
            self.assertIn("Revisi",post.call_args.kwargs["json"]["messages"][0]["content"])

    def test_cloud_rejected_before_request(self):
        with TestClient(create_app()) as c, patch("httpx.AsyncClient.post") as post:
            r=c.post("/v1/examine",headers={"origin":"http://localhost:5173"},
                     json=self.exam.model_dump() | {"adaptive":True,"cloud":True})
            self.assertEqual(r.status_code,422)
            self.assertEqual(r.json()["detail"],"local_only")
            post.assert_not_called()

    def test_excel_retains_specific_scenario(self):
        from app.examiner import clean_question, check_language
        q = clean_question("Jika koneksi terputus saat impor Excel, bagaimana Anda memeriksa dan memverifikasi penyebabnya?")
        self.assertIn("impor Excel", q)
        self.assertNotIn("memeriksa dan", q)
        check_language(q.lower())

    def test_focus_and_history_do_not_import_unrelated_risk(self):
        from app.examiner import focus_turn, check_focus, check_language
        import benchmark
        exam = benchmark.fixture("vague")
        exam.current.text = "Riwayat revisi dan kewenangan pengajuan ulang. Nomor dokumen unik dibuat otomatis untuk pengajuan."
        exam.history.insert(0, Turn(source=1,question="Apa fungsi nomor?",answer="Identitas pengajuan."))
        data = focus_turn(exam)
        self.assertNotIn("revisi", data["material"])
        self.assertEqual(data["previous"][0]["answer"], "Identitas pengajuan.")
        with self.assertRaisesRegex(ValueError,"leading_probe"):
            check_focus(exam, "Apakah riwayat revisi penting untuk mencegah nomor ganda?")
        with self.assertRaisesRegex(ValueError,"circular"):
            check_language("bagaimana mencegah duplikasi nomor transaksional dalam sistem yang bekerja secara transaksional?")

    def test_related_and_closing(self):
        from app.examiner import related, substantive
        self.assertFalse(substantive("16 / TERIMA KASIH Arsyad"))
        self.assertIn("ganda",related("Nomor unik untuk pengajuan", "Impor Excel\nPengujian nomor unik untuk pengajuan ganda"))
