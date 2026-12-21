import unittest
from copy import deepcopy
from review_0913 import compare, DECKS_13


class Compare(unittest.TestCase):
    def setUp(self):
        self.report = dict(model="digest",rows=[
            dict(case=name,expected="ask",live=False,status="valid",ms=8000,
                 decision=dict(action="ask",source=1),stats=dict(reserves=[dict(source=1,question="Bukti apa?")]))
            for name in DECKS_13]+[
            dict(case=name+"/pair",expected="probe",live=True,status="valid",ms=40,
                 decision=dict(action="probe",source=1,question="Bukti apa?"),
                 stats=dict(attempts=0,decision_origin="validated_reserve"))
            for name in DECKS_13])

    def test_failed_plan_does_not_hide_lost_pair(self):
        current=deepcopy(self.report)
        current["rows"][0]["status"]="timeout"
        current["rows"].pop(3)
        delta=compare(self.report,current)
        self.assertEqual(delta["regressions"],["SER","SER/pair"])
        self.assertEqual(delta["candidate"]["pairs"],2)
        self.assertEqual(delta["candidate"]["plans"],3)

    def test_timeout_counts_toward_live_latency(self):
        current=deepcopy(self.report)
        current["rows"][-1].update(status="timeout",ms=5001)
        delta=compare(self.report,current)
        self.assertEqual(delta["candidate"]["p95_observed_ms"],5001)
        self.assertEqual(delta["candidate"]["correct_under_3s"],2)

    def test_reject_incompatible_runs(self):
        for key,value in [("model","other"),("rows",self.report["rows"][:-1]),
                          ("rows",self.report["rows"]*2)]:
            with self.assertRaises(ValueError):
                compare(self.report,self.report|{key:value})

    def test_shared_failures_cannot_pass(self):
        from review_0913 import failures
        self.assertEqual(failures(compare(self.report,self.report)),[])
        self.report["rows"][0]["status"]="timeout"
        self.report["rows"].pop(3)
        self.assertEqual(failures(compare(self.report,self.report)),["SER","SER/pair"])
