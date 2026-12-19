import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from app.main import create_app
from app.evaluation import Pilot, summarize, sus
from app.h1 import verify, REV
from app.audio import LABELS,prepare

base=dict(session_id='demo',turn_id='a',seq=0,student_speaking=True,speech_ok=True,
          record_start_ms=0,chunk_ready_ms=2500)
pcm=np.tile(np.array([-2000,2000],dtype='<i2'),20000).tobytes()


def ask(ws, raw=pcm, **kwargs):
    ws.send_json(base|kwargs)
    ws.send_bytes(raw)
    return ws.receive_json()


class Service(unittest.TestCase):
    def setUp(self):
        self.app=create_app(lambda z:([.3,.2,.5],10,20))
        self.c=self.enterContext(TestClient(self.app))
        self.ws=self.enterContext(self.c.websocket_connect('/v1/ser'))

    def test_inference(self):
        r=ask(self.ws)
        self.assertEqual(r['status'],'ok')
        self.assertAlmostEqual(r['negative_score'],.8)
        self.assertEqual(ask(self.ws)['status'],'stale')
        z,_=prepare(pcm)
        self.assertAlmostEqual(z.std(),1)
        self.assertAlmostEqual(z.mean(),0)

    def test_gates(self):
        for i,(raw,opts,status) in enumerate([
            (bytes(80000),{},'low_signal'),(b'\xff\x7f\x00\x80'*20000,{},'clipping'),
            (pcm,dict(student_speaking=False),'not_student'),
            (pcm,dict(speech_ok=False),'speech_unverified')]):
            r=ask(self.ws,raw,seq=i,**opts)
            self.assertEqual(r['status'],status)
            self.assertNotIn('probabilities',r)

    def test_wrong_size(self):
        with self.assertRaises(WebSocketDisconnect):
            ask(self.ws,b'x')

    def test_turn(self):
        ask(self.ws)
        with self.assertRaises(WebSocketDisconnect):
            ask(self.ws,turn_id='b')

    def test_unavailable(self):
        with patch.dict('os.environ',H1_CHECKPOINT=''),TestClient(create_app()) as c:
            self.assertFalse(c.get('/health').json()['ready'])
            with c.websocket_connect('/v1/ser') as ws:
                self.assertEqual(ask(ws)['status'],'model_unavailable')

    def test_invalid_output(self):
        self.app.state.predict=lambda x:([0,0,float('nan')],1,2)
        self.assertEqual(ask(self.ws)['status'],'inference_failed')

    def test_origin(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.c.websocket_connect('/v1/ser',headers={'origin':'https://example.org'}):
                pass

    def test_checkpoint(self):
        ck=dict(arm='H1',seed=42,epoch=10,state={},labels=LABELS,revision=REV)
        verify(ck)
        with self.assertRaises(ValueError):
            verify(ck|dict(epoch=9))

    def test_metrics(self):
        row=base|dict(status='ok',sent_ms=2510,received_ms=2700,response_ms=3500,
                      feature_ms=50,inference_ms=30,server_ms=100)
        m=summarize([row])
        self.assertEqual(m['processing']['pass_pct'],0)
        self.assertEqual(m['end_to_end']['p95'],3500)
        self.assertEqual(m['roundtrip_residual']['median'],90)

    def test_sus(self):
        self.assertEqual(sus([5,1]*5),100)
        self.assertEqual(sus([1,5]*5),0)
        with self.assertRaises(ValueError):
            sus([3]*9)

    def test_pilot(self):
        rule=Pilot(.8,2,5000)
        def decide(i,turn='a',**opts):
            t=2500+i*1250
            return rule.decide(dict(turn_id=turn,seq=i,chunk_ready_ms=t,
                negative_score=.8,status='ok')|opts,turn,t+10)
        self.assertEqual(decide(0),'pending')
        self.assertEqual(decide(0),'ignore')
        self.assertEqual(decide(2),'pending')
        self.assertEqual(decide(3,status='low_signal'),'hold')
        self.assertEqual(decide(4),'pending')
        self.assertEqual(decide(5,'b'),'pending')
        self.assertEqual(decide(6,'b'),'smile')
        self.assertEqual(decide(7,'b'),'cooldown')

class Startup(unittest.TestCase):
    def test_checkpoint_warmed_before_ready(self):
        with patch.dict('os.environ', H1_CHECKPOINT='fixture.pt'), patch('app.main.load') as load:
            load.return_value.return_value = ([.3, .4, .3], 1, 2)
            with TestClient(create_app()) as client:
                self.assertTrue(client.get('/health').json()['ready'])
                load.assert_called_once_with('fixture.pt')
                predict = load.return_value
                self.assertEqual(predict.call_count, 1)
                self.assertEqual(predict.call_args.args[0].shape, (40000,))
