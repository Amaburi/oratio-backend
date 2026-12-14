"""Local loopback transport smoke test with a synthetic tone. No research metrics."""
import json
import numpy as np
from websockets.sync.client import connect

if __name__ == '__main__':
    with connect('ws://127.0.0.1:8000/v1/ser',open_timeout=5) as ws:
        for i, amplitude in enumerate((0,3000)):
            ws.send(json.dumps(dict(session_id='probe',turn_id='demo',seq=i,
                record_start_ms=i*1250,chunk_ready_ms=i*1250+2500,
                student_speaking=True,speech_ok=True)))
            wave = amplitude*np.sin(np.arange(40000)*2*np.pi*220/16000)
            ws.send(wave.astype('<i2').tobytes())
            result = json.loads(ws.recv(timeout=30))
            print(result['seq'],result['status'])
            if result['status'] not in (('low_signal',) if i==0 else ('model_unavailable','ok')):
                raise SystemExit(1)
