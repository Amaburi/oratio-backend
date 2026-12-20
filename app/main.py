import asyncio
import os
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from .audio import RATE, WINDOW, HOP, prepare, probabilities
from .h1 import load
from .dialogue import register


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    session_id: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,64}$')
    turn_id: str = Field(pattern=r'^[a-zA-Z0-9_-]{1,64}$')
    seq: int = Field(ge=0, le=2147483647)
    record_start_ms: float = Field(ge=0, le=1e12)
    chunk_ready_ms: float = Field(ge=0, le=1e12)
    student_speaking: bool
    speech_ok: bool


def warmup(predict):
    """Initialize kernels before admitting student audio. Never log this synthetic window."""
    import numpy as np
    tone = np.sin(np.arange(WINDOW) * (2 * np.pi * 220 / RATE))
    values, _, _ = predict((tone * np.sqrt(2)).astype(np.float32))
    probabilities(values)


def create_app(injected=None):
    @asynccontextmanager
    async def lifespan(api):
        path = os.getenv('H1_CHECKPOINT')
        api.state.predict = injected or (await run_in_threadpool(load,path) if path else None)
        if path and injected is None:
            await run_in_threadpool(warmup, api.state.predict)
        api.state.lock = asyncio.Lock()
        yield

    api = FastAPI(title="Oratio SER", version="0.9.12.1", lifespan=lifespan)
    origins = set(os.getenv('ORATIO_ORIGINS', 'http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173').split(','))
    register(api, origins)

    @api.get('/health')
    def health():
        return dict(ready=api.state.predict is not None, model='test' if injected else 'H1_42',
                    rate=RATE, samples=WINDOW, hop=HOP, encoding='pcm_s16le_mono')

    @api.websocket('/v1/ser')
    async def ser(ws:WebSocket):
        origin = ws.headers.get('origin')
        if origin is not None and origin not in origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        last, turn = -1, None
        try:
            while True:
                head = await asyncio.wait_for(ws.receive(), 60)
                if head['type']=='websocket.disconnect':
                    return
                if not head.get('text') or len(head['text'])>1024:
                    raise ValueError()
                c = Chunk.model_validate_json(head['text'])
                if not 2490 <= c.chunk_ready_ms-c.record_start_ms <= 3000:
                    raise ValueError()
                if turn is None:
                    turn = (c.session_id,c.turn_id)
                if turn != (c.session_id,c.turn_id):
                    raise ValueError()
                packet = await asyncio.wait_for(ws.receive(), 5)
                if packet['type']=='websocket.disconnect':
                    return
                raw = packet.get('bytes') or b''
                t = perf_counter()
                z, reason = prepare(raw)
                result = c.model_dump()
                if c.seq <= last:
                    reason = 'stale'
                elif not c.student_speaking:
                    reason = 'not_student'
                elif not c.speech_ok:
                    reason = 'speech_unverified'
                last = max(last,c.seq)
                if not reason:
                    if api.state.predict is None:
                        reason = 'model_unavailable'
                    elif api.state.lock.locked():
                        reason = 'busy'
                    else:
                        try:
                            async with api.state.lock:
                                values, features, infer = await run_in_threadpool(api.state.predict,z)
                            p = probabilities(values)
                            result.update(probabilities=p,negative_score=p['anger']+p['sadness'],
                                          feature_ms=features,inference_ms=infer)
                        except Exception:
                            reason = 'inference_failed'
                result.update(status=reason or 'ok', server_ms=(perf_counter()-t)*1000)
                await ws.send_json(result)
                del raw,packet,z
        except WebSocketDisconnect:
            return
        except (ValidationError,ValueError,asyncio.TimeoutError):
            await ws.close(code=1008, reason='invalid_frame_or_timeout')
    return api


app = create_app()
