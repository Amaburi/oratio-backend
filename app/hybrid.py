"""Opt-in sequential local examiner. No installs or persistent model changes."""
import asyncio
from contextvars import ContextVar
from time import perf_counter
import httpx

PLAN = "qwen3:4b"
LIVE = "qwen2.5:3b"
BASE = "http://127.0.0.1:11434/api/"
active = ContextVar("oratio_local_model", default=None)


async def inventory(client):
    response = await client.get(BASE+"tags")
    response.raise_for_status()
    local = {m["name"]:m.get("digest") for m in response.json()["models"]
             if not m.get("remote_model") and not m.get("remote_host")}
    for name in (LIVE,PLAN):
        if name not in local:
            raise ValueError("Model lokal tidak tersedia: "+name)
    return {name:local[name] for name in (LIVE,PLAN)}


async def snapshot(client, stats, phase):
    response = await client.get(BASE+"ps")
    response.raise_for_status()
    models = response.json()["models"]
    names = {m.get("name") or m.get("model") for m in models}
    stats.setdefault("ollama_snapshots",{})[phase] = {
        "loaded": sorted(names & {PLAN,LIVE}),
        "all_model_bytes":sum(m.get("size",0) for m in models)}
    return names


async def switch(client, target, stats):
    start = perf_counter()
    previous = LIVE if target==PLAN else PLAN
    names = await snapshot(client,stats,"before_"+target)
    if previous in names:
        response = await client.post(BASE+"generate",json={"model":previous,"keep_alive":0,"stream":False})
        response.raise_for_status()
        for _ in range(20):
            names = await snapshot(client,stats,"released_"+previous)
            if previous not in names:
                break
            await asyncio.sleep(.1)
        else:
            raise TimeoutError("model_still_loaded")
    if target == LIVE and LIVE not in names:
        response = await client.post(BASE+"chat",json=dict(model=LIVE,messages=[],
            stream=False,keep_alive="15m",options={"num_ctx":8192}))
        response.raise_for_status()
    stats["prepare_"+target+"_ms"]=round((perf_counter()-start)*1000)


async def run(exam, stats, decide):
    if exam.cloud or not exam.adaptive:
        raise ValueError("hybrid_local_only")
    model = LIVE if exam.history else PLAN
    stats["route_model"] = model
    token = active.set(model)
    try:
        if exam.history:
            return await decide(exam,stats)
        async with httpx.AsyncClient(timeout=12,trust_env=False) as client:
            stats["local_digests"] = await inventory(client)
            await switch(client,PLAN,stats)
            start = perf_counter()
            try:
                return await decide(exam,stats)
            finally:
                stats["planning_ms"] = round((perf_counter()-start)*1000)
                if not asyncio.current_task().cancelling():
                    try:
                        await switch(client,LIVE,stats)
                        await snapshot(client,stats,"ready")
                    except (TimeoutError,httpx.HTTPError,ValueError,KeyError,TypeError) as exc:
                        stats["switch_error"] = type(exc).__name__
    finally:
        active.reset(token)
