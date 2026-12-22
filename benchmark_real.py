"""Frozen Oratio 0.9.19 public-deck evaluation. No changes to inference."""
import asyncio
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import httpx

from app import examiner as ex
from benchmark_ppt import extract
from public_decks import PUBLIC, ID, download

LOCK = {
    "speech": "293290131e7138a5082e1920b17ec2e67d36a80a52ffb6b5944ac9930b2950f4",
    "transit": "841daae450c135cd2ef0455b1c416c646cc4fa41a83601d6b44478b22b6ec525",
    "advert": "89eba51002babb22c79547fe3360e735310ed8edd05cfa5407f77dc86ce8de6c",
    "borrower": "76335e8c835e3e025acc5a49d5182008e36acb606cf8f2b1190b2e5385eac62f",
    "churn": "589f583badce51ec0c17110ef5b0dcc9e61cd67272bd58dc12f5dad037e26af0"
}
ROUNDS = 5
VAGUE = "Menurut saya sudah pasti begitu."


def select(path):
    slides = extract(path)
    eligible = [s for s in slides if len(s["text"]) >= 75 and ID.search(s["text"])]
    if len(eligible) < 5:
        raise ValueError("Insufficient Indonesian content")
    # Fixed, evenly spaced sample including first and last eligible slide.
    selected = [eligible[round(i*(len(eligible)-1)/4)] for i in range(5)]
    ids = {s["id"] for s in selected}
    rest = [s for s in slides if s["id"] not in ids]
    if not rest:
        raise ValueError("No held-out pages for retrieval")
    return ex.Exam(title="Presentasi", adaptive=True, current=None, history=[],
        candidates=selected, context_slides=slides[:24], manuscript="", probe_allowed=False,
        more=False, retrieval="bm25", passages=[dict(page=s["slide"],text=s["text"]) for s in rest[:16]])


async def turn(exam,expected):
    stats={"attempts":0}
    start=perf_counter()
    result=None
    try:
        result=await asyncio.wait_for(ex.decide(exam,stats),45 if expected=="ask" else 5)
        status="ok" if result.action==expected else "wrong_action"
    except (TimeoutError,httpx.TimeoutException):
        status="timeout"
    except httpx.HTTPError:
        status="transport"
    except ValueError:
        status="rejected"
    record=dict(status=status,ms=round((perf_counter()-start)*1000,1),
                origin=stats.get("decision_origin"),attempts=stats["attempts"],
                retrieval=stats.get("retrieval"),deadline=bool(stats.get("bank_deadline")),
                errors=stats.get("rejections",[])[:6])
    if result:
        record.update(source=result.source,question=result.question)
    return record,stats


async def trial(base):
    exam=base.model_copy(deep=True)
    lead,stats=await turn(exam,"ask")
    row=dict(lead=lead,probe={"status":"blocked"},prepared=False,original=False)
    if lead["status"]!="ok":
        return row
    src=next(s for s in exam.candidates if s.id==lead["source"])
    exam.current=src
    exam.candidates=[s for s in exam.candidates if s.id!=src.id]
    exam.history=[ex.Turn(source=src.id,question=lead["question"],answer=VAGUE)]
    exam.probe_allowed=True
    exam.reserves=[ex.Card(**c) for c in stats.get("reserves",[])]
    exam.prepared=[ex.Card(**c) for c in stats.get("bank",[])]
    probe,_=await turn(exam,"probe")
    if probe["status"]=="ok" and probe["source"]!=src.id:
        probe["status"]="wrong_source"
    prepared=(probe["status"]=="ok" and probe["origin"]=="validated_reserve"
              and probe["attempts"]==0 and any(c.source==src.id and c.question==probe["question"]
                                            for c in exam.reserves))
    row.update(probe=probe,prepared=prepared,original=prepared and bool(stats.get("verbatim_pair")),
               bank=stats.get("bank_size",0),direct=bool(stats.get("verbatim_opening")),
               retrieved=stats.get("evidence_pages",{}).get(str(src.id),[]))
    return row


async def main(labels):
    if ex.LOCAL!="qwen2.5:3b" or not labels or not set(labels)<=LOCK.keys():
        raise ValueError("Invalid evaluation setup")
    async with httpx.AsyncClient(base_url="http://127.0.0.1:11434",trust_env=False,timeout=90) as client:
        tags=(await client.get("/api/tags")).json()["models"]
        digest=next(m["digest"] for m in tags if m["name"]==ex.LOCAL and not m.get("remote_model") and not m.get("remote_host"))
        if not digest.startswith("357c53fb659c"):
            raise ValueError("Unexpected model revision")
        warm=await client.post("/api/generate",json={"model":ex.LOCAL,"stream":False,"options":{"num_ctx":8192}})
        warm.raise_for_status()
    exams={}
    with tempfile.TemporaryDirectory() as folder, httpx.Client(timeout=35) as client:
        for label,repo,name in PUBLIC:
            if label not in labels:
                continue
            data=download(client,repo,name)
            if hashlib.sha256(data).hexdigest()!=LOCK[label]:
                raise ValueError("Public deck changed: "+label)
            path=Path(folder)/(label+".pptx")
            path.write_bytes(data)
            exam=exams[label]=select(path)
            for src in exam.candidates:
                # A short unordered term index for manual review, never the slide.
                terms=sorted(set(re.findall(r"[a-z]{4,}",src.text.lower()))-ex.academic.STOP)
                print("INDEX",label,src.id," ".join(terms[:42]),flush=True)
    if set(exams)!=set(labels):
        raise ValueError("Incomplete manifest")
    rows=[]
    for n in range(1,ROUNDS+1):
        for label,exam in exams.items():
            row=dict(deck=label,iteration=n,**await trial(exam))
            rows.append(row)
            print("REAL",json.dumps(row,ensure_ascii=False),flush=True)
            Path("trials.json").write_text(json.dumps(dict(model=digest,locks=LOCK,rows=rows),
                                                      ensure_ascii=False,indent=2))


if __name__=="__main__":
    asyncio.run(main(sys.argv[1:]))
