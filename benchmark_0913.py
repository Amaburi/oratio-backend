"""v0.9.13. Synthetic decks only. Requires an installed local qwen2.5:3b."""
import asyncio
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
from app import examiner as ex
from benchmark_consistency import DECKS, make_deck
from benchmark_ppt import extract, transfer_controls

MODEL = "qwen2.5:3b"
DECKS_13 = {**DECKS, "Dokumen": [
    "Nomor dokumen unik dibuat otomatis untuk setiap pengajuan.",
    "Persetujuan bertahap dicatat dalam jejak audit saat isi dokumen berubah.",
    "Impor Excel mengisi formulir dan menghasilkan PDF sesuai templat.",
    "Kontrol akses membatasi persetujuan sesuai peran pengguna.",
    "Pengujian fungsional memeriksa aturan bisnis dan penolakan akses.",
]}
PASSAGES = {
    "Dokumen": "Pengajuan bisa datang bersamaan. Dokumen dapat direvisi selama proses persetujuan.",
    "SER": "Rekaman berasal dari empat penutur. Evaluasi membedakan kinerja per rekaman dan per segmen.",
    "Banjir": "Sensor di wilayah dataran rendah dan perbukitan memiliki jarak antarstasiun yang berbeda.",
}


async def trial(exam, label, expected, rows):
    stats = {"attempts": 0}
    start = perf_counter()
    decision = None
    try:
        decision = await asyncio.wait_for(ex.decide(exam, stats), 5 if exam.history else 45)
        status = "valid" if decision.action == expected else "wrong_action"
    except (TimeoutError, httpx.TimeoutException):
        status = "timeout"
    except httpx.HTTPError:
        status = "transport"
    except ValueError:
        status = "rejected"
    row = dict(case=label, expected=expected, status=status, live=bool(exam.history),
               ms=round(1000*(perf_counter()-start),2), stats=stats,
               decision=decision.model_dump() if decision else None)
    rows.append(row)
    print("TRIAL",label,status,row["ms"],stats.get("decision_origin"),stats.get("policy_reason"),
          stats.get("rejections"),row["decision"],flush=True)
    if not exam.history:
        print("ORIGIN",label,stats.get("verbatim_opening"),stats.get("verbatim_pair"),
              stats.get("method_rejections"),stats.get("method_probe_errors"),stats.get("probe_recovery"),stats.get("probe_recovery_ms"),stats.get("bank_deadline"),stats.get("complete_slots"),flush=True)
    return decision,stats


def summary(rows):
    live = [r for r in rows if r["live"]]
    plans = [r for r in rows if not r["live"]]
    times = sorted(r["ms"] for r in live)
    return dict(plans=len(plans),
        traced=sum("verbatim_opening" in r.get("stats",{}) for r in plans),
        verbatim_openings=sum(bool(r.get("stats",{}).get("verbatim_opening")) for r in plans),
        verbatim_pairs=sum(bool(r.get("stats",{}).get("verbatim_pair")) for r in plans), openings=sum(r["status"]=="valid" for r in plans),
        pairs=sum(r["case"].endswith("/pair") and r["status"]=="valid" for r in live),
        turns=len(live), correct_actions=sum(r["status"]=="valid" for r in live),
        correct_under_3s=sum(r["status"]=="valid" and r["ms"]<=3000 for r in live),
        p95_observed_ms=times[math.ceil(len(times)*.95)-1] if times else None,
        timeouts=sum(r["status"]=="timeout" for r in rows),
        rejected=sum(r["status"]=="rejected" for r in rows))


async def main(output, decks=None, passages=None, controls=True):
    async with httpx.AsyncClient(base_url="http://127.0.0.1:11434",trust_env=False,timeout=90) as client:
        tag = next((m for m in (await client.get("/api/tags")).json()["models"]
                    if m["name"]==MODEL and not m.get("remote_host") and not m.get("remote_model")),None)
        if not tag or ex.LOCAL!=MODEL:
            raise RuntimeError("Local Qwen 2.5 3B required")
        print("MODEL",tag["digest"],flush=True)
        warm = await client.post("/api/generate",json={"model":MODEL,"stream":False,"options":{"num_ctx":8192}})
        warm.raise_for_status()
    rows=[]
    with TemporaryDirectory() as d:
        for name, texts in (DECKS_13 if decks is None else decks).items():
            path=Path(d)/(name+".pptx")
            make_deck(path,texts)
            sources=[ex.Source(**s) for s in extract(path)]
            exam=ex.Exam(title=name,adaptive=True,current=None,history=[],candidates=sources,
                context_slides=sources,manuscript="",probe_allowed=False,more=False,
                passages=[ex.Passage(page=1,text=(PASSAGES if passages is None else passages)[name])],retrieval="bm25")
            lead,stats=await trial(exam,name,"ask",rows)
            if lead and lead.action=="ask":
                exam.current=next(s for s in sources if s.id==lead.source)
                exam.candidates=[s for s in sources if s.id!=lead.source]
                exam.reserves=[ex.Card(**c) for c in stats.get("reserves",[])]
                exam.prepared=[ex.Card(**c) for c in stats.get("bank",[])]
                exam.probe_allowed=True
                exam.history=[ex.Turn(source=lead.source,question=lead.question,answer="Menurut saya sudah pasti begitu.")]
                await trial(exam,name+"/pair","probe",rows)
    if controls:
        await run_controls(rows)
    print("SUMMARY",summary(rows),flush=True)
    output.write_text(json.dumps(dict(model=tag["digest"],summary=summary(rows),rows=rows),ensure_ascii=False,indent=2))


async def run_controls(rows):
    for name,exam,expected in transfer_controls():
        exam.context_slides=[exam.current,*exam.candidates]
        await trial(exam,name,expected,rows)
    src=ex.Source(id=1,slide=1,text="Latensi diukur pada perangkat uji. Latensi 250 ms.")
    for name,answer in [
        ("planned","Kami akan menguji latensi pada perangkat uji menggunakan tiga skenario jaringan."),
        ("correction","Bukan begitu, Pak."),
        ("metric","Latensi 500 ms."),
        ("target","Target latensi 500 ms pada perangkat uji."),
    ]:
        exam=ex.Exam(title="Latensi",adaptive=True,current=src,candidates=[],context_slides=[src],
            history=[ex.Turn(source=1,question="Bagaimana Anda mengukur latensi pada perangkat uji?",answer=answer)],
            manuscript="",probe_allowed=True,more=False)
        await trial(exam,name,"probe",rows)


if __name__=="__main__":
    asyncio.run(main(Path(sys.argv[1])))
