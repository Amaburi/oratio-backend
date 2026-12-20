"""One local model, isolated decks, two independent measures of question quality."""
import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from app import examiner
from benchmark_ppt import run
from review_ppt import summary

DECKS = {
    "SER": [
        "Pengenalan emosi suara bahasa Indonesia menggunakan HuBERT pada rekaman INESCO.",
        "Penutur data latih dipisahkan dari penutur data uji untuk mengukur generalisasi.",
        "Audio diproses dalam jendela 2,5 detik dengan tumpang tindih 50 persen.",
        "Macro F1 digunakan untuk membandingkan kinerja pengenalan tiga kelas emosi.",
        "Latensi diukur dari kesiapan potongan suara hingga tampilan prediksi diperbarui.",
    ],
    "Banjir": [
        "Pemetaan risiko banjir menggunakan curah hujan dan elevasi pada setiap kecamatan.",
        "Sensor curah hujan yang gagal merekam diganti dengan rerata stasiun terdekat.",
        "Metode interpolasi spasial dibandingkan dengan baseline rerata wilayah.",
        "Data uji berasal dari musim hujan berikutnya dan mencakup lokasi sensor yang sama.",
        "Evaluasi menggunakan recall kejadian banjir dan jumlah peringatan palsu.",
    ],
}

RUBRIC = {
    "grounded":"Klaim, angka dan peran komponen didukung materi.",
    "critical":"Meminta pembuktian, pilihan alternatif, batas kesimpulan atau dampak spesifik.",
    "answer_on_slide":"Jawaban lengkap bisa disalin langsung dari materi.",
    "depth":"0 hafalan atau keliru, 1 penjelasan, 2 uji bukti atau batas, 3 sintesis beberapa bukti.",
    "rule":"Nilai manual. Kosong berarti belum dinilai. Jangan menyamakan lolos validator dengan kualitas.",
}


def make_deck(path, texts):
    from pptx import Presentation
    deck=Presentation()
    for text in texts:
        slide=deck.slides.add_slide(deck.slide_layouts[1])
        slide.placeholders[1].text=text
    deck.save(path)


def report(rows):
    plans=[r for r in rows if r["case"]=="ppt" and not r.get("input_question")]
    questions=[r["question"].strip().lower() for r in plans if r.get("question")]
    pairs = [r for r in rows if r["case"]=="live_pair"]
    return summary(rows) | dict(
        lead_rule=sum(r.get("lead_origin")=="rule" for r in plans),
        lead_model=sum(r.get("lead_origin")=="model" for r in plans),
        lead_missing=sum(not r.get("lead_ready") for r in plans),
        end_to_end_rate=sum(bool(r.get("action_matches")) for r in pairs)/len(plans) if plans else None,
        plan_trials=len(plans),valid_plans=len(questions),
        plans_with_bank=sum(bool(r.get("bank")) for r in plans),
        unique_openings=len(set(questions)),additional_cards=sum(len(r.get("bank",[])) for r in plans),
        per_round=[dict(round=i,valid=sum(bool(r.get("question")) for r in plans if r["round"]==i),
                        trials=sum(r["round"]==i for r in plans)) for i in sorted({r["round"] for r in plans})])


async def suite(args):
    async with httpx.AsyncClient(trust_env=False,timeout=5) as client:
        res=await client.get("http://127.0.0.1:11434/api/tags")
        res.raise_for_status()
        model=next((x for x in res.json()["models"] if x["name"]=="qwen2.5:3b"
                    and not x.get("remote_model") and not x.get("remote_host")),None)
    if not model or examiner.LOCAL!="qwen2.5:3b":
        raise SystemExit("Perlu qwen2.5:3b lokal.")
    out=Path("oratio-consistency-09122-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".json")
    data=dict(model=examiner.LOCAL,rubric=RUBRIC,decks={})
    with TemporaryDirectory() as folder:
        cases=[(args.slides,args.report,args.replay,False)] + [(p,None,None,False) for p in args.extra]
        for label,texts in DECKS.items():
            path=Path(folder)/(label+".pptx")
            make_deck(path,texts)
            cases.append((path,None,None,True))
        for i,(path,pdf,replay,synthetic) in enumerate(cases):
            rows=await run(path,pdf,args.rounds,transfer=i==0,replay=replay,auto_only=True,
                           digest=model.get("digest"),single_suite=True,controls=i==0)
            key=str(i+1)+"-"+path.stem
            data["decks"][key]=dict(synthetic=synthetic,report_supplied=bool(pdf),
                                    summary=report(rows),rows=rows)
            temp=out.with_suffix(".tmp")
            temp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
            temp.replace(out)
            print(key,report(rows))
    print(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("slides",type=Path)
    parser.add_argument("report",type=Path,nargs="?")
    parser.add_argument("--extra",action="append",type=Path,default=[])
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--rounds",type=int,choices=range(2,11),default=2)
    asyncio.run(suite(parser.parse_args()))
