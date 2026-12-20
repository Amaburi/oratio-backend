"""Local-only slide bank and vague-answer smoke test for text PPTX."""
import asyncio
import json
from datetime import datetime
from pathlib import Path
import posixpath
import re
import sys
from time import perf_counter
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import httpx
from app.examiner import Exam, decide, substantive
from benchmark import fixture


def extract(path):
    sources = []
    with ZipFile(path) as deck:
        def xml(name):
            if deck.getinfo(name).file_size > 4_000_000:
                raise ValueError("XML slide terlalu besar")
            return ET.fromstring(deck.read(name))
        rel = {r.attrib["Id"]: r.attrib["Target"] for r in
               xml("ppt/_rels/presentation.xml.rels") if r.get("TargetMode") != "External"}
        for page, node in enumerate(xml("ppt/presentation.xml").findall(".//{*}sldId"), 1):
            if page > 300:
                break
            key = next(k for k in node.attrib if k.endswith("}id"))
            name = posixpath.normpath(posixpath.join("ppt", rel[node.attrib[key]])).lstrip("/")
            if not name.startswith("ppt/slides/"):
                continue
            root = xml(name)
            paragraphs = root.findall(".//{*}p") or [root]
            lines = [" ".join("".join(t.text or "" for t in p.findall(".//{*}t")).split())
                     for p in paragraphs]
            if paragraphs == [root]:
                lines = [t.text or "" for t in root.findall(".//{*}t")]
            lines = [line for line in lines if line.strip()]
            if any(re.match(r"^(terima kasih|thank you)\b",line,re.I) for line in lines[:2]):
                continue
            if page == 1 and any(re.search(r"\b(disusun oleh|dosen pembimbing|program studi)\b",line,re.I)
                                 for line in lines):
                continue
            # A repeated identity footer must not invalidate the body of the slide.
            text = " ".join(line for line in lines if not re.fullmatch(r"\d{1,3}",line)
                            and not re.search(r"\b(nim|nip|nomor mahasiswa|disusun oleh|dosen pembimbing|\d{10,16})\b",line,re.I))
            if not substantive(text) or len(text) < 30:
                continue
            sources.append(dict(id=page,slide=page,text=text[:600]))
    if not sources:
        raise ValueError("Tidak ada slide teks yang cukup panjang")
    return sources


def read_report(path):
    from pypdf import PdfReader
    from app.examiner import Passage
    pages = PdfReader(path).pages
    if len(pages)>300:
        raise ValueError("Maksimal 300 halaman")
    chunks = []
    for page, pdf in enumerate(pages,1):
        text = " ".join((pdf.extract_text() or "").split())
        for start in range(0,len(text),420):
            part = text[start:start+520].strip()
            if len(part)>=45:
                chunks.append(Passage(page=page,text=part))
    if not chunks:
        raise ValueError("PDF tidak memuat teks yang terbaca")
    return chunks


def shortlist(exam, chunks):
    from app.rag import bm25
    docs = [p.text for p in chunks]
    queries = [s.text for s in exam.candidates]
    if exam.history:
        queries = [exam.history[-1].question+" "+exam.history[-1].answer,exam.current.text]
    ordered = [(-bm25(q,docs)).argsort(kind="stable")[:16] for q in queries]
    unique = dict.fromkeys(i for group in zip(*ordered) for i in group)
    return [chunks[i] for i in list(unique)[:16]]


def transfer_controls():
    # Unrelated to the uploaded ERP report. Do not send its excerpts to these cases.
    for label,answer,expected in [
        ("detail","Kami memisahkan penutur data latih dan data uji. Kami menguji empat penutur secara bergantian dan mencatat hasil tiap penutur.","ask"),
        ("vague","Menurut saya pembagian penutur sudah pasti benar.","probe"),
        ("missing","Kami memisahkan penutur data latih dan data uji tetapi belum melakukan pengujian.","probe"),
        ("conflict","Penutur data uji tidak dipisahkan dari data latih karena akurasi meningkat.","probe"),
        ("end","Kami memisahkan penutur data latih dan data uji. Kami menguji empat penutur secara bergantian dan mencatat hasil tiap penutur.","finish"),
    ]:
        source=dict(id=1,slide=1,text="Penutur data uji dipisahkan dari data latih.")
        candidates=[dict(id=2,slide=2,text="Latensi diukur pada beberapa perangkat.")]
        prepared=[dict(source=2,question="Bagaimana Anda mengukur latensi saat beban perangkat meningkat?")]
        yield label, Exam(adaptive=True,title="Evaluasi emosi suara",current=source,
            history=[dict(source=1,question="Bagaimana Anda mencegah kebocoran penutur antara data latih dan data uji?",answer=answer)],
            manuscript="",probe_allowed=True,more=False,candidates=[] if label=="end" else candidates,
            prepared=[] if label=="end" else prepared), expected


def replay_questions(rows, slides):
    """Recover the exact source excluded from each earlier follow-up candidate list."""
    from app.examiner import Card
    fixed = {}
    for start in range(0,len(slides),5):
        ids = {s["slide"] for s in slides[start:start+5]}
        matches = set()
        for row in rows:
            if row.get("case") != "ppt" or row.get("stage") != "route":
                continue
            others = set(row["slides"])
            if others < ids and len(ids - others)==1:
                source = next(iter(ids-others))
                if row.get("source",source) != source:
                    raise ValueError("Sumber pertanyaan acuan tidak konsisten")
                matches.add((source,row["input_question"]))
        if len(matches)!=1:
            raise ValueError(f"Pertanyaan acuan tidak cocok dengan kelompok slide {sorted(ids)}")
        source,question = matches.pop()
        fixed[start] = Card(source=source,question=question)
    return fixed


async def run(path, report=None, rounds=1, transfer=False, replay=None, auto_only=False, digest=None, hybrid_local=False, single_suite=False, controls=True):
    from app import examiner, hybrid
    from uuid import uuid4
    if hybrid_local:
        async with httpx.AsyncClient(timeout=5,trust_env=False) as client:
            digests = await hybrid.inventory(client)
        auto_only = True
    slides = extract(path)
    title = path.stem.replace("_"," ")[:150]
    width = max(12,min(120,1750//len(slides)-5))
    overview = "\n".join(f"{s['slide']} {s['text'][:width]}" for s in slides)[:1800]
    rows = []
    chunks = read_report(report) if report else []
    modes = ["none"]
    if chunks:
        from app.rag import embed
        modes.append("bm25")
        try:
            embed(["query: pengujian"])
            modes.extend(["hybrid","auto"])
        except (ImportError,OSError,RuntimeError,ValueError) as err:
            print("Hybrid dilewati. Jalankan python prepare_rag.py",type(err).__name__)
    if auto_only:
        modes = ["auto"] if chunks else ["none"]
    out = Path("oratio-ppt-09122-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".json")
    async def test(exam, case="ppt", expected=None):
        if case in ("ppt","live_pair"):
            n = min(24,len(slides))
            exam.context_slides = [examiner.Source(**slides[round(i*(len(slides)-1)/max(1,n-1))]) for i in range(n)]
        exam.retrieval = mode
        if mode != "none":
            exam.rag_session = sessions[mode]
            exam.passages = shortlist(exam,chunks)
        row = {"engine":examiner.LOCAL,"digest":digest,"replay":bool(replay),"round":iteration+1, "requested":mode,"case":case, "expected":expected, "version":"0.9.12.2","attempts":0, "slides":[s.slide for s in exam.candidates]}
        if hybrid_local:
            row["engine"] = hybrid.LIVE if exam.history else hybrid.PLAN
            row["digest"] = digests[row["engine"]]
            row["hybrid_local"] = True
            if case=="live_pair":
                row["replay"] = False
        if single_suite:
            row["single_suite"]=True
            row["replay"]=bool(replay and case=="ppt" and exam.history)
        if exam.history:
            row["input_question"] = exam.history[-1].question
        start = perf_counter()
        result = None
        try:
            task = hybrid.run(exam,row,decide) if hybrid_local else decide(exam,row)
            result = await asyncio.wait_for(task, 45 if not exam.history else 5)
            if expected:
                row["action_matches"] = result.action == expected
            row.update(status="valid", action=result.action, question=result.question, source=result.source)
        except (TimeoutError, httpx.TimeoutException):
            row.update(status="timeout")
        except ValueError:
            row.update(status="rejected")
        except httpx.HTTPError:
            row.update(status="transport")
        if expected:
            row.setdefault("action_matches",False)
        row["used_reserve"] = bool(row.get("reserve_used"))
        row["direct_model_success"] = row["status"]=="valid" and row.get("decision_origin")=="model"
        if result and result.question:
            row["academic_review"] = dict(depth=None,grounded=None,critical=None,answer_on_slide=None,
                                          reviewer_notes="",origin=row.get("decision_origin"))
        row["elapsed_ms"] = round((perf_counter()-start)*1000)
        rows.append(row)
        print(row["status"],row.get("question",row.get("rejections")),flush=True)
        out.write_text(json.dumps(rows,ensure_ascii=False,indent=2))
        return result
    # Every arm receives the same first valid question, even after a failed plan.
    sessions = {m:uuid4().hex for m in modes}
    fixed = replay_questions(json.loads(replay.read_text()),slides) if replay else {}
    for iteration in range(rounds):
        order = modes[iteration%len(modes):]+modes[:iteration%len(modes)]
        for start in range(0,len(slides),5):
            exam = Exam(title=title,overview=overview,adaptive=True,cloud=False,candidates=slides[start:start+5],
                        current=None,history=[],manuscript="",probe_allowed=False,more=False)
            reserves = {}
            for mode in order:
                print("Putaran",iteration+1,mode,flush=True)
                generated = await test(exam.model_copy(deep=True))
                reserves[mode] = rows[-1].get("reserves",[])
                if (hybrid_local or single_suite) and generated:
                    src = next(s for s in exam.candidates if s.id==generated.source)
                    await test(Exam(title=exam.title,overview=overview,adaptive=True,current=src,
                        candidates=[s for s in exam.candidates if s!=src],prepared=rows[-1].get("bank",[]),
                        reserves=reserves[mode],history=[dict(source=src.id,question=generated.question,
                        answer="Menurut saya sudah pasti begitu.")],manuscript="",probe_allowed=True,
                        more=False),"live_pair","probe")
                if generated:
                    fixed.setdefault(start,generated)
            first = fixed.get(start) if not single_suite or replay else None
            if first:
                current = next(s for s in exam.candidates if s.id==first.source)
                for mode in order:
                    await test(Exam(title=exam.title, overview=overview, adaptive=True,cloud=False,current=current,reserves=[] if replay else reserves[mode],
                                    candidates=[s for s in exam.candidates if s!=current],
                                    history=[dict(source=current.id,question=first.question,
                                                  answer="Menurut saya sudah pasti begitu.")],
                                    manuscript="",probe_allowed=True,more=False))
        for mode in (order if controls else []):
            # ERP controls are reported separately.
            for name, answer, expected in [
                ("vague", None, "probe"), ("specific", None, "ask"),
                ("wrong", "Dua pengajuan boleh memakai nomor dokumen yang sama karena nomor tidak harus unik.", "probe"),
                ("contradictory", "Nomor dokumen selalu unik, tetapi dua pengajuan dapat menyimpan nomor dokumen yang sama.", "probe"),
            ]:
                control = fixture(name if answer is None else "vague")
                if answer:
                    control.history[-1].answer = answer
                print("Kontrol ERP",name,flush=True)
                await test(control, "control_"+name, expected)
        if transfer:
            mode = "none"
            for label, exam, expected in transfer_controls():
                await test(exam, "transfer_"+label, expected)
    print(out)
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("slides",type=Path)
    parser.add_argument("report",type=Path,nargs="?")
    parser.add_argument("--rounds",type=int,choices=range(1,11),default=2)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--compare-local", action="store_true")
    parser.add_argument("--hybrid-local",action="store_true")
    args = parser.parse_args()
    if args.hybrid_local and (args.compare_local or not args.replay):
        parser.error("--hybrid-local memerlukan --replay dan dijalankan tanpa --compare-local")
    if not args.compare_local:
        asyncio.run(run(args.slides,args.report,args.rounds,transfer=True,replay=args.replay,hybrid_local=args.hybrid_local))
    else:
        if not args.replay:
            parser.error("--compare-local memerlukan --replay JSON benchmark sebelumnya")
        from compare_local_ppt import compare
        compare(args,run)
