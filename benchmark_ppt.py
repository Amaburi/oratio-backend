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
from app.examiner import Exam, decide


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
            text = " ".join(" ".join(t.text or "" for t in xml(name).findall(".//{*}t")).split())
            if len(text) < 30 or re.match(r"^(agenda|terima kasih|daftar isi|referensi)\b",text,re.I):
                continue
            sources.append(dict(id=page,slide=page,text=text[:600]))
    if not sources:
        raise ValueError("Tidak ada slide teks yang cukup panjang")
    return sources


async def run(path):
    slides = extract(path)
    rows = []
    out = Path("oratio-ppt-0916-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".json")
    async def test(exam):
        row = {"version":"0.9.1.6","attempts":0, "slides":[s.slide for s in exam.candidates]}
        start = perf_counter()
        result = None
        try:
            result = await asyncio.wait_for(decide(exam,row), 45 if not exam.history else 5)
            row.update(status="valid", action=result.action, question=result.question, source=result.source)
        except (TimeoutError, httpx.TimeoutException):
            row.update(status="timeout")
        except ValueError:
            row.update(status="rejected")
        except httpx.HTTPError:
            row.update(status="transport")
        row["elapsed_ms"] = round((perf_counter()-start)*1000)
        rows.append(row)
        print(row["status"],row.get("question",row.get("rejections")),flush=True)
        out.write_text(json.dumps(rows,ensure_ascii=False,indent=2))
        return result
    for start in range(0,len(slides),5):
        exam = Exam(title="Simulasi sidang",adaptive=True,cloud=False,candidates=slides[start:start+5],
                    current=None,history=[],manuscript="",probe_allowed=False,more=False)
        first = await test(exam)
        if first:
            current = next(s for s in exam.candidates if s.id==first.source)
            await test(Exam(title=exam.title, adaptive=True,cloud=False, current=current,
                            candidates=[s for s in exam.candidates if s!=current],
                            history=[dict(source=current.id,question=first.question,
                                          answer="Menurut saya sudah pasti begitu.")],
                            manuscript="",probe_allowed=True,more=False))
    print(out)


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python benchmark_ppt.py FILE.pptx")
    asyncio.run(run(Path(sys.argv[1])))
