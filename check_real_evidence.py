"""Check risky premises against the locked public decks, with no LLM calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import re
import hashlib
import httpx
from benchmark_real import PUBLIC,LOCK,download

CHECKS={
    "transit":[r"beban kerja",r"sterilisasi.{0,50}menurunkan",r"koridor\s*5"],
    "speech":[r"whisper",r"lstm",r"isi audio"],
    "churn":[r"\bdwe\b",r"\bdwg\b",r"total days with event",r"durasi minimal",r"current month",r"previous month"],
    "borrower":[r"prediksi",r"forecast",r"memprediksi"],
    "advert":[r"kasus yang jarang",r"akurasi",r"\bcart\b",r"keberhasilan fungsi"]
}


def main():
    with TemporaryDirectory() as d, httpx.Client(timeout=30) as client:
        for label,repo,name in PUBLIC:
            if label not in LOCK:
                continue
            data=download(client,repo,name)
            if hashlib.sha256(data).hexdigest()!=LOCK[label]:
                raise ValueError(label)
            path=Path(d)/"deck.pptx"
            path.write_bytes(data)
            with ZipFile(path) as deck:
                texts=[]
                for part in deck.namelist():
                    if not re.fullmatch(r"ppt/slides/slide[0-9]+.xml",part):
                        continue
                    root=ET.fromstring(deck.read(part))
                    text=" ".join("".join(n.text or "" for n in p.findall(".//{*}t"))
                                  for p in root.findall(".//{*}p"))
                    texts.append(" ".join(text.lower().split()))
            for pat in CHECKS[label]:
                hits=[(s,m) for s in texts for m in re.finditer(pat,s)]
                print("CHECK",label,pat,len(hits),flush=True)
                if hits and pat in (r"\bdwe\b",r"\bdwg\b",r"sterilisasi.{0,50}menurunkan",r"beban kerja",r"isi audio"):
                    s,m=hits[0]
                    print("CONTEXT",label,s[max(0,m.start()-28):m.end()+34],flush=True)


if __name__=="__main__":
    main()
