"""Fetch public PPTX as data only. No local user files or remote model API."""
import hashlib
import re
import zipfile
from pathlib import Path
from urllib.parse import quote

import httpx
from benchmark_ppt import extract

DSI="datascienceid/data-science-indonesia-bootcamp-2016"
PUBLIC=[
    ("speech","FaishalBayuPratama/Project_UAS_PSD_KELOMPOK17","Powerpoint PSD Kelompok 17.pptx"),
    ("poverty","Maulina2705/Analisis-Tingkat-Kemiskinan-Di-Indonesia-Periode-Quartal-IV-","Kelompok 1 - Analisis Tingkat Kemiskinan Di Indonesia Periode Quartal IV 2022.pptx"),
    ("network","marsanix/NPA-Kelompok-5","UTS_NPA_Kelompok_5.pptx"),
    ("transit",DSI,"Capstone Analisis Headway TJ v2.pptx"),
    ("advert",DSI,"20170224 2333 Capstone Project - Advertising Rating Prediction Using CART (IN).pptx"),
    ("borrower",DSI,"Laporan Capstone - Aris Budi Wibowo - Alert Sistem Pencapaian Target Borrower.pptx"),
    ("studyA",DSI,"Capstone-Hasyim_Yusrina.pptx"),
    ("studyB",DSI,"Report - Capstone Project - Galih Rizky.pptx"),
    ("studyC",DSI,"Dewi Ayunda Rizkiyani - Capston Project.pptx"),
    ("churn",DSI,"Predictive Churn Risk Model in Telco (Capstone Project DSI).pptx"),
]
ID=re.compile(r"\b(?:dengan|pada|dan|yang|terhadap|adalah|untuk|sebagai|dari|hasil|menggunakan|dalam|tidak|atau|dapat|berdasarkan|oleh)\b",re.I)


def download(client,repo,name):
    data=bytearray()
    with client.stream("GET",f"https://raw.githubusercontent.com/{repo}/HEAD/{quote(name)}") as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            data.extend(chunk)
            if len(data)>48*1024*1024:
                raise ValueError("file size")
    return data


def collect(folder):
    folder.mkdir(exist_ok=True)
    with httpx.Client(timeout=25) as client:
        for label,repo,name in PUBLIC:
            try:
                data=download(client,repo,name)
                digest=hashlib.sha256(data).hexdigest()
                path=folder/(label+".pptx")
                path.write_bytes(data)
                with zipfile.ZipFile(path) as z:
                    if sum(i.file_size for i in z.infolist())>250_000_000:
                        raise ValueError("archive size")
                slides=extract(path)
                eligible=[s for s in slides if len(s["text"])>=75 and ID.search(s["text"])]
                print("DECK",label,digest,len(slides),len(eligible),flush=True)
            except Exception as exc:
                print("SKIP",label,type(exc).__name__,str(exc)[:75],flush=True)


if __name__=="__main__":
    collect(Path("public-input"))
