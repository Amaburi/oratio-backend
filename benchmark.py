"""Offline Oratio examiner benchmark. No browser, microphone or cloud provider."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
from time import perf_counter
import wave

import httpx
from app.examiner import Exam, LOCAL, decide

SLIDES = [
    "Nomor dokumen unik dibuat otomatis untuk setiap pengajuan CR dan UAR.",
    "Persetujuan bertahap untuk CR. Perubahan isi dokumen direkam dalam jejak audit.",
    "Impor Excel mengisi formulir dan menghasilkan PDF sesuai templat perusahaan.",
    "Kontrol akses membatasi persetujuan dokumen sesuai peran pengguna.",
    "Pengujian fungsional memeriksa aturan bisnis dan penolakan akses.",
]
QUESTION = "Bagaimana sistem mencegah nomor dokumen ganda jika dua pengajuan masuk bersamaan?"
ANSWERS = {
    "vague": "Nomor dokumen otomatis jadi pasti tidak akan ganda.",
    "specific": "Kami mengunci baris penghitung dalam transaksi, memakai indeks unik pada nomor dokumen, dan menguji dua pengajuan paralel. Jika transaksi gagal, perubahan dibatalkan.",
}
EXAMPLES = [
    "Jika isi dokumen berubah, bagaimana Anda memastikan persetujuan masih berlaku?",
    "Jika impor Excel terputus, bagaimana sistem mencegah baris ganda?",
    "Jika peran pengguna berubah saat sesi aktif, bagaimana Anda menguji kontrol akses?",
    "Apa risiko yang masih tersisa setelah pengujian fungsional?",
]


def fixture(case):
    sources = [dict(id=i, slide=i, text=t) for i, t in enumerate(SLIDES, 1)]
    plan = case == "plan"
    return Exam(adaptive=True, cloud=False, title="Pengelolaan dokumen ERP",
                candidates=sources if plan else sources[1:], current=None if plan else sources[0],
                history=[] if plan else [dict(source=1, question=QUESTION, answer=ANSWERS[case])],
                prepared=[] if plan else [dict(source=i, question=q) for i, q in enumerate(EXAMPLES, 2)],
                manuscript="", more=False, probe_allowed=not plan)


def memory_mib():
    # Process RSS is a rough proxy only. Shared pages may be counted twice.
    try:
        listing = subprocess.check_output(["ps", "-axo", "pid=,rss=,comm="], text=True, timeout=2)
        sizes = Counter()
        for line in listing.splitlines():
            pid, rss, name = line.strip().split(None, 2)
            if int(pid) == os.getpid():
                sizes["python"] += int(rss)
            elif "ollama" in name.lower():
                sizes["ollama"] += int(rss)
        return {k: round(v / 1024, 1) for k, v in sizes.items()}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


async def measure(case):
    exam = fixture(case)
    limit = 45000 if case == "plan" else 5000
    stats = dict(case=case, attempts=0, budget_ms=limit)
    start = perf_counter()
    try:
        # Observe slow but valid decisions past the UI deadline, without fallback.
        decision = await asyncio.wait_for(decide(exam, stats), 45)
        stats.update(status="valid", action=decision.action, source=decision.source,
                     question=decision.question)
    except (httpx.TimeoutException, TimeoutError):
        stats["status"] = "timeout"
    except httpx.HTTPStatusError as exc:
        stats.update(status="ollama_http", http=exc.response.status_code)
    except httpx.HTTPError:
        stats["status"] = "transport"
    except (ValueError, TypeError, KeyError):
        stats["status"] = "rejected"
    elapsed = (perf_counter() - start) * 1000
    stats.update(elapsed_ms=round(elapsed, 1), usable=stats["status"] == "valid" and elapsed <= limit,
                 rss_mib=memory_mib())
    return stats


def summarize(rows):
    out = {}
    for case in ["plan", "vague", "specific"]:
        sample = [r for r in rows if r["case"] == case]
        if not sample:
            continue
        times = sorted(r["elapsed_ms"] for r in sample)
        out[case] = dict(n=len(sample), median_ms=statistics.median(times),
                         p95_ms=times[math.ceil(.95*len(times))-1],
                         usable=sum(r["usable"] for r in sample),
                         statuses=Counter(r["status"] for r in sample),
                         actions=Counter(r["action"] for r in sample if "action" in r),
                         rejections=Counter(k for r in sample for k in r.get("rejections", [])))
    return out


def load_workers():
    import numpy as np
    from app.h1 import load
    from app.dialogue import transcribe
    path = os.getenv("H1_CHECKPOINT", str(Path.home()/"Documents/TA/data_training/inesco_HuBERT/H1_42.pt"))
    predict = load(path)
    with tempfile.TemporaryDirectory() as tmp:
        audio = str(Path(tmp)/"sample.wav")
        subprocess.run(["say", "-o", audio, "--file-format=WAVE", "--data-format=LEI16@16000",
                        "Two users submit the same document at the same time. How do you prevent duplicate numbers?"], check=True)
        with wave.open(audio) as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Expected 16 kHz mono PCM")
            x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("float32") / 32768
    z = np.resize(x, 40000)
    z = (z-z.mean())/(z.std()+1e-8)
    return {"hubert": (lambda: predict(z), 1.25), "whisper": (lambda: transcribe(x), 6.0)}


async def background(fn, period, stop, timings):
    while not stop.is_set():
        start = perf_counter()
        await asyncio.to_thread(fn)
        timings.append(round((perf_counter()-start)*1000, 1))
        try:
            await asyncio.wait_for(stop.wait(), max(.05, period-(perf_counter()-start)))
        except TimeoutError:
            pass


def compare_turns(rows):
    # Counts are descriptive. Changing the action does not establish relevance.
    rounds = {}
    for row in rows:
        if row["usable"]:
            rounds.setdefault(row["round"], {})[row["case"]] = row
    pairs = [(r["vague"], r["specific"]) for r in rounds.values()
             if "vague" in r and "specific" in r]
    return dict(
        usable_pairs=len(pairs),
        vague_probes=sum(a["action"] == "probe" for a, b in pairs),
        action_changes=sum(a["action"] != b["action"] for a, b in pairs),
        repeated_text=sum(bool(a["question"]) and a["question"] == b["question"] for a, b in pairs),
        bank_sizes=[r.get("bank_size", 0) for r in rows if r["case"] == "plan"],
    )


async def run(args):
    async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
        try:
            response = await client.get("http://127.0.0.1:11434/api/tags")
            response.raise_for_status()
            model = next(m for m in response.json()["models"] if m["name"] == LOCAL)
        except (httpx.HTTPError, StopIteration, KeyError, ValueError):
            raise SystemExit("Buka Ollama dan pastikan qwen2.5:3b ada di ollama list.")
    report = dict(version="0.9.12.1", model=LOCAL, digest=model.get("digest"), slides=SLIDES, question=QUESTION,
                  answers=ANSWERS, prepared_examples=EXAMPLES, runs={})
    def save():
        tmp = args.out.with_suffix(".partial.json")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        tmp.replace(args.out)
    for mode in (["solo", "stress"] if args.stress else ["solo"]):
        stop = asyncio.Event()
        workers = {}
        group = report["runs"][mode] = dict(rows=[], background_ms={})
        try:
            if mode == "stress":
                print("Memuat HuBERT dan Whisper lokal...", flush=True)
                for name, (fn, period) in load_workers().items():
                    await asyncio.to_thread(fn)
                    workers[name] = asyncio.create_task(background(fn, period, stop,
                                                       group["background_ms"].setdefault(name, [])))
            for i in range(args.rounds):
                for case in ["plan"] + (["vague","specific"] if i%2==0 else ["specific","vague"]):
                    for task in workers.values():
                        if task.done():
                            task.result()
                    row = await measure(case)
                    row["round"] = i+1
                    group["rows"].append(row)
                    group["summary"] = summarize(group["rows"])
                    group["paired"] = compare_turns(group["rows"])
                    save()
                    print(mode, i+1, case, row["status"], row["elapsed_ms"], "ms",
                          "OK" if row["usable"] else "tidak terpakai", row.get("action", ""),
                          row.get("question",""), flush=True)
        finally:
            stop.set()
            try:
                await asyncio.gather(*workers.values())
            finally:
                save()
        print(json.dumps(group["summary"], indent=2))
    print("Laporan", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    mode = "stress" if args.stress else "solo"
    args.out = Path(f"oratio-benchmark-{mode}-09121-{stamp}.json")
    asyncio.run(run(args))
