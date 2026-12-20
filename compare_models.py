"""Isolated local model comparison, using the same Oratio examiner and validator."""
import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import httpx
import benchmark
from app import examiner

MODELS = ("qwen2.5:3b", "qwen3:4b", "gemma3:4b")
BASE = "http://127.0.0.1:11434/api"


def inventory(client):
    res = client.get(BASE + "/tags")
    res.raise_for_status()
    return {m["name"]: m for m in res.json()["models"]}


def prepare(client, pull):
    installed = inventory(client)
    missing = [m for m in MODELS if m not in installed]
    if missing and pull:
        for model in missing:
            subprocess.run(["ollama", "pull", model], check=True)
        installed = inventory(client)
        missing = [m for m in MODELS if m not in installed]
    if missing:
        raise SystemExit("Belum ada " + ", ".join(missing) + ". Tambahkan --pull untuk mengunduh.")
    return installed


def worker(args):
    # One interpreter per model. No changes to the running server.
    benchmark.LOCAL = examiner.LOCAL = args.worker
    with httpx.Client(trust_env=False, timeout=120) as client:
        def residency(duration):
            res = client.post(BASE+"/chat", json=dict(model=args.worker,messages=[],
                stream=False, keep_alive=duration, options={"num_ctx":8192}))
            res.raise_for_status()
        residency("15m")
        try:
            asyncio.run(benchmark.run(args))
        finally:
            residency(0)


def summarize(group):
    rows = [r for r in group["rows"] if r["case"] != "plan"]
    return dict(valid_in_time=sum(r["usable"] for r in rows), total=len(rows),
                late_valid=sum(r["status"]=="valid" and not r["usable"] for r in rows),
                paired=group["paired"], cases=group["summary"])


def compare(args):
    with httpx.Client(trust_env=False, timeout=10) as client:
        installed = prepare(client, args.pull)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = Path(f"oratio-comparison-{stamp}.json")
    report = dict(rounds=args.rounds, stress=args.stress, thinking_disabled=["qwen3:4b"],
                  models={}, comparison={})
    for model in MODELS:
        print("Model",model,flush=True)
        partial = output.with_suffix(".partial.json")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", model,
               "--out", str(partial), "--rounds",str(args.rounds)]
        if args.stress:
            cmd.append("--stress")
        subprocess.run(cmd, check=True)
        data = json.loads(partial.read_text())
        if data["model"] != model or data["digest"] != installed[model]["digest"]:
            raise SystemExit("Identitas model berubah. Ulangi pengujian.")
        data["details"] = installed[model].get("details",{})
        report["models"][model] = data
        report["comparison"][model] = {mode:summarize(group) for mode,group in data["runs"].items()}
        tmp = output.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False))
        tmp.replace(output)
        partial.unlink()
    for model, modes in report["comparison"].items():
        for mode, s in modes.items():
            print(model, mode, "respons lanjutan valid tepat waktu",s["valid_in_time"],"/",s["total"])
    print("Kirim laporan",output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds",type=int,choices=range(1,21),default=3)
    parser.add_argument("--stress",action="store_true")
    parser.add_argument("--pull",action="store_true")
    parser.add_argument("--worker",choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--out",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:
        worker(args) if args.worker else compare(args)
    except httpx.HTTPError as error:
        raise SystemExit(f"Cek Ollama di localhost:11434. {error}") from None
