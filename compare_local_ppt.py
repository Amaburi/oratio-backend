"""Sequential local-only comparison. No pulls, credentials or server configuration changes."""
import asyncio
from datetime import datetime
import json
from pathlib import Path
import httpx
from app import examiner
from compare_models import MODELS, BASE, inventory


def compare(args, run):
    original = examiner.LOCAL
    output = Path("oratio-compare-09122-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".json")
    results = {}
    try:
        with httpx.Client(trust_env=False,timeout=120) as client:
            installed = inventory(client)
            selected = [m for m in MODELS if m in installed and not installed[m].get("remote_model")]
            if not selected:
                raise SystemExit("Tidak ada model lokal yang sesuai di Ollama.")
            print("Model lokal:",selected,flush=True)
            for model in selected:
                print("Menyiapkan",model,flush=True)
                response = client.post(BASE+"/chat",json=dict(model=model,messages=[],
                    stream=False,keep_alive="15m",options={"num_ctx":8192}))
                response.raise_for_status()
                examiner.LOCAL = model
                results[model] = asyncio.run(run(args.slides,args.report,args.rounds,transfer=True,
                    replay=args.replay,auto_only=True,digest=installed[model].get("digest")))
                temp = output.with_suffix(".partial.json")
                temp.write_text(json.dumps(results,ensure_ascii=False,indent=2))
                temp.replace(output)
    finally:
        examiner.LOCAL = original
    print(output)
