"""Read-only technical summary and separate manual ratings. Never score missing reviews."""
from collections import Counter
from statistics import mean
import json
from pathlib import Path
import sys


def summary(rows):
    ppt = [r for r in rows if r["case"]=="ppt"]
    valid = [r for r in ppt if r["status"]=="valid" and r.get("question")]
    reviews = [r.get("academic_review") or {} for r in valid]
    fields = ("grounded","critical","answer_on_slide")
    rated = [x for x in reviews if all(type(x.get(k)) is bool for k in fields)]
    depth = [r["depth"] for r in reviews if type(r.get("depth")) is int and r["depth"] in range(4)]
    paired = [r for r in rows if r["case"]=="live_pair"]
    base = [r for r in rows if r["case"]!="live_pair"]
    snapshots = [v["all_model_bytes"] for r in rows for v in r.get("ollama_snapshots",{}).values()]
    switches = [r["prepare_qwen2.5:3b_ms"] for r in rows if "prepare_qwen2.5:3b_ms" in r]
    return dict(depth_reviewed=len(depth),mean_depth=mean(depth) if depth else None,total=len(base),valid=sum(r["status"]=="valid" for r in base),
                planned_pairs=sum(not r.get("input_question") and bool(r.get("hybrid_local") or r.get("single_suite")) for r in ppt),
                live_prepared=sum(bool(r.get("reserve_used")) for r in paired),
                live_llm_calls=sum(r.get("attempts",0) for r in paired),
                live_timeouts=sum(r["status"]=="timeout" for r in paired),
                live_mean_ms=round(mean([r.get("elapsed_ms",0) for r in paired])) if paired else None,
                plans_with_reserves=sum(bool(r.get("reserves")) for r in ppt if not r.get("input_question")),
                attempted_pairs=len(paired), successful_pairs=sum(bool(r.get("action_matches")) for r in paired),
                switch_mean_ms=round(mean(switches)) if switches else None,
                switch_errors=sum("switch_error" in r for r in rows),
                max_observed_ollama_model_bytes=max(snapshots,default=None),
                ppt_trials=len(ppt),ppt_questions=len(valid),
                ppt_origins=dict(Counter(r.get("decision_origin","unknown") for r in valid)),
                ppt_reviewed=len(rated),ppt_critical_grounded_not_lookup=sum(
                    x["grounded"] and x["critical"] and not x["answer_on_slide"] for x in rated) if rated else None,
                ppt_mean_ms={k:round(mean(a)) for k in ("plan","probe")
                             if (a:=[r["elapsed_ms"] for r in ppt if bool(r.get("input_question"))==(k=="probe")])})


if __name__=="__main__":
    for path in sys.argv[1:]:
        print(path,json.dumps(summary(json.loads(Path(path).read_text())),indent=2))
