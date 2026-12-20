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
    return dict(total=len(rows),valid=sum(r["status"]=="valid" for r in rows),
                ppt_trials=len(ppt),ppt_questions=len(valid),
                ppt_origins=dict(Counter(r.get("decision_origin","unknown") for r in valid)),
                ppt_reviewed=len(rated),ppt_critical_grounded_not_lookup=sum(
                    x["grounded"] and x["critical"] and not x["answer_on_slide"] for x in rated) if rated else None,
                ppt_mean_ms={k:round(mean(a)) for k in ("plan","probe")
                             if (a:=[r["elapsed_ms"] for r in ppt if bool(r.get("input_question"))==(k=="probe")])})


if __name__=="__main__":
    for path in sys.argv[1:]:
        print(path,json.dumps(summary(json.loads(Path(path).read_text())),indent=2))
