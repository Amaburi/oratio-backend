"""Recompute comparable counts from archived public-deck evaluations."""
import json
import sys
from pathlib import Path

from review_real import report, validate


def summarize(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = validate([data])
    result = report(rows)
    for row in rows:
        if row["probe"]["status"] == "ok" and row["lead"]["status"] != "ok":
            raise ValueError("Follow-up without opening")
        if row["original"] and row["lead"]["origin"] != "model":
            raise ValueError("Rule output attributed to model")
    return dict(
        run=data["run"],
        opened=result["openings"].get("ok",0),
        delivered=result["followups"].get("ok",0),
        prepared=result["prepared"],
        timeouts=result["followups"].get("timeout",0),
        other_failures=sum(n for status,n in result["followups"].items()
                           if status not in ("ok","timeout")),
        model_pairs=result["raw_pairs"],
        lead_repeats=result["repetition"]["lead"]["exact_extras"],
        similar_lead_pairs=result["repetition"]["lead"]["near_pairs"],
        probe_repeats=result["repetition"]["probe"]["exact_extras"],
        lead_median_ms=(result["lead_ms"] or {}).get("median_ms"),
        probe_median_ms=(result["probe_ms"] or {}).get("median_ms"),
        probe_p95_ms=(result["probe_ms"] or {}).get("p95_ms"),
    )


if __name__ == "__main__":
    paths = sys.argv[1:] or ["evaluation/0919/trials.json",
                             "evaluation/0920/first-pass.json",
                             "evaluation/0920/trials.json"]
    print(json.dumps([summarize(path) for path in paths],indent=2))
