"""Compare paired synthetic trials without treating action matches as relevance."""
import json
import sys
from pathlib import Path

from benchmark_0913 import DECKS_13, summary
from app.academic import opening_style


def index(report, decks=DECKS_13):
    rows = report["rows"]
    by_name = {r["case"]:r for r in rows}
    if len(by_name) != len(rows):
        raise ValueError("Duplicate case")
    for name in decks:
        if name not in by_name:
            raise ValueError("Missing opening")
        if (by_name[name]["status"]=="valid") != (name+"/pair" in by_name):
            raise ValueError("Pair does not match plan")
    return by_name


def opening_review(rows, decks=DECKS_13):
    # Evaluate both arms with identical labels. Variety does not imply relevance.
    result = {}
    for row in rows:
        if row["case"] not in decks or row["status"] != "valid":
            continue
        q = (row.get("decision") or {}).get("question")
        if q:
            result[row["case"]] = dict(question=q, style=opening_style(q),
                refined=any(x["source"] == row["decision"].get("source")
                            for x in row.get("stats",{}).get("refinements",[])))
    return result


def failures(delta, decks=DECKS_13):
    # Require all pairs even if both versions missed the same opening.
    failed = {key for key, (_,status) in delta["outcomes"].items() if status!="valid"}
    failed.update(name+"/pair" for name in decks if name+"/pair" not in delta["outcomes"])
    return sorted(failed)


def compare(before, after, decks=DECKS_13):
    if not before.get("model") or before["model"] != after["model"]:
        raise ValueError("Model digest mismatch")
    left, right = index(before,decks), index(after,decks)
    controls = lambda data: {k for k in data if not k.endswith("/pair")}
    if controls(left) != controls(right):
        raise ValueError("Different controls")
    outcomes = {}
    for name in sorted(left.keys() | right.keys()):
        a, b = left.get(name), right.get(name)
        if a and b and (a["expected"],a["live"]) != (b["expected"],b["live"]):
            raise ValueError("Expected action changed")
        old, new = (r["status"] if r else "blocked_by_plan" for r in (a,b))
        outcomes[name] = [old,new]
    return dict(previous=summary(before["rows"]),candidate=summary(after["rows"]),
                regressions=[k for k,(a,b) in outcomes.items() if a=="valid" and b!="valid"],
                improvements=[k for k,(a,b) in outcomes.items() if a!="valid" and b=="valid"],
                opening_review=dict(previous=opening_review(before["rows"],decks),
                                    candidate=opening_review(after["rows"],decks)),
                outcomes=outcomes)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("previous",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--transfer",action="store_true")
    args=parser.parse_args()
    decks=DECKS_13
    if args.transfer:
        from benchmark_transfer import NEW
        decks=NEW
    delta=compare(json.loads(args.previous.read_text()),json.loads(args.candidate.read_text()),decks)
    print(json.dumps(delta,indent=2,ensure_ascii=False))
    failed=failures(delta,decks)
    if failed:
        raise SystemExit("Failed synthetic trials: "+", ".join(failed))
