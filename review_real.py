"""Strict 5x5 aggregation. Human reviewers still need to inspect question quality."""
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from benchmark_real import LOCK, ROUNDS
from app.examiner import similar


def validate(reports):
    revisions={r["model"] for r in reports}
    if len(revisions)!=1 or not next(iter(revisions)).startswith("357c53fb659c"):
        raise ValueError("Expected one Qwen model revision")
    if any(r["locks"]!=LOCK for r in reports):
        raise ValueError("Presentation versions differ")
    rows=[row for r in reports for row in r["rows"]]
    expected={(label,n) for label in LOCK for n in range(1,ROUNDS+1)}
    if len(rows)!=len(expected) or {(r["deck"],r["iteration"]) for r in rows}!=expected:
        raise ValueError("Duplicate, missing or unknown trials")
    for row in rows:
        a,b=row["lead"],row["probe"]
        if (a["status"]=="ok") == (b["status"]=="blocked"):
            raise ValueError("Inconsistent blocked turn")
        if b["status"]=="ok" and b["source"]!=a["source"]:
            raise ValueError("Mismatched source")
        if row["prepared"] and (b["status"]!="ok" or b["attempts"] or b["origin"]!="validated_reserve"):
            raise ValueError("Invalid reserve attribution")
        if row["original"] and not (row["prepared"] and row.get("direct")):
            raise ValueError("Invalid pair attribution")
    return sorted(rows,key=lambda r:(r["deck"],r["iteration"]))


def timings(turns):
    times=sorted(t["ms"] for t in turns if t["status"]!="blocked")
    if not times:
        return None
    return dict(n=len(times),median_ms=median(times),p95_ms=times[math.ceil(.95*len(times))-1],max_ms=times[-1])


def repeats(rows,key):
    questions=[re.sub(r"\W+"," ",r[key]["question"].casefold()).strip()
               for r in rows if r[key]["status"]=="ok"]
    return dict(exact_extras=len(questions)-len(set(questions)),
                near_pairs=sum(similar(a,b) for a,b in combinations(questions,2)),
                comparisons=len(questions)*(len(questions)-1)//2)


def report(rows):
    leads=[r["lead"] for r in rows]
    probes=[r["probe"] for r in rows]
    repeated={}
    for turn in ("lead","probe"):
        totals=Counter()
        for label in LOCK:
            totals.update(repeats([r for r in rows if r["deck"]==label],turn))
        repeated[turn]=dict(totals)
    return dict(trials=len(rows),openings=dict(Counter(t["status"] for t in leads)),
        followups=dict(Counter(t["status"] for t in probes)),
        prepared=sum(r["prepared"] for r in rows),
        raw_openings=sum(bool(r.get("direct")) for r in rows),
        raw_pairs=sum(r["original"] for r in rows),
        lead_origin=dict(Counter(t.get("origin") for t in leads if t["status"]=="ok")),
        probe_origin=dict(Counter(t.get("origin") for t in probes if t["status"]=="ok")),
        recovered_at_deadline=sum(t.get("deadline",False) and t["status"]=="ok" for t in leads),
        lead_ms=timings(leads),probe_ms=timings(probes),
        under_3s=sum(t["status"]=="ok" and t["ms"]<3000 for t in probes),
        slide_hits=sum(bool(r.get("retrieved")) for r in rows),
        repetition=repeated)


if __name__=="__main__":
    rows=validate([json.loads(Path(p).read_text()) for p in sys.argv[1:]])
    print(json.dumps(dict(total=report(rows),decks={k:report([r for r in rows if r["deck"]==k])
                                                    for k in LOCK}),indent=2))
