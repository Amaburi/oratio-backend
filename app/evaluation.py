"""Offline tools for pilot analysis. No live avatar decisions on the server."""
from dataclasses import dataclass
from statistics import mean,median
from math import isfinite,ceil

TARGETS = dict(roundtrip_residual=200,feature=150,inference=300,ui=100,processing=1000,end_to_end=4000)


def latency(row):
    start,ready,sent,recv,shown = (row[k+'_ms'] for k in
        ('record_start','chunk_ready','sent','received','response'))
    residual = recv-sent-row['server_ms']
    if not start <= ready <= sent <= recv <= shown or residual < 0:
        raise ValueError('Inconsistent timing')
    return dict(roundtrip_residual=residual, feature=row['feature_ms'],
                inference=row['inference_ms'], ui=shown-recv,
                processing=shown-ready, end_to_end=shown-start)


def summarize(rows):
    values = [latency(r) for r in rows if r['status']=='ok']
    result = {}
    if not values:
        return result
    for key,target in TARGETS.items():
        v = sorted(r[key] for r in values)
        if any(x<0 or not isfinite(x) for x in v):
            raise ValueError('Invalid duration')
        result[key] = dict(n=len(v),mean=mean(v),median=median(v),maximum=max(v),
            p95=v[ceil(len(v)*.95)-1],pass_pct=100*sum(x<target for x in v)/len(v))
    return result


def sus(items):
    if len(items)!=10 or any(type(i)!=int or not 1<=i<=5 for i in items):
        raise ValueError('Expected ten responses in 1..5')
    return 2.5*sum(5-x if i%2 else x-1 for i,x in enumerate(items))


@dataclass
class Pilot:
    # One instance per session. Caller supplies active turn and client monotonic time.
    threshold: float
    required: int
    cooldown_ms: float
    turn: str = ''
    seq: int = -1
    streak: int = 0
    until: float = 0

    def __post_init__(self):
        if not 0 < self.threshold <= 1 or self.required < 2 or self.cooldown_ms <= 0:
            raise ValueError('Invalid pilot parameters')

    def decide(self, row, active_turn, now, enabled=True):
        if self.turn != active_turn:
            self.turn,self.seq,self.streak=active_turn,-1,0
        if row['turn_id']!=active_turn or row['seq']<=self.seq:
            return 'ignore'
        if row['seq']!=self.seq+1:
            self.streak=0
        self.seq=row['seq']
        if not enabled or row['status']!='ok' or not 0<=now-row['chunk_ready_ms']<1000:
            self.streak=0
            return 'hold'
        if now<self.until:
            self.streak=0
            return 'cooldown'
        if row['negative_score']<self.threshold:
            self.streak=0
            return 'below'
        self.streak+=1
        if self.streak<self.required:
            return 'pending'
        self.streak=0
        self.until=now+self.cooldown_ms
        return 'smile'
