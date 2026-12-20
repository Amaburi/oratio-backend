"""Bounded session cache for document vectors. Never store raw passages."""
from hashlib import sha256
from time import monotonic
from collections import OrderedDict
import math
import re
from collections import Counter
from functools import lru_cache
from threading import Lock

import numpy as np

MODEL = "intfloat/multilingual-e5-small"
LOCK = Lock()
STOP = set("yang dari pada untuk dengan dan atau ini itu oleh dalam secara anda jika bagaimana apakah apa saya karena sudah tersebut bisa saat adalah".split())


def tokens(text):
    return [w for w in re.findall(r"\w{2,}", text.casefold()) if w not in STOP]


def bm25(query, docs):
    counts = [Counter(tokens(t)) for t in docs]
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / max(1,len(counts)) or 1
    scores = np.zeros(len(docs))
    for word in sorted(set(tokens(query))):
        df = sum(word in c for c in counts)
        idf = math.log(1 + (len(docs)-df+.5)/(df+.5))
        for i, c in enumerate(counts):
            freq = c[word]
            scores[i] += idf * freq * 2.2 / (freq + 1.2*(.25+.75*lengths[i]/avg))
    return scores


@lru_cache(maxsize=1)
def encoder():
    from transformers import AutoTokenizer, AutoModel
    return (AutoTokenizer.from_pretrained(MODEL,local_files_only=True),
            AutoModel.from_pretrained(MODEL,local_files_only=True).eval())


def embed(items):
    import torch
    with LOCK, torch.inference_mode():
        tok, model = encoder()
        result = []
        for start in range(0,len(items),8):
            batch = tok(items[start:start+8],padding=True,truncation=True,max_length=256,return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            result.append(torch.nn.functional.normalize(mean,dim=1).cpu().numpy())
        return np.concatenate(result)


CACHE = OrderedDict()
CACHE_LOCK = Lock()


def vectors(docs, queries, session):
    items = ["passage: "+t for t in docs]
    prompts = ["query: "+q for q in queries.values()]
    if not session:
        return embed(items+prompts)
    now = monotonic()
    keys = [(session, sha256(t.encode()).digest()) for t in items]
    with CACHE_LOCK:
        for k in list(CACHE):
            if CACHE[k][0] <= now:
                del CACHE[k]
        found = {k:CACHE[k][1] for k in keys if k in CACHE}
    missing = {k:t for k,t in zip(keys,items) if k not in found}
    matrix = embed(list(missing.values())+prompts)
    with CACHE_LOCK:
        for k,vec in zip(missing,matrix):
            found[k] = vec.copy()
            CACHE[k] = (now+900,found[k])
        while len(CACHE)>512:
            CACHE.popitem(last=False)
    return np.vstack([found[k] for k in keys]+list(matrix[len(missing):]))


def rank(queries, passages, mode, session=None):
    docs = [p.text for p in passages]
    if mode == "none" or not docs or not queries:
        return "none", {}
    semantic = None
    if mode == "hybrid":
        try:
            matrix = vectors(docs,queries,session)
            semantic = matrix[len(docs):] @ matrix[:len(docs)].T
        except (ImportError,OSError,RuntimeError,ValueError):
            mode = "bm25_fallback"
    results = {}
    for j,(source,query) in enumerate(queries.items()):
        lexical = bm25(query,docs)
        lists = [[i for i in np.argsort(-lexical,kind="stable") if lexical[i]>0]]
        if semantic is not None:
            row = semantic[j]
            # Ignore a flat semantic distribution when lexical support is absent.
            lists.append([i for i in np.argsort(-row,kind="stable")
                          if lexical[i]>0 or row[i] > np.median(row)+.015])
        scores = Counter()
        for order in lists:
            for position,i in enumerate(order[:8],1):
                scores[int(i)] += 1/(60+position)
        results[source] = [passages[i] for i,_ in scores.most_common(2)]
    return mode,results
