"""Local retrieval. Only model weights are cached between user requests."""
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


def rank(queries, passages, mode):
    docs = [p.text for p in passages]
    if mode == "none" or not docs or not queries:
        return "none", {}
    semantic = None
    if mode == "hybrid":
        try:
            matrix = embed(["passage: "+t for t in docs]+["query: "+q for q in queries.values()])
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
